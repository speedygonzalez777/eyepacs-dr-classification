"""Compare Scratch DR01 against frozen Detail references on the same validation eyes."""
from dataclasses import asdict, replace
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.classification import detail_joint as task
from src.classification.compare_detail_joint import AP, binary_scores, matched_epochs, prediction
from src.classification.detail_dr01 import DETAIL_DR01, DETAIL_FINETUNE, DETAIL_FINETUNE_1024, load_detail_dr01
from src.classification.train_detail_dr01 import DETAIL_CHECKPOINTS, detail_predictions
from src.classification.train_detail_joint import dr01_scores
from src.classification.training import create_dataloader
from src.classification.training_config import TrainingConfig
from src.eyepacs_paths import CLASSIFICATION_RESULTS


SPECIALISTS = {
    "detail_768_scratch": (DETAIL_DR01, "from_scratch", "20261207T190548Z-59ce958a", 44,
                          "67b8e4c8a70e4d7515c4252d0703213a1c90c9c554f433d3c1e4e3da74f1c5b2"),
    "detail_768_finetune": (DETAIL_FINETUNE, "fine_tuning", "20261207T215446Z-3aca4c49", 17,
                           "8145986833c6eeb9f3bb81d73d4d57d1d0e1a828fdabb910f7ce6a5f8a3b1dfb"),
    "detail_1024_finetune": (DETAIL_FINETUNE_1024, "fine_tuning", "20261208T013049Z-1acb62e1", 15,
                            "a6918f2181feff0f60a4a13f63350be74a23ccfdc6add89d7ec402276ac42ed0"),
}
FIVE_GRADE_PAIR = "20261213T171708Z-3e88747e"
ROC = "val_dr01_roc_auc"
F1 = "val_dr1_f1"
RECALLS = tuple(f"val_dr1_recall_at_specificity_{s}" for s in (90, 95))
INTERVAL_METRICS = (AP, *RECALLS)


def specialists(digest):
    filename, monitor = DETAIL_CHECKPOINTS["ap"]
    for name, (experiment, category, pair, epoch, sha) in SPECIALISTS.items():
        run = CLASSIFICATION_RESULTS / category / experiment / experiment / pair
        path = run / filename
        if task.sha256_file(path) != sha:
            raise ValueError(f"Changed specialist checkpoint: {path}")
        model, state = load_detail_dr01(path)
        metadata = json.loads((run / "config.json").read_text(encoding="utf-8"))
        if (state["split_sha256"] != digest or metadata["data"]["split_sha256"] != digest
                or state["epoch"] != epoch or state["checkpoint_monitor"] != monitor
                or state["model_name"] != experiment or metadata["experiment"] != experiment):
            raise ValueError(f"Incompatible specialist checkpoint: {path}")
        config = TrainingConfig(**metadata["training"])
        yield name, model, config, dict(run_id=pair, epoch=epoch, checkpoint_sha256=sha, image_size=config.image_size)


def five_grade_references(frame, digest):
    rows, key = task.cohorts()
    full = rows["val"]
    selected = pd.Index(full.image).get_indexer(frame.image)
    if digest != key or (selected < 0).any() or not full.iloc[selected].equals(frame):
        raise ValueError("Five-grade Scratch validation cohort differs")
    margins, sources = {}, {}
    for arm in task.ARMS:
        name = f"five_grade_{arm}"
        values, source, _ = prediction(arm, FIVE_GRADE_PAIR, task.ScratchProtocol(), full, digest)
        margins[name] = values[1][0, selected]
        sources[name] = dict(run_id=FIVE_GRADE_PAIR, **source)
    return margins, sources


def check_references(frame, digest):
    sizes = {config.image_size for _, _, config, _ in specialists(digest)}
    for size in sizes - {1024}:  # The shared queue check already validates the 1024 cache.
        for image in frame.image:
            path = task.detail_cache(size) / f"{image}.png"
            if not path.is_file():
                raise FileNotFoundError(path)
    five_grade_references(frame, digest)


def replay_specialists(frame, digest, cfg):
    margins, sources = {}, {}
    for name, model, native, source in specialists(digest):
        config = replace(native, num_workers=min(2, cfg.workers), persistent_workers=False)
        loader = create_dataloader(frame, "val", config, include_names=True)
        values = detail_predictions(model.to(task.DEVICE), loader, task.DEVICE)
        if values.image.tolist() != frame.image.tolist() or values.grade.tolist() != frame.level.tolist():
            raise ValueError(f"Validation cohort differs for {name}")
        margins[name], sources[name] = values.dr01_logit.to_numpy(), source
    return margins, sources


def comparison(frame, margins, draws):
    y = frame.level.to_numpy()
    results = {name: dr01_scores(y, values) for name, values in margins.items()}
    _, patient = np.unique(frame.patient_id.to_numpy(), return_inverse=True)
    n = int(patient.max()) + 1
    weights = np.ones((1, n), dtype=np.int32)
    if draws:
        samples = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=draws)
        weights = np.vstack((weights, samples)).astype(np.int32)
    points = {name: binary_scores(y, values, patient, weights) for name, values in margins.items()}
    for name, samples in points.items():
        np.testing.assert_allclose(samples[0], [results[name][key] for key in INTERVAL_METRICS], rtol=0, atol=1e-10)

    def summary(diff):
        return {key: dict(delta=float(diff[0, i]),
                          ci95=np.quantile(diff[1:, i], [.025, .975]).tolist() if draws else None)
                for i, key in enumerate(INTERVAL_METRICS)}

    references = (name for name in margins if name not in task.ARMS)
    pairs = [("multitask", "classification")]
    pairs.extend((arm, ref) for ref in references for arm in task.ARMS)
    contrasts = {}
    for arm, ref in pairs:
        delta = summary(points[arm] - points[ref])
        delta[F1] = dict(delta=results[arm][F1] - results[ref][F1], ci95=None)
        contrasts[f"{arm} vs {ref}"] = delta
    contrasts["DDR difference between training scopes"] = summary(
        (points["multitask"] - points["classification"])
        - (points["five_grade_multitask"] - points["five_grade_classification"])
    )
    return dict(results=results, contrasts=contrasts, draws=draws, patients=n,
                validation_eyes=frame.level.value_counts().sort_index().tolist())


def compare(pair, cfg):
    task.setup(cfg.seed)
    rows, _, digest = task.inputs(cfg.smoke, with_ddr=False, dr01=True)
    frame = rows["val"]
    margins, runs, histories = {}, {}, {}
    for arm in task.ARMS:
        margins[arm], runs[arm], histories[arm] = prediction(arm, pair, cfg, frame, digest)
        runs[arm]["eye_presentations"] = {f"DR{grade}": int(histories[arm][f"eye_dr{grade}"].sum())
                                         for grade in (0, 1)}
    five_grade_margins, sources = five_grade_references(frame, digest)
    margins.update(five_grade_margins)
    initial = runs["classification"]["readout_sha256"]
    if any(record["readout_sha256"] != initial for record in
           (*runs.values(), sources["five_grade_classification"], sources["five_grade_multitask"])):
        raise ValueError("Scratch classifier initialization differs")
    paired = matched_epochs(histories, dr01=True)
    specialist_margins, specialist_sources = replay_specialists(frame, digest, cfg)
    margins.update(specialist_margins)
    sources.update(specialist_sources)
    with threadpool_limits(limits=3):
        result = comparison(frame, margins, 0 if cfg.smoke else 2000)
    result.update(run_id=pair, training=asdict(cfg), split_sha256=digest, runs=runs, references=sources,
                  last_matched_epoch=paired.iloc[-1].to_dict())
    folder = "smoke_comparison_scratch_dr01" if cfg.smoke else "comparison_scratch_dr01"
    directory = task.WORK / folder / pair
    directory.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame.from_dict(result["results"], orient="index")[[AP, ROC, F1, *RECALLS]]
    table = table.loc[[*task.ARMS, *sources]]
    table.to_csv(directory / "metrics.csv")
    paired.to_csv(directory / "matched_epochs.csv", index=False)
    temp = directory / "comparison.tmp"
    temp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(directory / "comparison.json")
    print(table.round(4).to_string(), flush=True)
    print("Comparison:", directory, flush=True)
