"""Paired validation comparison against pre-existing predictions, without fitting probes."""
from dataclasses import asdict
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from src.classification import detail_joint as task
from src.classification.detail_embedding_cache import cache_key, check_cache
from src.classification.detail_multitask_data import PROBES
from src.classification.eval_detail_spatial import KEYS, metric, resample
from src.classification.grade_metrics import dr01_metrics
from src.classification.train_detail_joint import (
    BEST, EXPORT, dr01_scores, load_classifier, metadata, run_directory, stopping_epoch, validate_eye,
)


ORIGINAL = task.DDR_DIR / "transfer_predictions.csv"
ORIGINAL_SHA = "4f3b601ce410db6cacde8bdb57b25a33b5ee3e6fc46d8cf2adeac114f58c4426"
AP = task.MONITOR


def archived(path, sha, prefix, frame):
    if task.sha256_file(path) != sha:
        raise ValueError(f"Changed reference predictions: {path}")
    values = pd.read_csv(path, dtype={"patient_id": str, "image": str}, float_precision="round_trip")
    for field in ("image", "patient_id", "level"):
        if values[field].astype(str).tolist() != frame[field].astype(str).tolist():
            raise ValueError(f"Different {field} in reference predictions")
    return values[prefix].to_numpy(), values[[prefix+"_01", prefix+"_23"]].to_numpy().T


def references(frame, digest):
    full, key = task.cohorts()
    rows = full["val"]
    if digest != key:
        raise ValueError("Reference split changed")
    ix = pd.Index(rows.image).get_indexer(frame.image)
    if (ix < 0).any() or not np.array_equal(rows.level.to_numpy()[ix], frame.level.to_numpy()):
        raise ValueError("Invalid reference cohort")
    binary = []
    for i in range(0, len(rows), 2048):
        saved = torch.load(PROBES / "embeddings" / f"val-{i:05d}.pt", map_location="cpu", weights_only=True)
        check_cache(saved, cache_key(rows.iloc[i:i+2048], digest))
        binary.append(saved["dr01"])
    old = archived(ORIGINAL, ORIGINAL_SHA, "detail", rows)
    return torch.cat(binary).numpy()[ix], {"original_linear": (old[0][ix], old[1][:, ix])}


def check(cfg):
    task.setup(cfg.seed)
    dr01 = isinstance(cfg, task.DR01ScratchProtocol)
    rows, folds, digest = task.inputs(cfg.smoke, dr01=dr01)
    if not dr01:
        references(rows["val"], digest)
    for frame in rows.values():
        for name in frame.image:
            path = task.detail_cache(1024) / f"{name}.png"
            if not path.is_file():
                raise FileNotFoundError(path)
    initial = []
    for joint in (False, True):
        torch.manual_seed(cfg.seed)
        initial.append(task.initialize(digest, joint, cfg)[2])
    if initial[0] != initial[1]:
        raise RuntimeError("Initial classifiers differ")
    print("Identical initialization", initial[0], "EyePACS train/val", [len(p) for p in rows.values()],
          "DDR train/val", [len(p) for p in folds.values()], flush=True)
    return rows["val"], digest


def from_logits(logits):
    margins = (logits[:, [1, 3]] - logits[:, [0, 2]]).T.numpy()
    return logits.argmax(1).numpy(), margins


def prediction(arm, pair, cfg, frame, digest):
    run = run_directory(arm, pair, cfg)
    meta = json.loads((run / "config.json").read_text())
    if meta != metadata(arm, pair, cfg, digest, meta["initial_sha256"]):
        raise ValueError(f"Protocol mismatch in {run}")
    history = pd.read_csv(run / "history.csv", float_precision="round_trip")
    selected = int(history.loc[history[AP].idxmax(), "epoch"])
    model, export = load_classifier(run / EXPORT)
    ck = torch.load(run / BEST, map_location="cpu", weights_only=True)
    stop = stopping_epoch(history.to_dict("records"), cfg)
    if (len(history) != (stop or cfg.epochs) or selected != ck["epoch"] or selected != export["epoch"]
            or export["run_id"] != pair or export["smoke"] != cfg.smoke or export["split_sha256"] != digest
            or ck["data"] != meta["data"] or export["experiment"] != meta["experiment"]
            or any(not torch.equal(p, ck["model_state_dict"][name]) for name, p in model.state_dict().items())):
        raise ValueError("Incomplete run or inconsistent classifier export")
    logits = ck["validation_logits"]
    if logits.shape != (len(frame), 2 if model.dr01 else 5) or not logits.isfinite().all():
        raise ValueError(f"Invalid validation logits in {run}")
    if cfg.smoke:
        # Validate a classification-only reload with no auxiliary module in the graph.
        model.to(task.DEVICE, memory_format=torch.channels_last)
        _, fresh = validate_eye(model, task.eye_loader(frame, cfg, False), task.normalization(task.DEVICE))
        torch.testing.assert_close(fresh, logits, rtol=0, atol=0)
    labels = frame.level.to_numpy()
    if model.dr01:
        pred = task.dr01_margin(logits).numpy()
        observed_ap = dr01_scores(labels, pred)[AP]
    else:
        pred = from_logits(logits)
        observed_ap = metric(labels, pred)[AP]
    if abs(observed_ap - ck["metrics"][AP]) > 1e-10:
        raise ValueError("Stored AP does not agree with the logits")
    info = dict(epoch=selected, readout_sha256=meta["initial_sha256"], export_sha256=task.sha256_file(run/EXPORT),
                steps=int(history.optimizer_steps.sum()), images=int(history.eye_images.sum()))
    return pred, info, history


def binary_scores(y, margins, patient, weights):
    ids = np.flatnonzero(y < 2)
    order = ids[np.argsort(-margins[ids])]
    cuts = np.r_[0, np.flatnonzero(np.diff(margins[order]))+1]
    result = []
    for offset in range(0, len(weights), 64):
        w = weights[offset:offset+64, patient[order]]
        counts = np.add.reduceat(w, cuts, axis=1)
        tp = np.add.reduceat(w*(y[order] == 1), cuts, axis=1)
        total = counts.cumsum(1)
        positives = tp.sum(1)
        ap = (tp*tp.cumsum(1)/total.clip(min=1)).sum(1)/positives
        fp = total - tp.cumsum(1)
        recalls = [((fp <= (fp[:, -1:] * k)//100) * tp).sum(1)/positives for k in (10, 5)]
        result.append(np.column_stack((ap, *recalls)))
    return np.concatenate(result)


def comparison(frame, predictions, binary, draws):
    y = frame.level.to_numpy()
    results = {name: metric(y, value) for name, value in predictions.items()}
    results["original_binary"] = dr01_metrics(y, binary, "val")
    _, ix = np.unique(frame.patient_id.to_numpy(), return_inverse=True)
    n = ix.max()+1
    w = np.ones((1, n), dtype=np.int32)
    if draws:
        w = np.vstack((w, np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=draws))).astype(np.int32)
    points = {k: resample(y, ix, w, v) for k, v in predictions.items()}
    points["original_binary"] = binary_scores(y, binary, ix, w)
    binary_keys = (AP, "val_dr1_recall_at_specificity_90", "val_dr1_recall_at_specificity_95")
    for name, samples in points.items():
        keys = binary_keys if name == "original_binary" else KEYS
        np.testing.assert_allclose(samples[0], [results[name][k] for k in keys],
                                   rtol=0, atol=1e-10)
    contrasts = {}
    for arm in task.ARMS:
        for reference in ("original_binary", "original_linear", "initial", "classification"):
            if arm == reference or reference not in points:
                continue
            keys = binary_keys if reference == "original_binary" else KEYS
            diff = points[arm][:, [KEYS.index(k) for k in keys]] - points[reference]
            delta = {}
            for j, k in enumerate(keys):
                ci = np.quantile(diff[1:, j], [.025, .975]).tolist() if draws else None
                delta[k] = dict(delta=float(diff[0, j]), ci95=ci)
            contrasts[f"{arm} vs {reference}"] = delta
    return dict(results=results, contrasts=contrasts, draws=draws, patients=int(n))


def matched_epochs(histories, *, dr01=False):
    columns = {
        "ap01": AP, "f1_dr1": "val_dr1_f1" if dr01 else "val_grade_1_f1",
        "recall_dr1_spec90": "val_dr1_recall_at_specificity_90",
        "recall_dr1_spec95": "val_dr1_recall_at_specificity_95",
    }
    exposures = {"steps": "optimizer_steps", "images": "eye_images"}
    if dr01:
        exposures.update(dr0_images="eye_dr0", dr1_images="eye_dr1")
    else:
        columns.update(ap23="val_pair_23_ap", macro_f1="val_5class_macro_f1")
    count = min(map(len, histories.values()))
    report = pd.DataFrame({"epoch": range(1, count+1)})
    for arm, history in histories.items():
        if history.epoch.tolist() != list(range(1, len(history)+1)):
            raise ValueError(f"Invalid epoch history: {arm}")
        for name, key in columns.items():
            report[f"{arm}_{name}"] = history[key].iloc[:count].to_numpy()
    for field, column in exposures.items():
        budget = [history[column].iloc[:count].cumsum().to_numpy() for history in histories.values()]
        np.testing.assert_array_equal(*budget)
        report[field] = budget[0]
    for name in columns:
        report[f"delta_{name}"] = report[f"multitask_{name}"] - report[f"classification_{name}"]
    return report


def compare(pair, cfg):
    task.setup(cfg.seed)
    rows, _, digest = task.inputs(cfg.smoke, with_ddr=False)
    frame = rows["val"]
    binary, predictions = references(frame, digest)
    runs = {}
    histories = {}
    for arm in task.ARMS:
        predictions[arm], runs[arm], histories[arm] = prediction(arm, pair, cfg, frame, digest)
    if runs["classification"]["readout_sha256"] != runs["multitask"]["readout_sha256"]:
        raise RuntimeError("Unmatched classifier initialization")
    paired = matched_epochs(histories)
    scratch = isinstance(cfg, task.ScratchProtocol)
    # Recreate epoch zero with the same BF16 image/pooling path as the two arms.
    # The archived repool run used FP32 pooling on cached features.
    if not scratch:
        model, _, initial = task.initialize(digest, False)
        if initial != runs["classification"]["readout_sha256"]:
            raise ValueError("Initial model does not match the two training runs")
        _, logits = validate_eye(model, task.eye_loader(frame, cfg, False), task.normalization(task.DEVICE))
        predictions["initial"] = from_logits(logits)
    with threadpool_limits(limits=3):
        result = comparison(frame, predictions, binary, 0 if cfg.smoke else 2000)
    result.update(run_id=pair, training=asdict(cfg), runs=runs, split_sha256=digest)
    folder = "smoke_comparison" if cfg.smoke else "comparison"
    if scratch:
        folder += "_scratch"
    directory = task.WORK / folder / pair
    directory.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame.from_dict(result["results"], orient="index").reindex(
        columns=[AP, "val_dr01_roc_auc", "val_dr1_f1", "val_dr1_recall_at_specificity_90",
                 "val_dr1_recall_at_specificity_95", "val_dr23_pr_auc", "val_dr3_f1", "val_5class_macro_f1"])
    table.to_csv(directory / "metrics.csv")
    if scratch:
        paired.to_csv(directory / "matched_epochs.csv", index=False)
        result["last_matched_epoch"] = paired.iloc[-1].to_dict()
    if not cfg.smoke:
        result["ap01_exceeds_all_references_and_control"] = all(
            result["results"]["multitask"][AP] > metrics[AP]
            for name, metrics in result["results"].items() if name != "multitask")
        print(table.round(4).to_string(na_rep="--"))
        for name, values in result["contrasts"].items():
            print(name, "AP01", values[AP])
        print("MultiTask AP01 above all references and control:",
              result["ap01_exceeds_all_references_and_control"])
    temp = directory / "comparison.tmp"
    temp.write_text(json.dumps(result, indent=2, allow_nan=False))
    temp.replace(directory / "comparison.json")
    print("Comparison:", directory, flush=True)
