"""Training and paired evaluation for the frozen-encoder LensNet V4 experiment."""
import csv
import json
from pathlib import Path
import random

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.classification.checkpoint_selection import (
    CheckpointSelection, F2_MONITOR, GRADE_CE_MONITOR, MACRO_F1_MONITOR,
)
from src.classification.grade_resume import (
    capture_rng, commit_epoch, initialize_run, load_run, repair_epoch, restore_rng, write_run_metadata,
)
from src.classification.lens_v4 import BoundaryHead, EXPERIMENTS, KD_TEMPERATURE, KD_WEIGHT, objective
from src.classification.lens_v4_data import ROOT, PICO_SHA, load_head, read_vectors, teacher_targets
from src.classification.result_paths import new_run_id
from src.classification.train_convnext_tiny_5class import evaluate_grades
from src.classification.training_progress import (
    TrainingProgress, report_early_stopping, report_epoch_start, report_five_class_metrics, report_patience,
)
from src.eyepacs_paths import CLASSIFICATION_RESULTS

RESULTS = CLASSIFICATION_RESULTS / "fine_tuning/lens_v4_tiny"


def make_head(variant, training):
    return BoundaryHead(variant, training.mean(0), training.std(0, unbiased=False).clamp_min(1e-6))


def ranking(scores, labels):
    probabilities = scores.softmax(1).numpy()
    ap = average_precision_score(np.eye(5)[labels], probabilities, average=None)
    out = {f"val_grade_{j}_ap": float(val) for j, val in enumerate(ap)}
    out["val_5class_macro_ap"] = float(ap.mean())
    for i in [0, 2]:
        selected = np.isin(labels, [i, i+1])
        margin = (scores[selected, i+1] - scores[selected, i]).numpy()
        positive = labels[selected] == i+1
        out[f"val_pair_{i}{i+1}_ap"] = float(average_precision_score(positive, margin))
        out[f"val_pair_{i}{i+1}_auc"] = float(roc_auc_score(positive, margin))
    return out


def train_epoch(head, optimizer, dataset, batch, seed, device, kd):
    loader = DataLoader(dataset, batch_size=batch, shuffle=True, generator=torch.Generator().manual_seed(seed))
    head.train()
    total, hard, seen = 0., 0., 0
    with TrainingProgress(len(loader)) as progress:
        for x, y, teacher in loader:
            optimizer.zero_grad(set_to_none=True)
            loss, ce = objective(head(x.to(device)), y.to(device), teacher.to(device) if kd else None)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite V4 loss")
            loss.backward()
            optimizer.step()
            seen += len(y)
            total += loss.item() * len(y)
            hard += ce.item() * len(y)
            progress.update(total / seen)
    return total / seen, hard / seen


def train(variant=None, *, run=None, epochs=12, seed=42, batch_size=256, sample=None, inputs=None):
    state, repair = None, False
    if run is not None:
        run = Path(run).resolve()
        metadata, state, repair = load_run(run)
        if metadata.get("lens_v4_format") != 1 or metadata["run_id"] != run.name:
            raise ValueError("Expected a V4 run directory")
        variant = metadata["variant"]
        epochs, seed, batch_size, sample = (metadata["training"][k]
                                            for k in ("epochs", "seed", "batch_size", "sample"))
    if variant not in EXPERIMENTS or epochs < 1 or batch_size < 1 or not 0 <= seed < 2**32:
        raise ValueError("Invalid training arguments")
    experiment = EXPERIMENTS[variant]
    rows, vectors, provenance = inputs if inputs is not None else read_vectors(sample)
    if sample != provenance["sample"]:
        raise ValueError("Sample and data do not match")
    targets = {s: torch.tensor(frame.level.tolist()) for s, frame in rows.items()}
    kd = variant == "split_kd23"
    teacher, teacher_hash = (teacher_targets(rows["train"], provenance["manifest_sha256"], sample) if kd
                             else (torch.zeros(len(rows["train"])), None))
    supervision = ({"weights": PICO_SHA, "cache": teacher_hash, "temperature": KD_TEMPERATURE,
                    "weight": KD_WEIGHT} if kd else None)
    settings = dict(seed=seed, batch_size=batch_size, epochs=epochs, sample=sample, lr=3e-4, weight_decay=.01)
    ds = TensorDataset(vectors["train"], targets["train"], teacher)
    val = DataLoader(TensorDataset(vectors["val"], targets["val"]), batch_size=batch_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    head = make_head(variant, vectors["train"]).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=settings["lr"], weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    selection = CheckpointSelection(MACRO_F1_MONITOR, .001, 12, 0)
    history, best, start = [], {}, 1
    if run is None:
        root = RESULTS if sample is None else ROOT / "smoke"
        run = root / experiment / new_run_id()
        metadata = dict(experiment=experiment, run_id=run.name, lens_v4_format=1, variant=variant,
                        classes=list(range(5)), data=provenance, training=settings, teacher=supervision,
                        resume_training=True, checkpoint_monitor=MACRO_F1_MONITOR)
        initialize_run(run, metadata)
    elif (metadata["data"] != provenance or metadata["training"] != settings
          or metadata["experiment"] != experiment or metadata["teacher"] != supervision):
        raise ValueError("Run, input shards or teacher changed since training")
    if repair:
        write_run_metadata(run, metadata)
    if state is not None:
        saved = state["checkpoint"]
        if saved["run_id"] != run.name or saved["data"] != provenance or saved["experiment"] != experiment:
            raise ValueError("Unexpected resume checkpoint")
        head.load_state_dict(saved["model_state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        scheduler.load_state_dict(saved["scheduler_state_dict"])
        selection.load_state_dict(state["early_stopping"])
        restore_rng(state["rng"], device)
        history, best, start = state["history"], state["best"], saved["epoch"] + 1
        repair_epoch(run, state)
        if state["stopped"]:
            return run

    print(f"Run directory: {run}", flush=True)
    for epoch in range(start, epochs + 1):
        report_epoch_start(epoch, epochs, sum(p.numel() for p in head.parameters()))
        total, ce = train_epoch(head, optimizer, ds, batch_size, seed + epoch, device, kd)
        scores = evaluate_grades(head, val, device, amp_dtype=None, min_specificity=.90)
        with torch.inference_mode():
            logits = torch.cat([head(x.to(device)).cpu() for x, _ in val])
        scores.update(ranking(logits, targets["val"].numpy()))
        scores.update(epoch=epoch, train_5class_ce=ce, train_loss=total, learning_rate=optimizer.param_groups[0]["lr"])
        history.append(scores)
        report_five_class_metrics(scores)
        improved, stop = selection.update(scores[MACRO_F1_MONITOR], epoch)
        selectors = {"best_model.pt": MACRO_F1_MONITOR, "best_macro_f1_model.pt": MACRO_F1_MONITOR} if improved else {}
        for file, monitor, direction in (("best_val_ce_model.pt", GRADE_CE_MONITOR, -1),
                                         ("best_tuned_f2_model.pt", F2_MONITOR, 1)):
            if direction * scores[monitor] > best.get(monitor, -float("inf")):
                best[monitor] = direction * scores[monitor]
                selectors[file] = monitor
        scheduler.step()
        checkpoint = dict(epoch=epoch, experiment=experiment, run_id=run.name, metrics=scores,
                          split_sha256=provenance["manifest_sha256"], model_state_dict=head.state_dict(),
                          optimizer_state_dict=optimizer.state_dict(), scheduler_state_dict=scheduler.state_dict(),
                          data=provenance, teacher=supervision)
        commit_epoch(run, checkpoint, history, selectors,
                     dict(metadata=metadata, early_stopping=selection.state_dict(), best=best,
                          stopped=stop, rng=capture_rng(device)))
        report_patience(selection.stale_epochs, selection.min_delta, selection.patience)
        if stop:
            report_early_stopping(MACRO_F1_MONITOR, epoch=epoch, best=selection.best)
            break
    return run


def paired_stats(labels, patients, predictions, draws=2000):
    """Patient-clustered resampling. All arms use the same draws and validation roster."""
    if draws < 1:
        raise ValueError("Positive bootstrap draw count required")
    _, index = np.unique(patients, return_inverse=True)
    n = index.max() + 1
    def metrics(matrix):
        tp2 = 2 * matrix.diagonal(axis1=-2, axis2=-1)
        f = tp2 / (matrix.sum(-1) + matrix.sum(-2)).clip(min=1)
        return np.stack((f.mean(-1), f[..., 1], f[..., 3]), axis=-1)
    rng = np.random.default_rng(42)
    matrices = []
    for pred in predictions:
        cells = 25 * index + labels * 5 + pred
        matrices.append(np.bincount(cells, minlength=n * 25).reshape(n, 5, 5))
    data = np.stack(matrices, axis=1)
    full = data.sum(axis=0)
    samples = []
    for i in range(0, draws, 100):
        w = rng.multinomial(n, np.full(n, 1/n), size=min(100, draws-i))
        samples.append(metrics((w.astype(float) @ data.reshape(n, -1).astype(float)).reshape(len(w), -1, 5, 5)))
    return full, metrics(full), np.concatenate(samples)


@torch.inference_mode()
def compare(runs, inputs=None, *, last=True, draws=2000):
    models = [load_head(Path(run), last) for run in runs]
    first = models[0][1]
    rows, vectors, provenance = inputs if inputs is not None else read_vectors(first["training"]["sample"])
    y = rows["val"].level.to_numpy()
    results, predictions = {}, []
    for head, cfg, epoch in models:
        key = cfg["variant"]
        if (key in results or cfg["training"] != first["training"] or cfg["data"] != provenance
                or (last and epoch != first["training"]["epochs"])):
            raise ValueError("Comparison needs distinct arms with matched completed runs, seed and cohort")
        z = torch.cat([head(x) for x in vectors["val"].split(cfg["training"]["batch_size"])])
        predictions.append(z.argmax(1).numpy())
        results[key] = dict(epoch=epoch, run_id=cfg["run_id"], **ranking(z, y))
    cm, points, boot = paired_stats(y, rows["val"].patient_id.to_numpy(), predictions, draws)
    keys = list(results)
    for i, key in enumerate(keys):
        results[key].update(confusion=cm[i].tolist(), macro_f1=points[i, 0], dr1_f1=points[i, 1], dr3_f1=points[i, 2])
        for j in range(i):
            limits = np.quantile(boot[:, i] - boot[:, j], [.025, .975], axis=0)
            results[key]["versus_" + keys[j]] = {
                name: dict(delta=float(delta), ci95=ci.tolist())
                for name, delta, ci in zip(("macro_f1", "dr1_f1", "dr3_f1"), points[i]-points[j], limits.T)
            }
    return results


def series(variants, seeds, epochs, batch_size, sample):
    inputs = read_vectors(sample)
    if "split_kd23" in variants:
        teacher_targets(inputs[0]["train"], inputs[2]["manifest_sha256"], sample)
    if len(set(variants)) != len(variants) or len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate arm or seed")
    path = ROOT / ("smoke-series" if sample is not None else "series") / new_run_id()
    path.mkdir(parents=True, exist_ok=False)
    print(f"Series directory: {path}", flush=True)
    summary = []
    for seed in seeds:
        runs = [train(v, epochs=epochs, seed=seed, batch_size=batch_size, sample=sample, inputs=inputs)
                for v in variants]
        for last in (True, False):
            tag = "fixed" if last else "best"
            if last and any(len((r / "history.csv").read_text().splitlines()) != epochs + 1 for r in runs):
                continue
            result = compare(runs, inputs, last=last)
            (path / f"{tag}_{seed}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            for name, row in result.items():
                cm = row["confusion"]
                numbers = {k: v for k, v in row.items() if isinstance(v, (str, int, float))}
                summary.append(dict(selection=tag, seed=seed, variant=name, **numbers,
                                    dr0_to_1=cm[0][1], dr1_to_0=cm[1][0],
                                    dr2_to_3=cm[2][3], dr3_to_2=cm[3][2]))
    with (path / "summary.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    return path
