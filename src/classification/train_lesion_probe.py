"""Matched five-grade probes on frozen LensNet and lesion features."""
import json
from pathlib import Path
import random

import numpy as np
from sklearn.metrics import average_precision_score
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.classification.checkpoint_selection import (
    CheckpointSelection, F2_MONITOR, GRADE_CE_MONITOR, MACRO_F1_MONITOR,
)
from src.classification.evaluation import sha256_file
from src.classification.grade_resume import (
    capture_rng, commit_epoch, initialize_run, load_run, repair_epoch, restore_rng, write_run_metadata,
)
from src.classification.lesion_cache import blocks, cache_provenance, cohorts, load_shard, shard_key
from src.classification.result_paths import new_run_id
from src.classification.train_convnext_tiny_5class import evaluate_grades
from src.classification.training_progress import (
    TrainingProgress, report_early_stopping, report_epoch_start, report_five_class_metrics, report_patience,
)
from src.eyepacs_paths import CLASSIFICATION_RESULTS

BASE = "lens_v2_tiny_5class_kd_frozen_probe"
FUSION = "lens_v2_tiny_5class_kd_frozen_lesion_probe"
EXPERIMENTS = (BASE, FUSION)


def read_features(directory, sample):
    provenance = json.loads((directory / "provenance.json").read_text(encoding="utf-8"))
    rows, digest = cohorts(sample)
    expected = cache_provenance(digest, provenance["segmenter"], sample, provenance["maps"])
    if provenance != expected:
        raise ValueError("Cache provenance does not match the requested cohort or feature schema")
    pieces = {"train": [], "val": []}
    hashes = {}
    for split, path, subset in blocks(directory, rows):
        data = load_shard(path, shard_key(provenance, subset))
        pieces[split].append(torch.cat((data["embedding"], data["lesion"]), dim=1))
        hashes[path.name] = sha256_file(path)
    return rows, {split: torch.cat(chunks) for split, chunks in pieces.items()}, {**provenance, "shards": hashes}


def normalize_features(features, experiment):
    center = features["train"].mean(dim=0)
    scale = features["train"].std(dim=0, unbiased=False).clamp_min(1e-6)
    result = {split: (values - center) / scale for split, values in features.items()}
    if experiment == BASE:
        for values in result.values():
            values[:, 192:] = 0
    return result, center, scale


def make_head(width):
    return nn.Sequential(nn.Linear(width, 128), nn.LayerNorm(128), nn.GELU(),
                         nn.Dropout(0.20), nn.Linear(128, 5))


@torch.inference_mode()
def predict(model, loader, device):
    model.eval()
    return torch.cat([model(x.to(device)).cpu() for x, _ in loader])


def train(cache=None, experiment=None, *, run=None, epochs=40, seed=42, batch_size=256, sample=None):
    if run is not None:
        run = run.resolve()
        metadata, state, repair_config = load_run(run)
        experiment = metadata["experiment"]
        if experiment not in EXPERIMENTS or metadata.get("probe_format") != 1:
            raise ValueError("Not a frozen lesion probe run")
        cache = Path(metadata["cache"])
        epochs, seed, batch_size, sample = (metadata["training"][key]
                                           for key in ("epochs", "seed", "batch_size", "sample"))
    else:
        state, repair_config = None, False
    if experiment not in EXPERIMENTS or batch_size < 1 or epochs < 1 or seed < 0:
        raise ValueError("Invalid probe training settings")
    rows, features, provenance = read_features(cache, sample)
    if provenance["segmenter"] == "main" and sample is None:
        raise ValueError("Main weights include RETLES. Use the external branch for full-cohort comparison.")
    features, center, scale = normalize_features(features, experiment)
    targets = {split: torch.tensor(subset.level.tolist()) for split, subset in rows.items()}
    datasets = {split: TensorDataset(values, targets[split]) for split, values in features.items()}
    val = DataLoader(datasets["val"], batch_size=batch_size)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    head = make_head(center.numel()).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    selection = CheckpointSelection(MACRO_F1_MONITOR, 0.001, 12, 0)
    history, best, start = [], {}, 1
    if run is None:
        root = CLASSIFICATION_RESULTS / "fine_tuning/lens_v2_tiny"
        if sample is not None:
            root = cache.parent / "probe-smoke-runs"
        run = root / experiment / new_run_id()
        metadata = {"experiment": experiment, "run_id": run.name, "probe_format": 1,
                    "cache": str(cache.resolve()), "classes": list(range(5)), "data": provenance,
                    "training": {"seed": seed, "epochs": epochs, "batch_size": batch_size, "sample": sample,
                                 "learning_rate": 3e-4, "weight_decay": 1e-2},
                    "resume_training": True, "checkpoint_monitor": MACRO_F1_MONITOR}
        initialize_run(run, metadata)
    elif metadata["data"] != provenance:
        raise ValueError("Feature cache changed since the run was created")
    if repair_config:
        write_run_metadata(run, metadata)
    if state is not None:
        saved = state["checkpoint"]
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
        generator = torch.Generator().manual_seed(seed + epoch)
        train_loader = DataLoader(datasets["train"], batch_size=batch_size, shuffle=True, generator=generator)
        report_epoch_start(epoch, epochs, sum(parameter.numel() for parameter in head.parameters()))
        head.train()
        total, seen = 0.0, 0
        with TrainingProgress(len(train_loader)) as progress:
            for values, labels in train_loader:
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(head(values.to(device)), labels.to(device))
                loss.backward()
                optimizer.step()
                total += loss.item() * len(labels)
                seen += len(labels)
                progress.update(total / seen)
        scores = evaluate_grades(head, val, device, amp_dtype=None, min_specificity=0.90)
        probabilities = predict(head, val, device).softmax(1).numpy()
        ap = average_precision_score(np.eye(5)[targets["val"].numpy()], probabilities, average=None)
        scores.update({"epoch": epoch, "train_5class_ce": total / seen, "learning_rate": optimizer.param_groups[0]["lr"],
                       "val_5class_macro_ap": float(ap.mean()),
                       **{f"val_grade_{grade}_ap": float(value) for grade, value in enumerate(ap)}})
        history.append(scores)
        report_five_class_metrics(scores)
        improved, stop = selection.update(scores[MACRO_F1_MONITOR], epoch)
        selectors = {"best_model.pt": MACRO_F1_MONITOR, "best_macro_f1_model.pt": MACRO_F1_MONITOR} if improved else {}
        for name, monitor, direction in (("best_val_ce_model.pt", GRADE_CE_MONITOR, -1),
                                         ("best_tuned_f2_model.pt", F2_MONITOR, 1)):
            if direction * scores[monitor] > best.get(monitor, -float("inf")):
                best[monitor] = direction * scores[monitor]
                selectors[name] = monitor
        scheduler.step()
        checkpoint = {"epoch": epoch, "experiment": experiment, "run_id": run.name, "metrics": scores,
                      "split_sha256": provenance["manifest_sha256"], "model_state_dict": head.state_dict(),
                      "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(),
                      "feature_center": center, "feature_scale": scale, "data": provenance}
        commit_epoch(run, checkpoint, history, selectors,
                     {"metadata": metadata, "early_stopping": selection.state_dict(), "best": best,
                      "stopped": stop, "rng": capture_rng(device)})
        report_patience(selection.stale_epochs, selection.min_delta, selection.patience)
        if stop:
            report_early_stopping(MACRO_F1_MONITOR, epoch=epoch, best=selection.best)
            break
    return run


def compare(baseline, fusion, *, draws=2000):
    if draws < 1:
        raise ValueError("Bootstrap requires at least one draw")
    metadata = [json.loads((run / "config.json").read_text(encoding="utf-8")) for run in (baseline, fusion)]
    first, second = metadata
    if ([config["experiment"] for config in metadata] != list(EXPERIMENTS)
            or first["training"] != second["training"] or first["data"] != second["data"]):
        raise ValueError("Expected matched baseline and fusion runs")
    rows, features, provenance = read_features(Path(first["cache"]), first["training"]["sample"])
    if first["data"] != provenance:
        raise ValueError("Feature cache changed since training")
    target = rows["val"].level.to_numpy()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    predictions = []
    for run, config in zip((baseline, fusion), metadata, strict=True):
        checkpoint = torch.load(run / "best_macro_f1_model.pt", weights_only=True, map_location="cpu")
        if (checkpoint["data"] != provenance or checkpoint["experiment"] != config["experiment"]
                or checkpoint["run_id"] != config["run_id"]):
            raise ValueError(f"Checkpoint identity mismatch in {run}")
        values = (features["val"] - checkpoint["feature_center"]) / checkpoint["feature_scale"]
        if config["experiment"] == BASE:
            values[:, 192:] = 0
        head = make_head(values.shape[1]).to(device)
        head.load_state_dict(checkpoint["model_state_dict"], strict=True)
        loader = DataLoader(TensorDataset(values, torch.tensor(target)), batch_size=config["training"]["batch_size"])
        predictions.append(predict(head, loader, device).argmax(1).numpy())
    _, patient = np.unique(rows["val"].patient_id.to_numpy(), return_inverse=True)
    patient_count = int(patient.max()) + 1

    def metrics(prediction, weights=None):
        matrix = np.bincount(5 * target + prediction, weights=weights, minlength=25).reshape(5, 5)
        denominator = matrix.sum(0) + matrix.sum(1)
        f1 = np.divide(2 * matrix.diagonal(), denominator, out=np.zeros(5), where=denominator > 0)
        return np.array([f1.mean(), f1[1], f1[3]])

    before, after = map(metrics, predictions)
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(draws):
        weights = np.bincount(rng.integers(patient_count, size=patient_count), minlength=patient_count)[patient]
        differences.append(metrics(predictions[1], weights) - metrics(predictions[0], weights))
    intervals = np.quantile(differences, (0.025, 0.975), axis=0).T
    return {name: {"baseline": float(before[i]), "fusion": float(after[i]),
                   "delta": float(after[i] - before[i]), "patient_bootstrap_95ci": intervals[i].tolist()}
            for i, name in enumerate(("macro_f1", "dr1_f1", "dr3_f1"))}

