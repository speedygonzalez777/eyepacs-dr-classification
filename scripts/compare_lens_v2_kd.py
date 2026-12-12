"""Compare saved LensNet checkpoints on clean train/validation only."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

from audit_lens_generations import (
    BEST, CASES, CE, F2, MACRO, OUT, FrozenEncoder, add_v2_kd_cases, directory, extract, roster, sha256,
)
from report_lens_generations import adjacent_rows, bootstrap_pair, class_rows, fit, metrics, representation
from src.classification.checkpoint_selection import MACRO_F1_MONITOR, CheckpointSelection
from src.eyepacs_paths import CLEAN_DATASET_MANIFEST


FEATURES = ("s1_gap", "s2_gap", "s3_gap", "s4_gap", "s34_gap", "fusion", "embedding")


def aligned(path, checkpoint_hash, digest, rows):
    with np.load(path) as data:
        if (str(data["checkpoint_sha256"]) != checkpoint_hash or str(data["manifest_sha256"]) != digest):
            raise ValueError(f"Provenance mismatch in {path}")
        index = pd.Index(data["images"]).get_indexer([row["image"] for row in rows])
        if (index < 0).any():
            raise ValueError(f"Image roster mismatch in {path}")
        return {key: representation(data, key)[index] for key in (*FEATURES, "logits")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v2-kd-run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--bootstrap", action="store_true", help="Pair validation resamples by patient at epoch 60.")
    args = parser.parse_args()
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    run = args.v2_kd_run.resolve()
    kd_cases = add_v2_kd_cases(run)
    kd_selections = {f"v2kd_{key}": filename for key, filename in
                     (("macro", MACRO), ("ce", CE), ("f2", F2), ("primary", BEST))}
    for key, filename in kd_selections.items():
        CASES[key] = ("knowledge_distillation", run, filename, True)

    filenames = (*kd_selections.values(), *(CASES[key][2] for key in kd_cases), "last_checkpoint.pt")
    history = pd.read_csv(run / "history.csv", float_precision="round_trip")
    metadata = json.loads((run / "config.json").read_text(encoding="utf-8"))
    selection = CheckpointSelection(MACRO_F1_MONITOR, metadata["min_delta_macro_f1"],
                                    metadata["training"]["early_stopping_patience"],
                                    metadata["training"]["warmup_epochs"])
    patience_epoch = None
    for row in history.itertuples():
        previous = selection.patience_reference
        selection.update(getattr(row, MACRO_F1_MONITOR), int(row.epoch))
        if selection.patience_reference != previous:
            patience_epoch = int(row.epoch)
    fields = (MACRO_F1_MONITOR, "val_5class_ce", "val_binary_tuned_f2", "val_5class_qwk")
    selections = {}
    for filename in filenames:
        payload = torch.load(run / filename, weights_only=True, map_location="cpu", mmap=True)
        checkpoint = payload.get("checkpoint", payload)
        historical = history.set_index("epoch").loc[checkpoint["epoch"]]
        if any(checkpoint["metrics"][field] != historical[field] for field in fields):
            raise ValueError(f"{filename} disagrees with training history.")
        selections[filename] = {"epoch": checkpoint["epoch"], "sha256": sha256(run / filename),
                                **{field: checkpoint["metrics"][field] for field in fields}}
    historical_best = history.loc[history[MACRO_F1_MONITOR].idxmax()]
    audit = {"raw_best_epoch": int(historical_best.epoch), "raw_best": historical_best[MACRO_F1_MONITOR],
             "patience_reference_epoch": patience_epoch, **selection.state_dict(), "files": selections}
    (destination / "selection.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)

    keys = [*kd_cases, "v2kd_macro", "v2kd_ce", "v2kd_f2", "v2_60", "v2_39", "v2_51",
            "kd", "kd_ce", "dual_macro"]
    # All models fit on the same stratified training subset and score the full validation split.
    full_rows = roster()
    rng = np.random.default_rng(42)
    grades = np.array([int(row["level"]) for row in full_rows["train"]])
    picked = [rng.choice(indices, min(len(indices), 600), replace=False)
              for grade in range(5) if len(indices := np.flatnonzero(grades == grade))]
    train_rows = [full_rows["train"][i] for i in sorted(np.concatenate(picked))]
    rows = {**full_rows, "train": train_rows}
    y = {split: np.array([int(row["level"]) for row in group]) for split, group in rows.items()}
    digest = sha256(CLEAN_DATASET_MANIFEST)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    overall, classes, probes, probe_classes, adjacent, matrices = [], [], [], [], [], {}
    results_by_epoch = {}
    paired_keys = (f"v2kd_{run.name}_e60", "v2_60")
    paired_predictions = {}
    with threadpool_limits(limits=4), ThreadPoolExecutor(12) as decoder, ThreadPoolExecutor(1) as prefetch:
        for key in keys:
            path = directory(key) / CASES[key][2]
            checkpoint = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
            epoch = checkpoint["epoch"]
            identity = (path.parent, epoch)
            if identity in results_by_epoch:
                # Selection files from the same epoch must contain the same weights.
                original = torch.load(results_by_epoch[identity], weights_only=True, map_location="cpu", mmap=True)
                state = checkpoint["model_state_dict"]
                if state.keys() == original["model_state_dict"].keys() and all(
                    torch.equal(tensor, original["model_state_dict"][name]) for name, tensor in state.items()
                ):
                    continue
            results_by_epoch[identity] = path
            checkpoint_hash = sha256(path)
            archive = OUT / f"{key}.json"
            cached = (archive.exists() and json.loads(archive.read_text(encoding="utf-8"))["sha256"] == checkpoint_hash
                      and all((OUT / f"{key}_{split}.npz").exists() for split in rows))
            if not cached:
                encoder = FrozenEncoder(key, digest, compact=True)
                for split, group in rows.items():
                    extract(key, encoder, split, group, decoder, prefetch, output_dir=destination)
                del encoder
            train, val = (aligned((OUT if cached else destination) / f"{key}_{split}.npz", checkpoint_hash,
                                  digest, rows[split]) for split in rows)
            base = {"key": key, "epoch": epoch, "checkpoint": CASES[key][2], "sha256": checkpoint_hash}
            probability = softmax(val["logits"], axis=1)
            if args.bootstrap and key in paired_keys:
                paired_predictions[key] = {"native": probability}
            overall.append({**base, **metrics(y["val"], probability)})
            classes.extend({**base, **row} for row in class_rows(y["val"], probability))
            adjacent.extend({**base, **row} for row in adjacent_rows(y["val"], val["logits"]))
            matrices[key] = confusion_matrix(y["val"], probability.argmax(1), labels=range(5)).tolist()
            for feature in FEATURES:
                scaler = StandardScaler().fit(train[feature])
                x, z = scaler.transform(train[feature]), scaler.transform(val[feature])
                pca = PCA(n_components=48, svd_solver="covariance_eigh").fit(x)
                x, z = pca.transform(x), pca.transform(z)
                post = StandardScaler().fit(x)
                prob, = fit(post.transform(x), y["train"], post.transform(z))
                if key in paired_predictions:
                    paired_predictions[key][feature] = prob
                entry = {**base, "feature": feature}
                probes.append({**entry, **metrics(y["val"], prob)})
                probe_classes.extend({**entry, **row} for row in class_rows(y["val"], prob))
            for name, table in (("metrics", overall), ("classes", classes), ("adjacent", adjacent),
                                ("probes", probes), ("probe_classes", probe_classes)):
                pd.DataFrame(table).to_csv(destination / f"{name}.csv", index=False)
            (destination / "confusion.json").write_text(json.dumps(matrices, indent=2), encoding="utf-8")
            print(f"{key} epoch {epoch} finished", flush=True)
    if args.bootstrap:
        kd, ce = (paired_predictions[key] for key in paired_keys)
        patients = np.array([row["patient_id"] for row in rows["val"]])
        contrasts = [{"feature": feature, **bootstrap_pair(y["val"], patients, kd[feature], ce[feature])}
                     for feature in kd]
        pd.DataFrame(contrasts).to_csv(destination / "paired_bootstrap_epoch_60.csv", index=False)


if __name__ == "__main__":
    main()
