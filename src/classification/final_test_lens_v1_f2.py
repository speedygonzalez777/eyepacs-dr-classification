"""Replay the two validation-pinned LensNet V1 F2 checkpoints."""

import argparse
import csv
from pathlib import Path

from filelock import FileLock
import numpy as np
import torch

from src.classification.checkpoint_selection import F2_MONITOR
from src.classification.evaluation import read_dataset, verify_checkpoint
from src.classification.final_test_backfill import (
    pinned_run, present, training_values, verify_pinned_checkpoint,
)
from src.classification.final_test_evaluation import COLUMNS, PROTOCOL, publish, row_for
from src.classification.final_test_inventory import Artifacts, OUTPUT, ROOT, WORK, relative
from src.classification.final_test_replay import endpoint_loss, replay, training_config


PINS = (
    ("tiny_f2", "lens_tiny_5class_f2", "20261205T174012Z-8c8c7ede", 77,
     "bf22ef712e815ab6586d8b0350ab7c842d2e3415df9b2bfb6070d9258f0c6a65"),
    ("kd", "lens_tiny_5class_kd_f2", "20261206T162657Z-519f1bca", 64,
     "31a79d152b6117f32482d4991d0cc74244e1b195863f0658630831aa459cf9a2"),
)


def prepare(pin, inventory, files, clean, manifest, images):
    import pandas as pd

    key, experiment, run_id, epoch, digest = pin
    entry = inventory[key]
    if (entry["epoch"], entry["sha256"], entry["manifest_sha256"]) != (str(epoch), digest, manifest):
        raise ValueError(f"Checkpoint inventory mismatch for {experiment}/{run_id}")
    path = ROOT / Path(entry["checkpoint"].replace("\\", "/"))
    row = dict(experiment=experiment, run_id=run_id, architecture="lens_tiny", status="unavailable",
               training_method="from_scratch", target="five_class", selection_metric=F2_MONITOR,
               checkpoint_epoch=str(epoch), best_history_epoch=str(epoch), checkpoint_sha256=digest,
               training_manifest_sha256=manifest, checkpoint_path=relative(path),
               config_source=relative(path.with_name("config.json")), history_source=relative(path.with_name("history.csv")))
    run = pinned_run(row, files, {})
    saved = verify_pinned_checkpoint(run, row)
    history = pd.read_csv(ROOT / run.history_source, float_precision="round_trip")
    verify_checkpoint(saved, run.meta, training_config(run), history, manifest, True)
    scores = saved["metrics"]
    operating = {"binary": saved["binary_decision_threshold"],
                 "pair": {s: scores[f"val_dr01_threshold_at_specificity_{s}"] for s in (90, 95)}}
    out = row_for(run, clean, manifest, images)
    if out["blocker"]:
        raise ValueError(f"{run.id}: {out['reason']}")
    out.update(record_id=f"{run.id}/epoch-{epoch}", row_role="checkpoint", archived_checkpoint_sha256=digest)
    out.update(training_values(run, out, [], files))
    cache_path = ROOT / f"runs/lensnet-generations/{key}_train.npz"
    if cache_path.is_file():
        train = clean.loc[clean.split.eq("train")].set_index("image")
        with np.load(cache_path, allow_pickle=False) as cache:
            ids, logits = cache["images"], cache["logits"]
            if (cache["checkpoint_sha256"].item() != digest or cache["manifest_sha256"].item() != manifest
                    or len(ids) != len(train) or set(ids) != set(train.index)
                    or logits.shape != (len(train), 5) or not np.isfinite(logits).all()):
                raise ValueError(f"Incorrect training logit provenance for {run.id}")
            losses = endpoint_loss(torch.from_numpy(logits), train.loc[ids, "level"].to_numpy(), True)
        out.update(train_eval_loss=losses["5class_ce"], train_eval_binary_bce=losses["binary_bce"],
                   train_eval_source=relative(cache_path))
    return run, out, operating


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", type=Path, default=ROOT.parent / "dataset/original/train")
    parser.add_argument("--workers", type=int, default=2, choices=range(5))
    parser.add_argument("--audit-only", action="store_true", help="Verify pins without evaluating or writing the CSV")
    args = parser.parse_args()
    images = args.images_dir.resolve()
    with FileLock(WORK / "queue.lock", timeout=0):
        with OUTPUT.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            columns = list(dict.fromkeys([*reader.fieldnames, *COLUMNS]))
            records = list(reader)
            rows = {r["record_id"]: r for r in records}
            if len(rows) != len(records):
                raise ValueError("Duplicate record IDs in the result CSV")
        with (ROOT / "docs/classification/lensnet_generations/checkpoint_manifest.csv").open(
            encoding="utf-8-sig", newline=""
        ) as stream:
            inventory = {r["key"]: r for r in csv.DictReader(stream)}
        clean, manifest = read_dataset("clean_dataset")
        files = Artifacts()
        jobs = [prepare(pin, inventory, files, clean, manifest, images) for pin in PINS]
        for run, row, operating in jobs:
            print(f"{run.id} | epoch {run.epoch} | F2 threshold {operating['binary']:.8f} | {relative(run.path)}", flush=True)
            if args.audit_only:
                continue
            previous = rows.get(row["record_id"])
            if previous:
                for key in ("checkpoint_sha256", "test_manifest_sha256", "checkpoint_epoch", "selection_metric"):
                    if previous[key] != str(row[key]):
                        raise ValueError(f"Existing checkpoint result has different {key}")
                if previous["status"] == "evaluated" and all(present(previous[key]) for key in ("loss", "5class_ce", "binary_bce")):
                    continue
            if not torch.cuda.is_available():
                raise RuntimeError("The fixed evaluation requires CUDA.")
            metrics = replay(run, clean, manifest, images, args.workers, save_for_ensemble=True, operating=operating)
            source = f"{PROTOCOL}:{relative(run.path)}"
            row.update(metrics, status="evaluated", queue_state="done", result_source=source, test_loss_source=source,
                       reason="Selected by original validation tuned F2", blocker="N/A")
            rows[row["record_id"]] = row
            publish(rows.values(), OUTPUT, columns)


if __name__ == "__main__":
    main()
