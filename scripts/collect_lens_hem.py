"""Collect only the missing deterministic train scores for the LensNet HEM audit."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from scripts.replay_lens_detail_multitask import model_from_state
from src.classification.detail_multitask import DETAIL_MULTITASK_1024
from src.classification.detail_multitask_data import LOCAL_SHA, atomic_save, cohorts, image_loader
from src.classification.evaluation import sha256_file
from src.eyepacs_paths import CLASSIFICATION_RESULTS
from src.classification.train_detail_multitask import predict_heads
from src.eyepacs_paths import PROJECT_ROOT


MULTITASK = CLASSIFICATION_RESULTS / "hierarchy" / DETAIL_MULTITASK_1024 / DETAIL_MULTITASK_1024 / "20261208T192808Z-e5b4b689"
MULTITASK_SHA = "233f186e6cb33c4931f90b7fea5523c6e9d1af8cdd36bc51a2ce5f202fe90980"
CHECKPOINT = MULTITASK / "epochs/epoch_10.pt"
OUTPUT = PROJECT_ROOT / "runs/lens-hem-audit"


def provenance(path, digest, roster):
    fingerprint = sha256_file(path)
    if fingerprint != MULTITASK_SHA:
        raise ValueError(f"Unexpected epoch-10 SHA-256: {path}")
    return {"split_sha256": digest, "checkpoint_sha256": fingerprint, "epoch": 10, "amp": "cuda_bf16",
            "augmentation": False, "images": roster.image.tolist(), "grades": roster.level.tolist()}


def check_scores(saved, key):
    if saved["key"] != key:
        raise ValueError("Train score cache metadata and checkpoint do not match.")
    scores = saved["logits"]
    if scores.shape != (len(key["images"]), 2) or not scores.isfinite().all():
        raise ValueError("Invalid cached train scores.")
    return scores


def collect(output, workers):
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    rosters, digest = cohorts()
    roster = rosters["train"]
    key = provenance(CHECKPOINT, digest, roster)
    cache = output / "multitask_train_scores.pt"
    if cache.exists():
        check_scores(torch.load(cache, weights_only=True, map_location="cpu"), key)
        return
    device = torch.device("cuda")
    state = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
    if (state["epoch"], state["model_name"], state["image_size"], state["split_sha256"], state["source_sha256"]) != (
        10, DETAIL_MULTITASK_1024, 1024, digest, LOCAL_SHA,
    ):
        raise ValueError("Unexpected multitask checkpoint.")
    model = model_from_state(state, device)
    output.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    blocks = []
    for offset in range(0, len(roster), 4096):
        subset = roster.iloc[offset:offset + 4096]
        block_key = {**key, "images": subset.image.tolist(), "grades": subset.level.tolist()}
        path = output / f"multitask_train_{offset:05d}.pt"
        if path.exists():
            score = check_scores(torch.load(path, weights_only=True, map_location="cpu"), block_key)
        else:
            loader = image_loader(subset, batch_size=8, workers=workers, persistent_workers=False)
            frame = predict_heads(model, loader, device)
            if frame.index.tolist() != block_key["images"] or frame.grade.tolist() != block_key["grades"]:
                raise ValueError("Inference did not preserve the training roster.")
            score = torch.from_numpy(frame[["dr01_logit", "severity_logit"]].to_numpy(dtype=np.float32, copy=True))
            atomic_save({"key": block_key, "logits": score}, path)
        blocks.append(score)
        print(f"Multitask epoch-10 train inference {offset + len(subset)}/{len(roster)}", flush=True)
    seconds = perf_counter() - start
    atomic_save({"key": key, "logits": torch.cat(blocks), "wall_seconds": seconds}, cache)
    (output / "multitask_collection.json").write_text(json.dumps({"images": len(roster), "wall_seconds": seconds}, indent=2),
                                                      encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    collect(args.output, args.workers)
