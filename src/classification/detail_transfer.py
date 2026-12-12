"""Verify and import the archived Dual's local branch, including BatchNorm buffers."""
import json
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from src.classification.evaluation import sha256_file, verify_checkpoint
from src.classification.training_config import TrainingConfig
from src.classification.result_paths import resolve_result_path
from src.classification.detail_dr01 import DETAIL_FINETUNE, load_detail_dr01


SOURCE_EXPERIMENT = "lens_dual_tiny_5class_f2"
SOURCE_RUN = "dual-20261207T021419Z-baseline"
SOURCE_FILE = "best_macro_f1_model.pt"
SOURCE_EPOCH = 56
SOURCE_SHA256 = "ee6699a9d147c4e2cc1817ba80830d06344736beba6c34f0eda0b0a265a6df1a"
DETAIL_768_RUN = "20261207T215446Z-3aca4c49"
DETAIL_768_CHECKPOINTS = {
    8: ("best_tuned_f2_model.pt", "val_binary_tuned_f2", "d3801fdc9fcd117981ef96771075736f426268d80e25a38f1f2e9732ed0d4256"),
    10: ("best_model.pt", "val_dr01_roc_auc", "49e6071082981e46df29f5b673d7cc3ba8e91148981d32ab40c94acbe9b9b1ea"),
    17: ("best_pr_auc_model.pt", "val_dr01_pr_auc", "8145986833c6eeb9f3bb81d73d4d57d1d0e1a828fdabb910f7ce6a5f8a3b1dfb"),
}
DETAIL_1024_START_EPOCH = 10


def load_detail_768_transfer(epoch, split_hash, device="cpu"):
    filename, monitor, expected = DETAIL_768_CHECKPOINTS[epoch]
    directory = resolve_result_path(
        Path("results/classification/fine_tuning") / DETAIL_FINETUNE / DETAIL_FINETUNE / DETAIL_768_RUN,
    )
    metadata = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    history = pd.read_csv(directory / "history.csv", float_precision="round_trip")
    path = directory / filename
    if sha256_file(path) != expected:
        raise ValueError(f"Unexpected Detail source checkpoint digest: {path}")
    model, checkpoint = load_detail_dr01(path, device)
    if (metadata["experiment"] != DETAIL_FINETUNE or metadata["run_id"] != DETAIL_768_RUN
            or metadata["training"]["image_size"] != 768 or metadata["training"]["preprocessing"] != "crop_clahe_resize"
            or metadata["data"]["dataset"] != "clean_dataset" or metadata["classes"] != [0, 1]
            or metadata["data"]["split_sha256"] != split_hash or checkpoint["split_sha256"] != split_hash
            or checkpoint["model_name"] != DETAIL_FINETUNE or checkpoint["epoch"] != epoch
            or checkpoint["checkpoint_monitor"] != monitor or int(history.loc[history[monitor].idxmax(), "epoch"]) != epoch
            or history.loc[history.epoch.eq(epoch), monitor].item() != checkpoint["metrics"][monitor]):
        raise ValueError(f"Detail source checkpoint does not match the archived experiment: {path}")
    return model, {"experiment": DETAIL_FINETUNE, "run_id": DETAIL_768_RUN, "filename": filename,
                   "epoch": epoch, "sha256": expected, "image_size": 768}


def load_dual_detail(model, split_hash):
    directory = resolve_result_path(
        Path("results/classification/from_scratch/lens_dual_tiny") / SOURCE_EXPERIMENT / SOURCE_RUN,
    )
    metadata = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    config = TrainingConfig(**metadata["training"])
    if (metadata["experiment"] != SOURCE_EXPERIMENT or metadata["run_id"] != SOURCE_RUN
            or metadata["data"]["dataset"] != "clean_dataset" or metadata["data"]["split_sha256"] != split_hash
            or metadata["target"] != "level" or metadata["classes"] != [0, 1, 2, 3, 4]
            or config.preprocessing != "crop_clahe_resize" or config.lens_detail_size != 768
            or config.model_name != "lens_dual_tiny" or config.kd_teacher_run):
        raise ValueError("The archived Dual architecture, cache or split does not match the Detail transfer preset.")
    path = directory / SOURCE_FILE
    if sha256_file(path) != SOURCE_SHA256:
        raise ValueError(f"Unexpected source checkpoint digest: {path}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if checkpoint["epoch"] != SOURCE_EPOCH:
        raise ValueError(f"The source checkpoint must be from epoch {SOURCE_EPOCH}.")
    history = pd.read_csv(directory / "history.csv", float_precision="round_trip")
    verify_checkpoint(checkpoint, metadata, config, history, split_hash, True, use_best_macro_f1=True)
    head = nn.Linear(256, 5)
    state = checkpoint["model_state_dict"]
    for prefix, destination in (("detail_encoder.", model.encoder), ("detail_pool.", model.pool),
                                ("local_classifier.", head)):
        destination.load_state_dict(
            {name.removeprefix(prefix): value for name, value in state.items() if name.startswith(prefix)}, strict=True,
        )
    provenance = {
        "experiment": SOURCE_EXPERIMENT, "run_id": SOURCE_RUN, "filename": SOURCE_FILE,
        "epoch": SOURCE_EPOCH, "sha256": SOURCE_SHA256, "batch_size": config.batch_size,
        "archived_metrics": {key: value for key, value in checkpoint["metrics"].items() if key.startswith("val_local_dr01_")},
    }
    return head, provenance
