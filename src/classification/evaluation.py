from hashlib import file_digest
import math
from pathlib import Path

import pandas as pd

from src.eyepacs_paths import DATASET_MANIFESTS, REFERENCE_SPLIT, REFERENCE_SPLIT_SHA256


SPLIT_COLUMNS = ["image", "patient_id", "level", "binary_label", "split"]
TEST_SIZE = 5270


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_split(path: Path) -> pd.DataFrame:
    rows = pd.read_csv(path, dtype={"image": str, "patient_id": str})
    if not set(SPLIT_COLUMNS).issubset(rows.columns):
        raise ValueError(f"{path} lacks the EyePACS split columns.")
    rows = rows[SPLIT_COLUMNS]
    if (
        rows.isna().any().any()
        or rows["image"].duplicated().any()
        or not rows["image"].str.fullmatch(r"[0-9]+_(?:left|right)").all()
        or not rows["patient_id"].eq(rows["image"].str.rsplit("_", n=1).str[0]).all()
        or not rows["level"].isin(range(5)).all()
        or not rows["binary_label"].eq(rows["level"].gt(0)).all()
        or set(rows["split"]) != {"train", "val", "test"}
        or rows.groupby("patient_id")["split"].nunique().gt(1).any()
    ):
        raise ValueError(f"Invalid EyePACS split or patient overlap in {path}.")
    return rows


def verify_split(path: Path, expected_hash: str | None = None) -> tuple[pd.DataFrame, str]:
    split_hash = sha256_file(path)
    if expected_hash is not None and split_hash != expected_hash:
        raise ValueError(f"Split checksum mismatch: {path}")
    if sha256_file(REFERENCE_SPLIT) != REFERENCE_SPLIT_SHA256:
        raise ValueError("The versioned EyePACS reference split has changed.")
    reference = read_split(REFERENCE_SPLIT)
    rows = read_split(path)
    for split in ("val", "test"):
        expected = reference.loc[reference["split"] == split].reset_index(drop=True)
        actual = rows.loc[rows["split"] == split].reset_index(drop=True)
        if not actual.equals(expected):
            raise ValueError(f"The {split} cohort differs from the original patient split.")
    train_images = rows.loc[rows["split"] == "train", "image"]
    expected_train = reference.loc[reference["image"].isin(train_images)].set_index("image")
    actual_train = rows.loc[rows["split"] == "train"].set_index("image")
    if not actual_train.equals(expected_train.reindex(actual_train.index)):
        raise ValueError("The training rows differ from the original patient assignments or labels.")
    if int(rows["split"].eq("test").sum()) != TEST_SIZE:
        raise ValueError(f"Expected {TEST_SIZE} test images.")
    return rows, split_hash


def read_dataset(name: str) -> tuple[pd.DataFrame, str]:
    path = DATASET_MANIFESTS[name]
    if name == "original":
        return verify_split(path, REFERENCE_SPLIT_SHA256)
    rows = read_split(path)
    if name == "clean_dataset":
        decisions = pd.read_csv(path, usecols=["keep"])["keep"]
        if not decisions.isin([0, 1]).all():
            raise ValueError("Invalid keep decision in clean dataset")
        rows = rows.loc[decisions.eq(1)]
    reference, _ = verify_split(REFERENCE_SPLIT, REFERENCE_SPLIT_SHA256)
    aligned = reference.set_index("image").reindex(rows.image)
    if not aligned.equals(rows.set_index("image")):
        raise ValueError("Filtered roster differs from original labels or patient assignments")
    return rows.reset_index(drop=True), sha256_file(path)


def verify_checkpoint(checkpoint, metadata, config, history, split_hash, five_class):
    for key in ("run_id", "experiment"):
        if checkpoint.get(key) != metadata.get(key):
            raise ValueError(f"Checkpoint {key} does not match the run configuration.")
    fields = ("model_name", "training_mode", "preprocessing", "image_size", "batch_size")
    if not five_class and any(key not in checkpoint for key in fields):
        raise ValueError("Binary checkpoint lacks its architecture or preprocessing metadata.")
    for key in fields:
        if key in checkpoint and checkpoint[key] != getattr(config, key):
            raise ValueError(f"Checkpoint {key} does not match the run configuration.")
    if checkpoint.get("split_sha256", split_hash) != split_hash:
        raise ValueError("The checkpoint was saved with a different split.")
    epoch = checkpoint["epoch"]
    selected = history.loc[history["epoch"].eq(epoch)]
    limit = metadata.get("training", {}).get("num_epochs")
    if not isinstance(epoch, int) or epoch < 1 or (limit is not None and epoch > limit) or len(selected) != 1:
        raise ValueError("Checkpoint epoch is missing or ambiguous in the run history.")
    monitor, saved_key = ("val_roc_auc", "best_val_roc_auc")
    if five_class:
        monitor, saved_key = ("val_binary_bce", "best_val_binary_bce")
    elif config.model_name == "convnext_tiny":
        monitor, saved_key = ("val_loss", "best_val_loss")
    if not math.isclose(float(selected.iloc[0][monitor]), checkpoint[saved_key], abs_tol=1e-10):
        raise ValueError("The checkpoint score differs from its recorded epoch.")
    if five_class:
        for key, value in checkpoint["metrics"].items():
            if not math.isclose(float(selected.iloc[0][key]), float(value), abs_tol=1e-10):
                raise ValueError(f"The checkpoint's {key} differs from its recorded epoch.")
