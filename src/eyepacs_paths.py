import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_ROOT = PROJECT_ROOT / "dataset" / "original"
ARCHIVED_DATASET = Path("data/eyepacs_raw")
MANIFESTS = PROJECT_ROOT / "manifests"
CLASSIFICATION_RESULTS = PROJECT_ROOT / "results" / "classification"
DATASET_ROOT = Path(os.environ.get(
    "EYEPACS_DATASET_ROOT", DEFAULT_DATASET_ROOT,
)).resolve()
PREPROCESSED_ROOT = PROJECT_ROOT.parent / "dataset" / "preprocessed"
REFERENCE_SPLIT = MANIFESTS / "original" / "split.csv"
REFERENCE_SPLIT_SHA256 = "886b344c0ac6bb1a72eb00fb0b95eec64fa8b2c4a137587da0d9b96908088371"

AUTOMORPH_SPLIT = MANIFESTS / "eyeq_automorph" / "split.csv"
TRAIN_EVAL_MANIFEST = MANIFESTS / "train_eval" / "convnext_tiny_seed42.csv"
CLEAN_DATASET_MANIFEST = MANIFESTS / "clean_dataset" / "manifest.csv"
DATASET_MANIFESTS = {
    "original": REFERENCE_SPLIT,
    "eyeq_automorph": AUTOMORPH_SPLIT,
    "clean_dataset": CLEAN_DATASET_MANIFEST,
}


def project_path(path: str | Path) -> Path:
    path = Path(path)
    return (path if path.is_absolute() else PROJECT_ROOT / path).resolve()
