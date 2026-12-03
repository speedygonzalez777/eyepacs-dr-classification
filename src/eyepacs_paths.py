import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = Path(os.environ.get(
    "EYEPACS_DATASET_ROOT", PROJECT_ROOT / "dataset" / "original",
)).resolve()
REFERENCE_SPLIT = PROJECT_ROOT / "manifests" / "eyepacs_patient_split.csv"
REFERENCE_SPLIT_SHA256 = "886b344c0ac6bb1a72eb00fb0b95eec64fa8b2c4a137587da0d9b96908088371"
