"""Verify the common quality table, summarize it, and publish the full-cleaning experiment."""
from tempfile import NamedTemporaryFile
import json
from pathlib import Path

import pandas as pd

from src.eyepacs_paths import AUTOMORPH_SPLIT, PROJECT_ROOT as ROOT

from src.data.grade_automorph import (
    FIELDS, M0_M1, PROBS, SPEC_PATH, WRAPPER,
    valid_prediction,
)
from src.data.eyeq import digest, load_annotations, read_rows
from src.eyepacs_paths import REFERENCE_SPLIT, REFERENCE_SPLIT_SHA256


OUTPUT = AUTOMORPH_SPLIT.parent


def main():
    baseline_path = REFERENCE_SPLIT
    if digest(baseline_path) != REFERENCE_SPLIT_SHA256:
        raise ValueError("Baseline manifest checksum mismatch")
    base = read_rows(baseline_path)
    quality_path = ROOT / "metadata/automorph/qualityLabels.csv"
    receipt = json.loads(quality_path.with_name("provenance.json").read_bytes())
    if digest(quality_path) != receipt["quality_labels_sha256"] or digest(SPEC_PATH) != receipt["quality_model_sha256"]:
        raise ValueError("Quality labels or AutoMorph configuration differ from the recorded source")
    quality = read_rows(quality_path)
    if list(quality.columns) != FIELDS:
        raise ValueError("Unexpected qualityLabels.csv schema")
    rows = base.merge(quality, on=["image", "level"], sort=False, validate="one_to_one")
    if len(rows) != len(base) or len(rows) != len(quality):
        raise ValueError("Quality labels must cover the exact original roster and DR grades")
    manual = load_annotations().reindex(rows["image"]).reset_index()
    has_eyeq = manual["quality"].notna()
    if not (rows.loc[has_eyeq, "quality"].eq(manual.loc[has_eyeq, "quality"]).all()
            and rows.loc[has_eyeq, "level"].eq(manual.loc[has_eyeq, "DR_grade"]).all()
            and rows.loc[has_eyeq, "source"].eq("EyeQ").all()
            and rows.loc[has_eyeq, [*PROBS, "quality_preprocessing"]].eq("").all().all()):
        raise ValueError("EyeQ label, grade or provenance differs from the source")
    if not all(valid_prediction(row) for row in rows.loc[~has_eyeq].to_dict("records")):
        raise ValueError("Incomplete or inconsistent AutoMorph probabilities")
    if not rows.loc[~has_eyeq, "quality_preprocessing"].isin([M0_M1, WRAPPER]).all():
        raise ValueError("Unknown AutoMorph preprocessing")
    if not rows["split"].isin(["train", "val", "test"]).all() or not rows.groupby("patient_id")["split"].nunique().eq(1).all():
        raise ValueError("Invalid baseline patient split")

    kept = rows.loc[rows.quality.isin(["Good", "Usable"]), base.columns]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=OUTPUT, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        kept.to_csv(temporary, index=False, lineterminator="\r\n")
        temporary.replace(AUTOMORPH_SPLIT)
    finally:
        temporary.unlink(missing_ok=True)
