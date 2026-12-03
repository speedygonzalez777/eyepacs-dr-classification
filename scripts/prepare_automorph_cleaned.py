"""Verify the common quality table, summarize it, and publish the full-cleaning experiment."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.grade_automorph import (
    CLASSES, DATA, FIELDS, M0_M1, PROBS, QUALITY_CSV, SPEC_PATH, WRAPPER,
    valid_prediction, verify_quality_cache,
)
from scripts.prepare_eyeq_cleaned import BASE, digest, load_annotations, read_rows
from src.eyepacs_paths import REFERENCE_SPLIT, REFERENCE_SPLIT_SHA256


OUTPUT = ROOT / "manifests" / f"{BASE}_cleaned_full"


def main():
    baseline_path = REFERENCE_SPLIT
    if digest(baseline_path) != REFERENCE_SPLIT_SHA256:
        raise ValueError("Baseline manifest checksum mismatch")
    base = read_rows(baseline_path)
    verify_quality_cache()
    quality = read_rows(QUALITY_CSV)
    labels_path = DATA / "trainLabels.csv"
    labels = read_rows(labels_path)
    if list(quality.columns) != FIELDS or len(labels) != 35126:
        raise ValueError("Unexpected schema or EyePACS population")
    for table in (base, quality):
        pd.testing.assert_frame_equal(
            labels.sort_values("image").reset_index(drop=True),
            table[labels.columns].sort_values("image").reset_index(drop=True),
        )
    rows = base.merge(quality, on=["image", "level"], sort=False, validate="one_to_one")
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

    removed = rows["split"].eq("train") & rows["quality"].eq("Reject")
    kept = rows.loc[~removed, base.columns].reset_index(drop=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT / "split.csv.tmp"
    kept.to_csv(tmp, index=False, lineterminator="\r\n")
    saved = read_rows(tmp)
    pd.testing.assert_frame_equal(saved, kept)
    lines = baseline_path.read_bytes().splitlines(keepends=True)
    if tmp.read_bytes() != lines[0] + b"".join(line for line, drop in zip(lines[1:], removed, strict=True) if not drop):
        raise ValueError("A retained record differs from its original bytes or order")
    holdouts = {}
    for split in ("val", "test"):
        ref = base.loc[base.split == split].reset_index(drop=True)
        actual = saved.loc[saved.split == split].reset_index(drop=True)
        pd.testing.assert_frame_equal(ref, actual)
        holdouts[split] = {"rows": len(ref), "identical_in_order": True,
                           "sha256_with_header": sha256(actual.to_csv(index=False, lineterminator="\r\n").encode()).hexdigest()}
    counts = pd.crosstab([rows.source, rows.level], rows.quality).reindex(columns=CLASSES, fill_value=0)
    counts.to_csv(OUTPUT / "quality_by_source_and_grade.csv")
    train = rows.loc[rows.split == "train"]
    filtering = pd.DataFrame({
        "before": train.groupby("level").size(),
        "removed_EyeQ": train.loc[train.quality.eq("Reject") & train.source.eq("EyeQ")].groupby("level").size(),
        "removed_AutoMorph": train.loc[train.quality.eq("Reject") & train.source.eq("AutoMorph")].groupby("level").size(),
        "after": kept.loc[kept.split == "train"].groupby("level").size(),
    }).fillna(0).astype(int)
    filtering["removed"] = filtering["before"] - filtering["after"]
    filtering["removed_pct"] = (100 * filtering["removed"] / filtering["before"]).round(2)
    filtering.to_csv(OUTPUT / "train_filtering.csv")
    audit = {
        "baseline_manifest": baseline_path.relative_to(ROOT).as_posix(), "baseline_sha256": digest(baseline_path),
        "quality_labels": QUALITY_CSV.name, "quality_labels_sha256": digest(QUALITY_CSV),
        "train_labels_sha256": digest(labels_path), "cleaned_sha256": digest(tmp),
        "quality_model": "configs/automorph_quality.json", "quality_model_sha256": digest(SPEC_PATH),
        "fully_verified_images": len(rows),
        "counts_by_source": counts.groupby(level="source").sum().to_dict("index"),
        "automorph_preprocessing_counts": rows.loc[~has_eyeq, "quality_preprocessing"].value_counts().to_dict(),
        "m0_empty_boundary_images": rows.loc[rows["quality_preprocessing"] == WRAPPER, "image"].tolist(),
        "train_before": len(train), "train_removed": int(removed.sum()), "train_after": int((kept.split == "train").sum()),
        "train_removed_pct": round(100 * removed.sum() / len(train), 4), "holdouts": holdouts,
    }
    (OUTPUT / "verification.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    tmp.replace(OUTPUT / "split.csv")
    print(counts, filtering, json.dumps(audit, indent=2), sep="\n")


if __name__ == "__main__":
    main()
