"""Build and audit the EyeQ-filtered split from the saved no-CLAHE baseline."""
from hashlib import sha256
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
BASE = "convnext_tiny_5class_no_clahe"
BASE_RUN = ROOT / "results" / "transfer_learning" / BASE / "20261124T162617Z-fa10ae41"
OUTPUT = ROOT / "manifests" / f"{BASE}_cleaned"
EYEQ_COMMIT = "1dcfabb08cd31045de1a4a3ee82e48f6833697aa"
EYEQ_SHA256 = {
    "Label_EyeQ_train.csv": "34f39f8923f62a13fcaeccef7e5da7ec607b45805e7736042fa274b2731b9480",
    "Label_EyeQ_test.csv": "209135bb0dff2d6203c445ee010cbdcb925edb5338a040dc6ae62c06649047b3",
}
QUALITY = {"0": "Good", "1": "Usable", "2": "Reject"}
SPLITS = ("train", "val", "test")
GRADES = ("0", "1", "2", "3", "4")


def read_rows(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_annotations(directory=ROOT / "manifests" / "eyeq"):
    tables = []
    for filename, expected_hash in EYEQ_SHA256.items():
        path = directory / filename
        if digest(path) != expected_hash:
            raise ValueError(f"EyeQ checksum mismatch: {filename}")
        table = read_rows(path)[["image", "DR_grade", "quality"]].copy()
        if not table["image"].str.fullmatch(r"[0-9]+_(?:left|right)\.jpeg").all():
            raise ValueError(f"Unexpected EyeQ filename in {filename}")
        if not table["quality"].isin(QUALITY).all() or not table["DR_grade"].isin(GRADES).all():
            raise ValueError(f"Invalid EyeQ label in {filename}")
        table["image"] = table["image"].str.removesuffix(".jpeg")
        table["quality"] = table["quality"].map(QUALITY)
        table["source"] = filename
        tables.append(table)
    return pd.concat(tables).set_index("image")


def summarize(rows):
    records = []
    for split in SPLITS:
        subset = rows.loc[rows["split"] == split]
        for grade in (*GRADES, "all"):
            group = subset if grade == "all" else subset.loc[subset["level"] == grade]
            counts = group["quality"].value_counts()
            before = len(group)
            missing = int(counts.get("Missing", 0))
            removed = int(group["remove"].sum())
            records.append({
                "split": split, "DR_grade": grade, "before": before,
                **{name: int(counts.get(name, 0)) for name in QUALITY.values()},
                "Missing": missing, "matched": before - missing,
                "coverage_pct": round(100 * (before - missing) / before, 2) if before else None,
                "removed": removed, "after": before - removed,
            })
    return pd.DataFrame(records)


def main():
    metadata = json.loads((BASE_RUN / "config.json").read_text(encoding="utf-8"))
    baseline_path = BASE_RUN / metadata["data"]["split_manifest"]
    baseline_hash = digest(baseline_path)
    if baseline_hash != metadata["data"]["split_sha256"]:
        raise ValueError("The baseline manifest differs from the recorded run.")
    baseline = read_rows(baseline_path)
    if not baseline["split"].isin(SPLITS).all() or not baseline["level"].isin(GRADES).all():
        raise ValueError("Invalid baseline split or DR grade.")
    if (baseline.groupby("patient_id")["split"].nunique() != 1).any():
        raise ValueError("A baseline patient belongs to multiple splits.")

    images_dir = Path(metadata["data"]["images_dir"])
    disk_names = {p.name for p in images_dir.glob("*.jpeg") if p.is_file()}
    missing_files = {f"{image}.jpeg" for image in baseline["image"]} - disk_names
    if missing_files:
        raise ValueError(f"Missing EyePACS image files: {sorted(missing_files)[:5]}")

    annotations = load_annotations()
    rows = baseline.join(annotations, on="image", validate="one_to_one")
    matched = rows["source"].notna()
    if (rows.loc[matched, "level"] != rows.loc[matched, "DR_grade"]).any():
        raise ValueError("An EyeQ DR grade differs from its matched EyePACS grade.")
    rows["quality"] = rows["quality"].fillna("Missing")
    rows["remove"] = rows["split"].eq("train") & rows["quality"].eq("Reject")
    kept = rows.loc[~rows["remove"], baseline.columns]

    OUTPUT.mkdir(parents=True, exist_ok=True)
    manifest = OUTPUT / "split.csv"
    kept.to_csv(manifest, index=False, lineterminator="\r\n")
    saved = read_rows(manifest)
    pd.testing.assert_frame_equal(saved, kept.reset_index(drop=True))
    for split in ("val", "test"):
        pd.testing.assert_frame_equal(
            saved.loc[saved["split"] == split].reset_index(drop=True),
            baseline.loc[baseline["split"] == split].reset_index(drop=True),
        )
    summary = summarize(rows)
    summary.to_csv(OUTPUT / "filtering_summary.csv", index=False)
    audit = {
        "baseline_manifest": baseline_path.relative_to(ROOT).as_posix(),
        "baseline_sha256": baseline_hash,
        "cleaned_sha256": digest(manifest),
        "join_key": "Exact EyePACS image name including eye side, after removing EyeQ .jpeg suffix",
        "quality_codes": QUALITY,
        "sources": {
            name: {
                "url": f"https://raw.githubusercontent.com/HzFu/EyeQ/{EYEQ_COMMIT}/data/{name}",
                "sha256": checksum,
                "annotations": int(annotations["source"].eq(name).sum()),
                "matched": int(rows["source"].eq(name).sum()),
            }
            for name, checksum in EYEQ_SHA256.items()
        },
        "baseline_images_verified_on_disk": len(baseline),
        "matched_dr_grades_verified": int(matched.sum()),
        "val_and_test_rows_and_order_verified": True,
    }
    (OUTPUT / "verification.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
