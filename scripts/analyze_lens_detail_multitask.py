"""Analysis of the 1024 validation routing ceiling and shared DR01 errors."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.special import expit

from scripts.compare_lens_dr01_hierarchy import confusion, summarize
from src.classification.detail_multitask_data import ARCHIVE, PROBES, cohorts, validation_archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROBES)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    roster, digest = cohorts()
    val = validation_archive(roster["val"], digest)
    logits = val[[f"z{i}" for i in range(5)]].to_numpy()
    y = val.grade.to_numpy()
    g = logits.argmax(axis=1)
    pair = (val.ep15_probability.to_numpy() >= .5).astype(int)
    baseline = np.where(g < 2, pair, g)
    fallback = logits[:, 2:].argmax(axis=1) + 2
    missed = (y >= 2) & (g < 2)
    known = pd.read_csv(ARCHIVE / "routed_dr2_dr4.csv", dtype={"image": str})
    if missed.sum() != 223 or set(known.image) != set(val.index[missed]):
        raise ValueError("The archived misroutes disagree with the validation logits.")
    comparison = pd.read_csv(ARCHIVE / "comparison_metrics.csv")
    comparison = comparison.loc[comparison.protocol.eq("fixed_checkpoint_threshold")].set_index("variant")
    if not np.isclose(summarize(y, baseline, g)["macro_f1"], comparison.loc["ep15_fixed_05", "macro_f1"]):
        raise ValueError("The epoch 15 decision replay differs from the archived metrics.")
    oracle = np.where(missed, fallback, baseline)
    dual = val[[f"dual_p{i}" for i in range(5)]].to_numpy().argmax(axis=1)
    outcomes = {"global_kd_ep72": g, "original_dual": dual, "hierarchy_768": val.hierarchy_768.to_numpy(),
                "hierarchy_1024_ep15": baseline, "hierarchy_1024_nested": val.nested_1024.to_numpy(),
                "oracle_severity": oracle}
    centers = {name: {**summarize(y, values, g), "confusion_matrix": confusion(y, values).tolist()}
               for name, values in outcomes.items()}
    pair_global = (expit(logits[:, 1] - logits[:, 0]) >= .5).astype(int)
    overlap = {}
    for name, prediction, selected in (
        ("pair_decisions_all_early", pair_global, y < 2),
        ("actual_global_decisions_routed_early", g, (y < 2) & (g < 2)),
    ):
        for grade in (0, 1):
            use = selected & (y == grade)
            a, b = prediction[use] == grade, pair[use] == grade
            overlap[f"{name}_dr{grade}"] = {
                "both_correct": int((a & b).sum()), "global_only": int((a & ~b).sum()),
                "local_only": int((~a & b).sum()), "both_wrong": int((~a & ~b).sum()),
            }
    audit = {**centers, "routed_advanced": {
        "total": int(missed.sum()), "recoverable": int((missed & (fallback == y)).sum()),
        "misrouted_confusion_rows_2_to_4": confusion(y[missed], fallback[missed])[2:, 2:].tolist(),
    }, "early_branch_overlap": overlap}
    (args.output / "oracle.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    val[["patient_id", "grade", "fold", "global_label", "ep15_probability"]].assign(
        local_label=pair, fallback_grade=fallback, hierarchy_label=baseline, original_dual_label=dual,
        oracle_label=oracle, global_pair_label=pair_global, routed_advanced=missed,
    ).to_csv(args.output / "oracle_cases.csv.gz")
    print(json.dumps({"routed": audit["routed_advanced"], "overlap": overlap,
                      "macro_f1": {k: m["macro_f1"] for k, m in centers.items()}}, indent=2))


if __name__ == "__main__":
    main()
