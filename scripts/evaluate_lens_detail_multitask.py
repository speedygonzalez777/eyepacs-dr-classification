"""Re-evaluate a saved multitask run on its verified validation cohort."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.special import log_softmax, logit
import torch

from scripts.compare_lens_dr01_hierarchy import confusion
from scripts.compare_lens_hierarchy_1024 import paired_intervals
from scripts.replay_lens_detail_multitask import FOCUS, load_run
from src.classification.binary_operating_points import MAX_BINARY_THRESHOLD
from src.classification.detail_multitask_data import ARCHIVE, cohorts, validation_archive
from src.classification.detail_multitask_eval import (
    decisions, hierarchy_log_probabilities, hierarchy_metrics, nested_selection, score_outcome,
)
from src.classification.probe_detail_severity import severity_metrics
from src.classification.train_detail_dr01 import detail_metrics


def previous_candidates(archive):
    stored = pd.read_csv(ARCHIVE / "val_detail.csv.gz", dtype={"image": str}, float_precision="round_trip")
    stored = stored.set_index("image").reindex(archive.index)
    needed = archive.grade.lt(2) | archive.global_label.lt(2)
    if not np.isfinite(stored.loc[needed].to_numpy()).all():
        raise ValueError("Previous Detail checkpoint scores are missing.")
    scores = {key.removesuffix("_probability"): value.fillna(.5).to_numpy() for key, value in stored.items()}
    return ({k: (q, np.zeros_like(q)) for k, q in scores.items()},
            {k: (logit(q), None) for k, q in scores.items()})


def legacy_nll_failure(y, logits, pair, severity, thresholds):
    labels, promoted = decisions(logits, pair, severity, thresholds)
    routed = logits.argmax(axis=1) < 2
    valid_group = ((y >= 2) == promoted) | ~routed
    global_lp = log_softmax(logits, axis=1)
    log_true = global_lp[np.arange(len(y)), y].copy()
    early = routed & ~promoted & (y < 2)
    log_true[early] = np.log(np.where(y[early] == 1, pair[early], 1 - pair[early]))
    advanced = promoted & (y >= 2)
    log_true[advanced] = log_softmax(logits[advanced, 2:], axis=1)[np.arange(advanced.sum()), y[advanced] - 2]
    log_true[~valid_group] = np.log(np.finfo(float).tiny)
    return {
        "routed_advanced_zeroed": int((routed & (y >= 2) & ~promoted).sum()),
        "routed_early_zeroed": int((promoted & (y < 2)).sum()),
        "true_class_zeros": int((~valid_group).sum()),
        "zero_clip_contribution_to_nll": float(-log_true[~valid_group].sum() / len(y)),
        "reproduced_legacy_nll": float(-log_true.mean()),
    }


def error_balance(y, before, after):
    rows = []
    for grade in range(5):
        used = y == grade
        old, new = before[used], after[used]
        rows.append({
            "grade": grade, "support": len(old), "both_correct": int(((old == grade) & (new == grade)).sum()),
            "corrected": int(((old != grade) & (new == grade)).sum()),
            "new_errors": int(((old == grade) & (new != grade)).sum()),
            "both_wrong": int(((old != grade) & (new != grade)).sum()),
        })
    return rows


def run_evaluation(run, output):
    torch.set_num_threads(2)
    rosters, digest = cohorts()
    archive = validation_archive(rosters["val"], digest)
    history, states, predictions, registry = load_run(run, archive, digest)
    settings = json.loads((run / "config.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    y = archive.grade.to_numpy()
    patients = archive.patient_id.to_numpy()
    logits = archive[[f"z{i}" for i in range(5)]].to_numpy()
    g = logits.argmax(axis=1)
    routed = g < 2
    baseline = archive.hierarchy_1024.to_numpy()
    scores = {f"ep{epoch:02d}": (p.p_dr1.to_numpy(), p.p_severity.to_numpy()) for epoch, p in predictions.items()}
    head_logits = {f"ep{epoch:02d}": (p.dr01_logit.to_numpy(), p.severity_logit.to_numpy())
                   for epoch, p in predictions.items()}
    multi, folds, oof = nested_selection(archive, scores, candidate_logits=head_logits, export_candidates=True)
    previous_scores, previous_logits = previous_candidates(archive)
    previous, previous_folds, previous_oof = nested_selection(
        archive, previous_scores, candidate_logits=previous_logits, export_candidates=True,
    )
    saved_oof = pd.read_csv(run / "validation_oof.csv.gz", dtype={"image": str}).set_index("image").reindex(archive.index)
    saved_selection = json.loads((run / "selection.json").read_text(encoding="utf-8"))
    if (not saved_oof.label.eq(oof.label).all() or not saved_oof.promoted.eq(oof.promoted).all()
            or saved_selection["deployment"]["checkpoint"].replace("epoch_", "ep") != multi["deployment"]["checkpoint"]):
        raise ValueError("Hard routing changed relative to the archived patient-fold replay.")

    matrices, outcomes, rows = {}, {}, []
    false = np.zeros(len(y), dtype=bool)

    def save(name, labels, log_probs, promoted=false, early_correct=false, local_fraction=None):
        outcomes[name] = labels
        matrices[name] = confusion(y, labels).tolist()
        scores = score_outcome(y, labels, log_probs, promoted, routed, baseline, early_correct)
        if local_fraction is not None:
            scores["local_fraction"] = local_fraction
        rows.append({"variant": name, **scores})

    save("global_kd", g, log_softmax(logits, axis=1), local_fraction=0.)
    dual_p = archive[[f"dual_p{i}" for i in range(5)]].to_numpy()
    save("original_dual", dual_p.argmax(axis=1), np.log(dual_p), local_fraction=1.)
    save("old_ep15_fixed", baseline, hierarchy_log_probabilities(logits, *previous_logits["ep15"]))
    save("old_ep15_oof", previous_oof.ep15_label.to_numpy(), hierarchy_log_probabilities(logits, *previous_logits["ep15"]))
    old_probs = previous_oof[[f"p{i}" for i in range(5)]].to_numpy()
    save("old_nested_oof", previous_oof.label.to_numpy(), np.log(old_probs))
    policy = "multitask_nested_oof"
    summary = multi["nested_oof"]
    rows.append({"variant": policy, **{k: v for k, v in summary.items() if k != "confusion_matrix"}})
    matrices[policy] = summary["confusion_matrix"]
    outcomes[policy] = oof.label.to_numpy()

    heads, legacy = [], []
    no_gate_scores = {key: (pair, np.zeros_like(pair)) for key, (pair, _) in scores.items()}
    no_gate_logits = {key: (pair, None) for key, (pair, _) in head_logits.items()}
    no_gate, _, no_gate_oof = nested_selection(archive, no_gate_scores, candidate_logits=no_gate_logits,
                                               export_candidates=True)
    for epoch, p in predictions.items():
        key = f"ep{epoch:02d}"
        pair, severity = scores[key]
        full = multi["fixed_candidate_oof"][key]
        rows.append({"variant": f"{key}_oof", **{k: v for k, v in full.items() if k != "confusion_matrix"}})
        matrices[f"{key}_oof"] = full["confusion_matrix"]
        outcomes[f"{key}_oof"] = oof[f"{key}_label"].to_numpy()
        logp_early = hierarchy_log_probabilities(logits, *no_gate_logits[key])
        save(f"{key}_no_gate_fixed", decisions(logits, pair, severity, (.5, MAX_BINARY_THRESHOLD))[0], logp_early)
        save(f"{key}_no_gate_oof", no_gate_oof[f"{key}_label"].to_numpy(), logp_early)

        # Isolate the gate with the exact same epoch and outer-fold pair threshold.
        fold_pair = oof.fold.map({item["fold"]: item["dr01_threshold"]
                                  for item in multi["candidate_thresholds"][key]}).to_numpy()
        pair_only = np.where(routed, pair >= fold_pair, g)
        save(f"{key}_same_thresholds_no_gate", pair_only, logp_early)
        logp = hierarchy_log_probabilities(logits, *head_logits[key])
        continuous = np.exp(logp)
        deweighted = hierarchy_log_probabilities(
            logits, head_logits[key][0] - np.log(settings["dr01_pos_weight"]),
            head_logits[key][1] - np.log(settings["severity_pos_weight"]),
        )
        thresholds = states[epoch]["exploratory_full_validation_thresholds"]["macro_f1"]
        old_stats = legacy_nll_failure(y, logits, pair, severity,
                                       (thresholds["dr01_threshold"], thresholds["severity_threshold"]))
        old_nll = history.at[epoch, "hierarchy_macro_f1_fit_val_nll"]
        np.testing.assert_allclose(old_stats["reproduced_legacy_nll"], old_nll, rtol=0, atol=1e-12)
        legacy.append({
            "epoch": epoch, **old_stats, "old_csv_nll": float(old_nll), "corrected_nll": full["val_nll"],
            "deweighted_sensitivity_nll": float(-deweighted[np.arange(len(y)), y].mean()),
            "old_csv_roc_auc": history.at[epoch, "hierarchy_macro_f1_fit_roc_auc"],
            "old_csv_pr_auc": history.at[epoch, "hierarchy_macro_f1_fit_pr_auc"],
            "corrected_roc_auc": full["roc_auc"], "corrected_pr_auc": full["pr_auc"],
            "max_probability_sum_delta": float(np.max(np.abs(continuous.sum(axis=1) - 1))),
            "min_probability": float(continuous.min()),
        })
        dr01 = detail_metrics(p.loc[p.grade.lt(2)], settings["dr01_pos_weight"])
        severity_detail = severity_metrics(y, severity, routed)
        heads.append({
            "variant": key, **dr01,
            **{field: history.at[epoch, field] for field in ("train_dr01_bce", "train_severity_bce",
                                                           "val_severity_unweighted_bce", "train_holdout_dr01_roc_auc")},
            **{f"severity_{cohort}_{metric}": values[metric] for cohort, values in severity_detail.items()
               for metric in ("roc_auc", "pr_auc")},
            **{f"severity_{cohort}_{point}_{metric}": values[point][metric] for cohort, values in severity_detail.items()
               for point in ("spec90", "spec95") for metric in ("recall", "specificity", "threshold", "fn", "fp")},
        })

    comparisons = [
        ("old_ep15_fixed", "multitask_nested_oof"), ("old_ep15_oof", "multitask_nested_oof"),
        ("old_nested_oof", "multitask_nested_oof"), ("original_dual", "multitask_nested_oof"),
    ]
    for epoch in FOCUS:
        key = f"ep{epoch:02d}"
        comparisons.extend((reference, f"{key}_oof") for reference in (
            "old_ep15_oof", "original_dual", f"{key}_same_thresholds_no_gate",
        ))
    balance, intervals = [], {}
    for before, after in comparisons:
        balance.extend({"before": before, "after": after, **row}
                       for row in error_balance(y, outcomes[before], outcomes[after]))
        intervals[f"{before} → {after}"] = paired_intervals(y, patients, outcomes[before], outcomes[after])

    metrics_frame = pd.DataFrame(rows)
    metrics_frame.to_csv(output / "hierarchy_metrics.csv", index=False)
    pd.DataFrame(heads).to_csv(output / "head_metrics.csv", index=False)
    pd.DataFrame(legacy).to_csv(output / "nll_audit.csv", index=False)
    pd.DataFrame(balance).to_csv(output / "error_balance.csv", index=False)
    folds.to_csv(output / "multitask_fold_thresholds.csv", index=False)
    previous_folds.to_csv(output / "previous_fold_thresholds.csv", index=False)
    oof.assign(**{k: v for k, v in outcomes.items()}).to_csv(output / "case_predictions.csv.gz")
    epoch = int(multi["deployment"]["checkpoint"][2:])
    summary = {"checkpoint_registry": registry, "selected_checkpoint": registry["epochs"][str(epoch)],
               "multitask": multi, "previous_1024": previous,
               "no_gate": no_gate, "hard_replay_matches_archive": True, "paired_patient_bootstrap_95ci": intervals}
    for name, value in (("evaluation.json", summary), ("confusion_matrices.json", matrices)):
        (output / name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    print(metrics_frame.loc[metrics_frame.variant.isin([
        "global_kd", "original_dual", "old_ep15_fixed", "old_ep15_oof", "old_nested_oof",
        "multitask_nested_oof", "ep02_oof", "ep03_oof", "ep10_oof",
    ]), ["variant", "macro_f1", "qwk", "val_nll", "roc_auc", "pr_auc", "dr1_f1", "dr2_f1", "dr2_corrected_by_gate"]]
          .to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run_evaluation(args.run, args.output)
