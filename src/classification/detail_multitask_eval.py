"""Fit and evaluate hard severity routing on patient-disjoint validation folds."""
import numpy as np
import pandas as pd
from scipy.special import log_softmax, logit, logsumexp
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.compare_lens_dr01_hierarchy import confusion, metrics, split, summarize
from src.classification.binary_operating_points import (
    MAX_BINARY_THRESHOLD, binary_operating_metrics, optimize_binary_threshold,
)


def decisions(global_logits, dr01, severity, thresholds):
    pair_cut, severity_cut = thresholds
    predicted = global_logits.argmax(axis=1)
    promoted = (predicted < 2) & (severity >= severity_cut)
    local = np.where(promoted, global_logits[:, 2:].argmax(axis=1) + 2, dr01 >= pair_cut)
    return np.where(predicted < 2, local, predicted), promoted


def threshold_counts(y, scores, destinations, start, base):
    order = np.argsort(-scores, kind="stable")
    scores = scores[order]
    endpoints = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True]) if len(scores) else np.array([], dtype=int)
    changes = np.zeros((len(order), 5, 5), dtype=np.int16)
    changes[np.arange(len(order)), y[order], start[order]] -= 1
    changes[np.arange(len(order)), y[order], destinations[order]] += 1
    matrices = np.concatenate((base[None], base + changes.cumsum(axis=0)[endpoints]))
    return np.r_[MAX_BINARY_THRESHOLD, scores[endpoints]], matrices, order, endpoints


def fit_thresholds(y, logits, pair, severity, *, objective="macro_f1", min_routed_specificity=.95, fixed_pair=None):
    """Coordinate search over observed scores, with a cap on early-grade promotions."""
    g = logits.argmax(axis=1)
    routed = g < 2
    upper = logits[:, 2:].argmax(axis=1) + 2
    early_routed = (y < 2) & routed
    max_promotions = int(np.floor((1 - min_routed_specificity) * early_routed.sum() + 1e-9))
    pair_threshold, severity_threshold = .5, MAX_BINARY_THRESHOLD

    def choose(thresholds, matrices, allowed):
        scores = metrics(matrices)
        quality = scores["macro_f1"] if objective == "macro_f1" else scores["f1"][:, 1]
        feasible = np.flatnonzero(allowed & (scores["specificity"] >= .90))
        order = np.lexsort((thresholds[feasible], scores["specificity"][feasible], quality[feasible]))
        return float(thresholds[feasible[order[-1]]])

    for _ in range(2 if fixed_pair is None else 1):
        promoted = routed & (severity >= severity_threshold)
        active = routed & ~promoted
        if fixed_pair is None:
            base = np.where(active, 0, np.where(promoted, upper, g))
            z = np.zeros(active.sum(), dtype=int)
            cuts, matrices, _, _ = threshold_counts(y[active], pair[active], z + 1, z, confusion(y, base))
            pair_threshold = choose(cuts, matrices, np.ones(len(cuts), dtype=bool))
        else:
            pair_threshold = fixed_pair
        base = np.where(routed, pair >= pair_threshold, g)
        cuts, matrices, order, ends = threshold_counts(y[routed], severity[routed], upper[routed],
                                                      base[routed], confusion(y, base))
        false_promotions = np.r_[0, (y[routed][order] < 2).cumsum()[ends]]
        severity_threshold = choose(cuts, matrices, false_promotions <= max_promotions)
    return pair_threshold, severity_threshold


def hierarchy_log_probabilities(logits, dr01_logits, severity_logits=None):
    """Continuous conditional probabilities for evaluation, independent of decision thresholds."""
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2 or logits.shape[1] != 5 or not np.isfinite(logits).all():
        raise ValueError("Expected finite logits for five global grades.")
    routed = logits.argmax(axis=1) < 2
    log_probs = log_softmax(logits, axis=1)
    early = np.asarray(dr01_logits, dtype=np.float64)[routed]
    if not np.isfinite(early).all():
        raise ValueError("Expected finite DR01 logits for routed cases.")
    if severity_logits is None:
        # A specialist with only the DR01 head preserves both global group masses.
        early_mass = logsumexp(log_probs[routed, :2], axis=1)
    else:
        severity = np.asarray(severity_logits, dtype=np.float64)[routed]
        if not np.isfinite(severity).all():
            raise ValueError("Expected finite severity logits for routed cases.")
        early_mass = -np.logaddexp(0., severity)
        advanced_mass = -np.logaddexp(0., -severity)
        log_probs[routed, 2:] = advanced_mass[:, None] + log_softmax(logits[routed, 2:], axis=1)
    log_probs[routed, 0] = early_mass - np.logaddexp(0., early)
    log_probs[routed, 1] = early_mass - np.logaddexp(0., -early)
    return log_probs


def continuous_metrics(y, log_probs):
    if not np.isfinite(log_probs).all() or not np.allclose(logsumexp(log_probs, axis=1), 0., rtol=0, atol=1e-10):
        raise ValueError("Expected finite, normalized log probabilities.")
    early = y < 2
    # Odds preserve the probability ranking even when converting to float probabilities would saturate.
    odds = logsumexp(log_probs[:, 1:], axis=1) - log_probs[:, 0]
    dr01_odds = log_probs[early, 1] - log_probs[early, 0]
    return {
        "val_nll": float(-log_probs[np.arange(len(y)), y].mean()),
        "roc_auc": float(roc_auc_score(y > 0, odds)),
        "pr_auc": float(average_precision_score(y > 0, odds)),
        "dr01_pair_roc_auc": float(roc_auc_score(y[early], dr01_odds)),
        "dr01_pair_pr_auc": float(average_precision_score(y[early], dr01_odds)),
        "dr01_dr_roc_auc": float(roc_auc_score(y[early], odds[early])),
        "dr01_dr_pr_auc": float(average_precision_score(y[early], odds[early])),
    }


def hierarchy_metrics(y, logits, pair, severity, thresholds, baseline, *, head_logits=None):
    outcome, promoted = decisions(logits, pair, severity, thresholds)
    routed = logits.argmax(1) < 2
    if head_logits is None:
        head_logits = (logit(pair), logit(severity))
    log_probs = hierarchy_log_probabilities(logits, *head_logits)
    early_correct = routed & (y < 2) & ((pair >= thresholds[0]) == y)
    return outcome, promoted, log_probs, early_correct, score_outcome(
        y, outcome, log_probs, promoted, routed, baseline, early_correct,
    )


def score_outcome(y, outcome, log_probs, promoted, routed, baseline, early_correct):
    scores = summarize(y, outcome, baseline)
    matrix = confusion(y, outcome)
    for i, (actual, predicted, tp) in enumerate(zip(matrix.sum(1), matrix.sum(0), matrix.diagonal(), strict=True)):
        scores[f"dr{i}_fn"] = int(actual - tp)
        scores[f"dr{i}_fp"] = int(predicted - tp)
        scores[f"dr{i}_promoted"] = int((promoted & (y == i)).sum())
        if i >= 2:
            scores[f"dr{i}_corrected_by_gate"] = int((promoted & (y == i) & (outcome == i)).sum())
    binary = binary_operating_metrics(y > 0, (outcome > 0).astype(float), .5)
    return {
        **scores, **continuous_metrics(y, log_probs),
        **{f"binary_{k}": value for k, value in binary.items() if k != "threshold"},
        "advanced_corrected": int((promoted & (y >= 2) & (outcome == y)).sum()),
        "advanced_detected": int((promoted & (y >= 2)).sum()),
        "false_promotions": int((promoted & (y < 2)).sum()),
        "new_errors_from_promotion": int((promoted & early_correct).sum()),
        "routed_early_specificity": float((~promoted)[routed & (y < 2)].mean()),
        "routed_advanced_recall": float(promoted[routed & (y >= 2)].mean()),
    }


DR01_OPERATING_POINTS = {"f1": ("f1", 0), "f2_at_90": ("f2", .90),
                         "spec90": ("recall", .90), "spec95": ("recall", .95)}


def pooled_binary(labels, predictions):
    return {key: value for key, value in binary_operating_metrics(labels, predictions, .5).items()
            if key != "threshold"}


def nested_selection(archive, candidates, *, fixed_pair=None, candidate_logits=None, export_candidates=False):
    """Candidates are fixed arrays of (DR1, severity) probabilities in archive image order."""
    y = archive.grade.to_numpy()
    logits = archive[[f"z{i}" for i in range(5)]].to_numpy()
    g = logits.argmax(1)
    baseline = archive.hierarchy_1024.to_numpy()
    groups = archive.patient_id.to_numpy()
    indices = np.arange(len(y))
    labels = np.empty_like(y)
    promoted = np.zeros(len(y), dtype=bool)
    log_probs = np.empty_like(logits)
    early_correct = np.zeros_like(promoted)
    pair_oof, severity_oof = np.empty(len(y)), np.empty(len(y))
    pair_decisions = {key: np.zeros(len(y), dtype=bool) for key in DR01_OPERATING_POINTS}
    severity_decisions = np.zeros(len(y), dtype=bool)
    fold_rows, candidate_oof = [], {}
    candidate_thresholds = {name: [] for name in candidates}

    def fit(key, selection):
        pair, severity = candidates[key]
        return fit_thresholds(y[selection], logits[selection], pair[selection], severity[selection], fixed_pair=fixed_pair)

    for fold, (outer_fit, outer_eval) in enumerate(split(y, groups, indices, 5, 42), 1):
        if not archive.fold.iloc[outer_eval].eq(fold).all():
            raise ValueError("Validation fold assignments differ from the 1024 archive.")
        inner_results = {key: [] for key in candidates}
        for inner_fit, inner_eval in split(y, groups, outer_fit, 3, 42 + fold):
            for key, (pair, severity) in candidates.items():
                outcome, escalated = decisions(logits[inner_eval], pair[inner_eval], severity[inner_eval], fit(key, inner_fit))
                early = (g[inner_eval] < 2) & (y[inner_eval] < 2)
                inner_results[key].append((metrics(confusion(y[inner_eval], outcome))["macro_f1"], (~escalated)[early].mean()))
        averages = {key: np.mean(scores, axis=0) for key, scores in inner_results.items()}
        key = max(candidates, key=lambda k: (averages[k][1] >= .95, averages[k][0], averages[k][1]))
        for name, (pair, severity) in candidates.items():
            thresholds = fit(name, outer_fit)
            candidate_thresholds[name].append({"fold": fold, "dr01_threshold": thresholds[0],
                                               "severity_threshold": thresholds[1]})
            readouts = None if candidate_logits is None else tuple(
                values[outer_eval] if values is not None else None for values in candidate_logits[name]
            )
            result = hierarchy_metrics(y[outer_eval], logits[outer_eval], pair[outer_eval], severity[outer_eval],
                                       thresholds, baseline[outer_eval], head_logits=readouts)
            if name not in candidate_oof:
                candidate_oof[name] = (np.empty_like(y), np.zeros_like(promoted), np.empty_like(logits), np.zeros_like(promoted))
            for target, values in zip(candidate_oof[name], result[:4], strict=True):
                target[outer_eval] = values
            if name == key:
                labels[outer_eval], promoted[outer_eval], log_probs[outer_eval], early_correct[outer_eval] = result[:4]
                pair_oof[outer_eval], severity_oof[outer_eval] = pair[outer_eval], severity[outer_eval]
                severity_decisions[outer_eval] = severity[outer_eval] >= thresholds[1]
                fit_early = outer_fit[y[outer_fit] < 2]
                head_thresholds = {}
                for operating_point, (objective, min_specificity) in DR01_OPERATING_POINTS.items():
                    threshold = optimize_binary_threshold(
                        y[fit_early], pair[fit_early], objective=objective, min_specificity=min_specificity,
                    )["threshold"]
                    pair_decisions[operating_point][outer_eval] = pair[outer_eval] >= threshold
                    head_thresholds[f"dr01_{operating_point}_threshold"] = threshold
                fold_rows.append({"fold": fold, "checkpoint": key, "dr01_threshold": thresholds[0],
                                  "severity_threshold": thresholds[1], **head_thresholds, **result[4]})

    def pooled(outcome, escalated, p, correct):
        return {**score_outcome(y, outcome, p, escalated, g < 2, baseline, correct),
                "confusion_matrix": confusion(y, outcome).tolist()}

    # Deployment fit mirrors the preceding hierarchy protocol, with separate pooled outer-fold estimates.
    full_scores = {key: [] for key in candidates}
    for fit_ids, eval_ids in split(y, groups, indices, 5, 42):
        for key, (pair, severity) in candidates.items():
            outcome, escalated = decisions(logits[eval_ids], pair[eval_ids], severity[eval_ids], fit(key, fit_ids))
            early = (g[eval_ids] < 2) & (y[eval_ids] < 2)
            full_scores[key].append((metrics(confusion(y[eval_ids], outcome))["macro_f1"], (~escalated)[early].mean()))
    averages = {key: np.mean(values, axis=0) for key, values in full_scores.items()}
    key = max(candidates, key=lambda k: (averages[k][1] >= .95, averages[k][0], averages[k][1]))
    deploy_thresholds = fit(key, indices)
    early = y < 2
    routed = g < 2
    head_scores = {
        "dr01": {
            "roc_auc": float(roc_auc_score(y[early], pair_oof[early])),
            "pr_auc": float(average_precision_score(y[early], pair_oof[early])),
            **{name: pooled_binary(y[early], values[early])
               for name, values in {"fixed_05": pair_oof >= .5, **pair_decisions}.items()},
        },
        "severity": {
            name: {"roc_auc": float(roc_auc_score(y[mask] >= 2, severity_oof[mask])),
                   "pr_auc": float(average_precision_score(y[mask] >= 2, severity_oof[mask])),
                   **pooled_binary(y[mask] >= 2, severity_decisions[mask])}
            for name, mask in (("all", np.ones_like(routed)), ("routed", routed))
        },
    }
    cases = archive[["patient_id", "grade", "fold", "global_label"]].assign(
        checkpoint=archive.fold.map({row["fold"]: row["checkpoint"] for row in fold_rows}),
        label=labels, promoted=promoted, p_dr1=pair_oof, p_severity=severity_oof,
        **{f"p{i}": np.exp(log_probs[:, i]) for i in range(5)},
    )
    if export_candidates:
        cases = cases.assign(**{f"{name}_{label}": values[index]
                                for name, values in candidate_oof.items()
                                for index, label in enumerate(("label", "promoted"))})
    return {
        "nested_oof": pooled(labels, promoted, log_probs, early_correct),
        "nested_heads_oof": head_scores,
        "fixed_candidate_oof": {k: pooled(*values) for k, values in candidate_oof.items()},
        "candidate_thresholds": candidate_thresholds,
        "deployment": {"checkpoint": key, "dr01_threshold": deploy_thresholds[0],
                       "severity_threshold": deploy_thresholds[1]},
    }, pd.DataFrame(fold_rows), cases
