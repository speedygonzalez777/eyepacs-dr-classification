"""Threshold metrics over a complete cohort of binary DR probabilities."""
import math

import numpy as np


MAX_BINARY_THRESHOLD = float(np.nextafter(1.0, np.inf))


def _ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.zeros_like(numerator, dtype=float), where=denominator != 0)


def f2_from_counts(tp, fp, fn):
    return _ratio(5 * tp, 5 * tp + 4 * fn + fp)


def _inputs(labels, probabilities):
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if labels.ndim != 1 or labels.shape != probabilities.shape or not labels.size:
        raise ValueError("Binary labels and probabilities must be nonempty vectors of equal shape.")
    if not np.isin(labels, (0, 1)).all() or not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Expected binary labels and finite probabilities in [0, 1].")
    return labels.astype(bool), probabilities


def _metrics(threshold: float, tn: int, fp: int, fn: int, tp: int) -> dict[str, int | float]:
    recall = float(_ratio(tp, tp + fn))
    specificity = float(_ratio(tn, tn + fp))
    return {
        "threshold": threshold, "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "precision": float(_ratio(tp, tp + fp)), "recall": recall, "specificity": specificity,
        "f1": float(_ratio(2 * tp, 2 * tp + fp + fn)), "f2": float(f2_from_counts(tp, fp, fn)),
        "balanced_accuracy": (recall + specificity) / 2,
    }


def binary_operating_metrics(labels, probabilities, threshold: float) -> dict[str, int | float]:
    labels, probabilities = _inputs(labels, probabilities)
    if not math.isfinite(threshold) or not 0 <= threshold <= MAX_BINARY_THRESHOLD:
        raise ValueError("Invalid binary decision threshold.")
    positive = probabilities >= threshold
    tp, fp = int(np.count_nonzero(labels & positive)), int(np.count_nonzero(~labels & positive))
    positives = int(labels.sum())
    return _metrics(threshold, labels.size - positives - fp, fp, positives - tp, tp)


def optimize_binary_threshold(labels, probabilities, *, objective: str = "f2",
                              min_specificity: float = 0.0) -> dict[str, int | float]:
    labels, probabilities = _inputs(labels, probabilities)
    positives = int(labels.sum())
    negatives = labels.size - positives
    if not positives or not negatives:
        raise ValueError("Threshold optimization requires both DR-negative and DR-positive validation cases.")
    if not 0 <= min_specificity <= 1:
        raise ValueError("Minimum specificity must be in [0, 1].")

    order = np.argsort(probabilities)[::-1]
    ordered = probabilities[order]
    # Evaluate each distinct score after including its entire tie group.
    ends = np.flatnonzero(np.r_[ordered[1:] != ordered[:-1], True])
    thresholds = np.r_[np.nextafter(ordered[0], np.inf), ordered[ends]]
    tp = np.r_[0, np.cumsum(labels[order])[ends]]
    fp = np.r_[0, ends + 1 - tp[1:]]
    fn, tn = positives - tp, negatives - fp
    if objective == "f2":
        value = f2_from_counts(tp, fp, fn)
    elif objective == "f1":
        value = _ratio(2 * tp, 2 * tp + fp + fn)
    elif objective == "recall":
        value = tp
    else:
        raise ValueError(f"Unknown threshold objective: {objective}")

    eligible = np.flatnonzero(tn / negatives >= min_specificity)
    # Break objective ties by higher specificity, then recall, then threshold.
    rank = np.lexsort((thresholds[eligible], tp[eligible], tn[eligible], value[eligible]))
    best = eligible[rank[-1]]
    return _metrics(float(thresholds[best]), int(tn[best]), int(fp[best]), int(fn[best]), int(tp[best]))
