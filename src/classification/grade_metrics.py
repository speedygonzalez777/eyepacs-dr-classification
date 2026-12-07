"""Five-grade endpoints and validation-calibrated DR0/DR1 operating points."""
import numpy as np
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score


SPECIFICITIES = (90, 95)


def dr01_metrics(targets: np.ndarray, margins: np.ndarray, split: str,
                 validation_thresholds: dict[int, float] | None = None) -> dict:
    negatives, positives = margins[targets == 0], margins[targets == 1]
    pair = targets < 2
    defined = bool(negatives.size and positives.size)
    metrics = {
        f"{split}_dr01_roc_auc": float(roc_auc_score(targets[pair], margins[pair])) if defined else None,
        f"{split}_dr01_pr_auc": float(average_precision_score(targets[pair], margins[pair])) if defined else None,
    }
    if split == "val":
        # A strict cutoff excludes tied negative scores and guarantees the target
        # minimum specificity on validation, even for small cohorts.
        ordered = np.sort(negatives)[::-1]
        validation_thresholds = {
            specificity: float(ordered[negatives.size * (100 - specificity) // 100])
            for specificity in SPECIFICITIES if negatives.size
        }
    if validation_thresholds is not None:
        for specificity in SPECIFICITIES:
            threshold = validation_thresholds.get(specificity)
            suffix = f"at_specificity_{specificity}"
            metrics[f"{split}_dr01_threshold_{suffix}"] = threshold
            metrics[f"{split}_dr0_specificity_{suffix}"] = (
                float((negatives <= threshold).mean()) if negatives.size and threshold is not None else None
            )
            metrics[f"{split}_dr1_recall_{suffix}"] = (
                float((positives > threshold).mean()) if positives.size and threshold is not None else None
            )
    return metrics


def grading_metrics(targets: np.ndarray, predictions: np.ndarray, matrix: np.ndarray, split: str) -> dict:
    kappa_defined = np.unique(np.concatenate((targets, predictions))).size > 1
    return {
        f"{split}_5class_qwk": float(cohen_kappa_score(
            targets, predictions, labels=range(5), weights="quadratic",
        )) if kappa_defined else None,
        f"{split}_dr0_to_dr1_rate": float(matrix[0, 1] / matrix[0].sum()) if matrix[0].sum() else None,
        f"{split}_dr1_to_dr0_rate": float(matrix[1, 0] / matrix[1].sum()) if matrix[1].sum() else None,
    }
