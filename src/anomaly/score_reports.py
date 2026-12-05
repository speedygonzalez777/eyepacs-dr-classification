from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.anomaly.anomaly_detection import calculate_ranking_metrics
from src.anomaly.anomaly_scoring import SCORE_COLUMNS, SCORE_METHODS
from src.anomaly.scoring_visualization import (
    save_binary_distributions,
    save_pr_curves,
    save_reconstruction_example,
    save_roc_curves,
    save_severity_distributions,
)


def build_comparison_table(score_table: pd.DataFrame) -> pd.DataFrame:
    labels = score_table["binary_label"].to_numpy(dtype=np.int64)
    prevalence = float(labels.mean())
    rows = []
    descriptions = {method.name: method.description for method in SCORE_METHODS}
    for method in SCORE_COLUMNS:
        scores = score_table[method].to_numpy(dtype=np.float64)
        metrics = calculate_ranking_metrics(labels, scores)
        healthy = scores[labels == 0]
        positive = scores[labels == 1]
        rows.append(
            {
                "method": method,
                "description": descriptions[method],
                "roc_auc": metrics["roc_auc"],
                "average_precision": metrics["pr_auc"],
                "prevalence_ap_baseline": prevalence,
                "healthy_n": int(healthy.size),
                "healthy_mean": float(healthy.mean()),
                "healthy_median": float(np.median(healthy)),
                "dr_positive_n": int(positive.size),
                "dr_positive_mean": float(positive.mean()),
                "dr_positive_median": float(np.median(positive)),
            }
        )
    comparison = pd.DataFrame(rows)
    comparison["roc_auc_rank"] = (
        comparison["roc_auc"].rank(method="min", ascending=False).astype(int)
    )
    comparison["average_precision_rank"] = (
        comparison["average_precision"]
        .rank(method="min", ascending=False)
        .astype(int)
    )
    return comparison.sort_values(
        ["roc_auc_rank", "average_precision_rank", "method"]
    ).reset_index(drop=True)


def build_severity_table(score_table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method in SCORE_COLUMNS:
        for level in range(5):
            values = score_table.loc[
                score_table["level"] == level, method
            ].to_numpy(dtype=np.float64)
            if values.size == 0:
                rows.append(
                    {
                        "method": method,
                        "level": level,
                        "n": 0,
                        "mean": np.nan,
                        "median": np.nan,
                        "std": np.nan,
                        "q25": np.nan,
                        "q75": np.nan,
                    }
                )
                continue
            rows.append(
                {
                    "method": method,
                    "level": level,
                    "n": int(values.size),
                    "mean": float(values.mean()),
                    "median": float(np.median(values)),
                    "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
                    "q25": float(np.quantile(values, 0.25)),
                    "q75": float(np.quantile(values, 0.75)),
                }
            )
    return pd.DataFrame(rows)


def format_markdown_table(
    comparison: pd.DataFrame,
    columns: list[str],
) -> str:
    labels = [column.replace("_", " ") for column in columns]
    lines = ["| " + " | ".join(labels) + " |"]
    lines.append("| " + " | ".join("---" for _ in columns) + " |")
    for _, row in comparison.iterrows():
        values = []
        for column in columns:
            value = row[column]
            values.append(f"{value:.4f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_analysis_summary(
    path: Path,
    comparison: pd.DataFrame,
    score_table: pd.DataFrame,
    *,
    checkpoint_path: Path,
    full_validation_count: int,
    patch_min_mask_coverage: float,
    is_subset: bool,
) -> None:
    prevalence = float(score_table["binary_label"].mean())
    best_auc = comparison.sort_values(
        ["roc_auc", "average_precision"], ascending=False
    ).iloc[0]
    best_ap = comparison.sort_values(
        ["average_precision", "roc_auc"], ascending=False
    ).iloc[0]
    table = format_markdown_table(
        comparison,
        [
            "method",
            "roc_auc",
            "roc_auc_rank",
            "average_precision",
            "average_precision_rank",
            "healthy_median",
            "dr_positive_median",
        ],
    )
    subset_warning = (
        "This is a smoke subset, so its ranks are not the controlled-comparison result."
        if is_subset
        else "All rows in the reproduced validation split were scored."
    )
    content = f"""# Frozen-autoencoder anomaly-score comparison

## Protocol

- Frozen checkpoint: `{checkpoint_path}`
- Scored split: validation only ({len(score_table)} of {full_validation_count} validation images)
- Healthy images: {(score_table['binary_label'] == 0).sum()}
- DR-positive images: {(score_table['binary_label'] == 1).sum()}
- DR prevalence / no-skill AP baseline: {prevalence:.6f}
- Score direction was fixed in advance: higher residual means stronger anomaly signal.
- The test split was not loaded, scored, used for tuning, or inspected.
- {subset_warning}

The model performed one reconstruction per image. Every method below used that same
reconstruction and the same retinal mask. Pixel scores use mean-channel absolute
residuals in float32. Non-overlapping patch means include masked retinal pixels only;
patches with less than {patch_min_mask_coverage:.0%} mask coverage are excluded.

## Validation results

{table}

The highest validation ROC-AUC was **{best_auc['method']}**
({best_auc['roc_auc']:.4f}). The highest validation average precision was
**{best_ap['method']}** ({best_ap['average_precision']:.4f}). These are exploratory
validation comparisons, not test estimates. Raw score magnitudes should not be
compared across methods because the aggregations have different scales.

## Interpretation limits

ROC-AUC below 0.5 is retained as observed; score direction was not reversed after
seeing the labels. Average precision should be compared with the prevalence baseline.
Residual and patch heatmaps show where reconstruction disagreement is concentrated,
but without lesion-localization annotations they do not establish that highlighted
regions are diabetic-retinopathy lesions. No method or threshold was selected on test
data, and this experiment does not report final generalization performance.
"""
    path.write_text(content, encoding="utf-8")


def save_figures(
    figures_dir: Path,
    score_table: pd.DataFrame,
    comparison: pd.DataFrame,
    examples: list[dict[str, object]],
    residual_vmax: float,
) -> None:
    labels = score_table["binary_label"].to_numpy(dtype=np.int64)
    levels = score_table["level"].to_numpy(dtype=np.int64)
    methods = list(SCORE_COLUMNS)
    auc_values = comparison.set_index("method")["roc_auc"].to_dict()
    ap_values = comparison.set_index("method")["average_precision"].to_dict()
    save_roc_curves(
        labels,
        score_table,
        methods,
        auc_values,
        figures_dir / "roc_curves.png",
    )
    save_pr_curves(
        labels,
        score_table,
        methods,
        ap_values,
        float(labels.mean()),
        figures_dir / "precision_recall_curves.png",
    )
    save_binary_distributions(labels, score_table, methods, figures_dir)
    save_severity_distributions(levels, score_table, methods, figures_dir)
    examples_dir = figures_dir / "reconstruction_examples"
    examples_dir.mkdir()
    for example in examples:
        save_reconstruction_example(example, examples_dir, residual_vmax)
