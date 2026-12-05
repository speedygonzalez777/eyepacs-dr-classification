from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.anomaly.anomaly_detection import calculate_ranking_metrics
from src.anomaly.feature_visualization import save_feature_anomaly_example
from src.anomaly.scoring_visualization import (
    save_binary_distributions,
    save_pr_curves,
    save_roc_curves,
    save_severity_distributions,
)


METHODS = (
    "global_mahalanobis",
    "local_knn_max",
    "local_knn_top5pct_mean",
)


METHOD_DESCRIPTIONS = {
    "global_mahalanobis": (
        "Ledoit-Wolf Mahalanobis distance of standardized global encoder features"
    ),
    "local_knn_max": "Maximum local encoder-feature kNN distance",
    "local_knn_top5pct_mean": (
        "Mean of the highest 5% local encoder-feature kNN distances"
    ),
}


def build_comparison(table: pd.DataFrame) -> pd.DataFrame:
    labels = table["binary_label"].to_numpy(dtype=np.int64)
    prevalence = float(labels.mean())
    rows = []
    for method in METHODS:
        scores = table[method].to_numpy(dtype=np.float64)
        healthy = scores[labels == 0]
        positive = scores[labels == 1]
        metrics = calculate_ranking_metrics(labels, scores)
        rows.append(
            {
                "method": method,
                "description": METHOD_DESCRIPTIONS[method],
                "roc_auc": metrics["roc_auc"],
                "average_precision": metrics["pr_auc"],
                "prevalence_ap_baseline": prevalence,
                "healthy_n": healthy.size,
                "healthy_mean": healthy.mean(),
                "healthy_median": np.median(healthy),
                "dr_positive_n": positive.size,
                "dr_positive_mean": positive.mean(),
                "dr_positive_median": np.median(positive),
            }
        )
    comparison = pd.DataFrame(rows)
    comparison["roc_auc_rank"] = comparison["roc_auc"].rank(
        ascending=False, method="min"
    ).astype(int)
    comparison["average_precision_rank"] = comparison["average_precision"].rank(
        ascending=False, method="min"
    ).astype(int)
    return comparison.sort_values(
        ["roc_auc_rank", "average_precision_rank", "method"]
    ).reset_index(drop=True)


def build_severity(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method in METHODS:
        for level in range(5):
            values = table.loc[table["level"] == level, method].to_numpy(dtype=float)
            rows.append(
                {
                    "method": method,
                    "level": level,
                    "n": values.size,
                    "mean": values.mean() if values.size else np.nan,
                    "median": np.median(values) if values.size else np.nan,
                    "std": values.std(ddof=1) if values.size > 1 else 0.0,
                    "q25": np.quantile(values, 0.25) if values.size else np.nan,
                    "q75": np.quantile(values, 0.75) if values.size else np.nan,
                }
            )
    return pd.DataFrame(rows)


def markdown_comparison(comparison: pd.DataFrame) -> str:
    lines = [
        "| Method | ROC-AUC | AP | AP baseline | Healthy median | DR median |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, row in comparison.iterrows():
        lines.append(
            f"| {row['method']} | {row['roc_auc']:.4f} | "
            f"{row['average_precision']:.4f} | "
            f"{row['prevalence_ap_baseline']:.4f} | "
            f"{row['healthy_median']:.4f} | {row['dr_positive_median']:.4f} |"
        )
    return "\n".join(lines)


def write_analysis_summary(
    path: Path,
    *,
    comparison: pd.DataFrame,
    table: pd.DataFrame,
    full_counts: dict[str, int],
    global_reference_count: int,
    local_reference_count: int,
    global_layer: int,
    local_layers: tuple[int, ...],
    memory_size: int,
    shrinkage: float,
    image_size: int,
    receptive_fields: dict[int, dict[str, int]],
    smoke_subset: bool,
) -> None:
    best_auc = comparison.iloc[comparison["roc_auc"].argmax()]
    subset_note = (
        "This is a smoke subset; its metrics and ranks are not research results."
        if smoke_subset
        else "The complete reproduced validation split was evaluated."
    )
    layer_details = ", ".join(
        f"stage {layer}: stride {receptive_fields[layer]['feature_stride_pixels']}, "
        f"theoretical receptive field {receptive_fields[layer]['receptive_field_pixels']} px"
        for layer in sorted(set((global_layer, *local_layers)))
    )
    path.write_text(
        f"""# Frozen-encoder feature anomaly experiment

## Protocol

- Frozen autoencoder; decoder and all weights remained unchanged.
- Global reference: {global_reference_count} healthy training images only.
- Local reference: {local_reference_count} healthy training images only.
- Local standardized memory bank: {memory_size} embeddings.
- Validation: {len(table)} of {full_counts['validation_images']} images; test was not loaded.
- DR prevalence / no-skill AP baseline: {table['binary_label'].mean():.6f}.
- Higher scores were fixed as more anomalous; scores were never reversed.
- {subset_note}

Global stage-{global_layer} features were globally averaged, standardized using healthy
training data, and fitted with a Ledoit-Wolf covariance estimator (shrinkage
{shrinkage:.6f}). Local stages {local_layers} were aligned, concatenated, smoothed,
masked to retinal feature cells, standardized using healthy training patches, and
compared with the healthy memory bank using chunked k-nearest-neighbor distance.

## Validation comparison

{markdown_comparison(comparison)}

The best validation ROC-AUC was **{best_auc['method']}**
({best_auc['roc_auc']:.4f}). This is exploratory development selection, not a test-set
estimate and not evidence of improvement unless compared after the complete validation
run with the reconstruction baselines.

## Resolution and representation limits

At {image_size}x{image_size}, {layer_details}. Small DR findings can occupy only a few
input pixels. Stage-2 cells therefore mix each small finding with surrounding anatomy,
while stage 3 is coarser still. The reconstruction-trained encoder was optimized to
support average pixel recovery, not to separate lesions; fine vascular or lesion cues
may be attenuated or treated as nuisance variation. Global pooling discards spatial
locality entirely. Local kNN preserves a coarse map but may still respond mainly to the
optic disc, vessels, illumination, borders, camera differences, or blur.

Heatmaps localize feature-space dissimilarity only. Without lesion annotations they do
not identify DR lesions or biomarkers. Memory-bank sampling, layer choice, pooling,
normalization, and kNN aggregation are validation-stage design choices. No threshold
was selected and no test image was used.
""",
        encoding="utf-8",
    )


def save_figures(
    figures_dir: Path,
    table: pd.DataFrame,
    comparison: pd.DataFrame,
    examples: list[dict[str, object]],
    requested_heatmap_vmax: float,
) -> float:
    labels = table["binary_label"].to_numpy(dtype=np.int64)
    levels = table["level"].to_numpy(dtype=np.int64)
    auc_values = comparison.set_index("method")["roc_auc"].to_dict()
    ap_values = comparison.set_index("method")["average_precision"].to_dict()
    methods = list(METHODS)
    save_roc_curves(
        labels, table, methods, auc_values, figures_dir / "roc_curves.png"
    )
    save_pr_curves(
        labels,
        table,
        methods,
        ap_values,
        float(labels.mean()),
        figures_dir / "precision_recall_curves.png",
    )
    save_binary_distributions(labels, table, methods, figures_dir)
    save_severity_distributions(levels, table, methods, figures_dir)

    finite_example_scores = np.concatenate(
        [
            np.asarray(example["local_score_map"], dtype=float)[
                np.isfinite(np.asarray(example["local_score_map"], dtype=float))
            ]
            for example in examples
        ]
    )
    heatmap_vmax = requested_heatmap_vmax or float(
        np.quantile(finite_example_scores, 0.99)
    )
    heatmap_vmax = max(heatmap_vmax, np.finfo(float).eps)
    heatmap_dir = figures_dir / "feature_anomaly_heatmaps"
    for example in examples:
        save_feature_anomaly_example(
            example, heatmap_dir, heatmap_vmax=heatmap_vmax
        )
    return heatmap_vmax
