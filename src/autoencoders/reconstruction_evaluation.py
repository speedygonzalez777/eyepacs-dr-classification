from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.anomaly.anomaly_detection import (
    calculate_ranking_metrics,
    create_retinal_mask,
    masked_l1_per_sample,
)


@torch.inference_mode()
def evaluate_healthy_loss(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    mask_threshold: float,
) -> float:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    for batch in data_loader:
        targets = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            reconstructions = model(targets)
            errors = masked_l1_per_sample(
                reconstructions,
                targets,
                mask_threshold=mask_threshold,
            )
        total_loss += errors.sum().item()
        total_samples += targets.shape[0]
    return total_loss / total_samples


@torch.inference_mode()
def score_data_loader(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    mask_threshold: float,
) -> pd.DataFrame:
    model.eval()
    records: list[dict[str, object]] = []
    for batch in tqdm(data_loader, desc="Scoring", leave=False):
        targets = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            reconstructions = model(targets)
            scores = masked_l1_per_sample(
                reconstructions,
                targets,
                mask_threshold=mask_threshold,
            )

        scores_np = scores.float().cpu().numpy()
        labels_np = batch["binary_label"].numpy()
        levels_np = batch["level"].numpy()
        for index, score in enumerate(scores_np):
            records.append(
                {
                    "image": batch["image_name"][index],
                    "patient_id": batch["patient_id"][index],
                    "split": batch["split"][index],
                    "level": int(levels_np[index]),
                    "binary_label": int(labels_np[index]),
                    "anomaly_score": float(score),
                }
            )
    return pd.DataFrame.from_records(records)


def summarize_validation_scores(scores_df: pd.DataFrame) -> dict[str, float]:
    """Summarize one full validation inference pass without selecting a threshold."""
    required_columns = {"binary_label", "anomaly_score"}
    missing = required_columns.difference(scores_df.columns)
    if missing:
        raise ValueError(f"Validation scores are missing columns: {sorted(missing)}")

    labels = scores_df["binary_label"].to_numpy(dtype=np.int64)
    scores = scores_df["anomaly_score"].to_numpy(dtype=np.float64)
    healthy_scores = scores[labels == 0]
    dr_scores = scores[labels == 1]
    if healthy_scores.size == 0 or dr_scores.size == 0:
        raise ValueError("Full validation metrics require healthy and DR-positive samples")

    ranking_metrics = calculate_ranking_metrics(labels, scores)
    return {
        "healthy_masked_l1": float(healthy_scores.mean()),
        "dr_positive_masked_l1": float(dr_scores.mean()),
        **ranking_metrics,
    }


def should_compute_validation_metrics(
    epoch: int,
    eval_every: int,
    total_epochs: int,
) -> bool:
    """Evaluate ranking metrics initially, periodically, and at the requested end."""
    return epoch == 1 or epoch % eval_every == 0 or epoch == total_epochs


def save_level_analysis(scores_df: pd.DataFrame, output_dir: Path) -> None:
    summary_records: list[dict[str, float | int]] = []
    for level, group in scores_df.groupby("level", sort=True):
        scores = group["anomaly_score"]
        summary_records.append(
            {
                "level": int(level),
                "count": int(len(scores)),
                "mean": float(scores.mean()),
                "std": float(scores.std(ddof=1)) if len(scores) > 1 else 0.0,
                "min": float(scores.min()),
                "q25": float(scores.quantile(0.25)),
                "median": float(scores.median()),
                "q75": float(scores.quantile(0.75)),
                "max": float(scores.max()),
            }
        )
    pd.DataFrame(summary_records).to_csv(
        output_dir / "test_score_distribution_by_level.csv",
        index=False,
    )

    canvas = np.full((500, 1200, 3), 255, dtype=np.uint8)
    all_scores = scores_df["anomaly_score"].to_numpy(dtype=np.float64)
    score_min = float(all_scores.min())
    score_max = float(all_scores.max())
    if score_max <= score_min:
        score_max = score_min + 1e-6

    # Left panel: line histograms using shared bins for healthy and DR-positive.
    left, top, right, bottom = 70, 65, 565, 420
    cv2.rectangle(canvas, (left, top), (right, bottom), (0, 0, 0), 1)
    histogram_data: list[tuple[np.ndarray, tuple[int, int, int], str]] = []
    edges = np.linspace(score_min, score_max, 31)
    maximum_count = 1
    for label, name, color in (
        (0, "Healthy", (31, 119, 180)),
        (1, "DR-positive", (214, 39, 40)),
    ):
        values = scores_df.loc[
            scores_df["binary_label"] == label,
            "anomaly_score",
        ].to_numpy()
        counts, _ = np.histogram(values, bins=edges)
        maximum_count = max(maximum_count, int(counts.max(initial=0)))
        histogram_data.append((counts, color, name))

    centers = (edges[:-1] + edges[1:]) / 2.0
    for counts, color, name in histogram_data:
        points = []
        for center, count in zip(centers, counts):
            x = left + int((center - score_min) / (score_max - score_min) * (right - left))
            y = bottom - int(count / maximum_count * (bottom - top - 10))
            points.append((x, y))
        cv2.polylines(canvas, [np.asarray(points, dtype=np.int32)], False, color, 2)

    cv2.putText(
        canvas,
        "Test anomaly scores by binary class",
        (left, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(canvas, "Healthy", (left + 15, top + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (31, 119, 180), 2, cv2.LINE_AA)
    cv2.putText(canvas, "DR-positive", (left + 115, top + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (214, 39, 40), 2, cv2.LINE_AA)
    cv2.putText(canvas, f"{score_min:.4f}", (left, bottom + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"{score_max:.4f}", (right - 55, bottom + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Masked L1 reconstruction error", (left + 115, bottom + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    # Right panel: compact boxplots for each available original EyePACS level.
    left, top, right, bottom = 680, 65, 1150, 420
    cv2.rectangle(canvas, (left, top), (right, bottom), (0, 0, 0), 1)
    levels = sorted(scores_df["level"].unique())
    for level_index, level in enumerate(levels):
        values = scores_df.loc[
            scores_df["level"] == level,
            "anomaly_score",
        ].to_numpy()
        low, q25, median, q75, high = np.quantile(
            values,
            [0.0, 0.25, 0.5, 0.75, 1.0],
        )

        def score_y(value: float) -> int:
            return bottom - int(
                (value - score_min) / (score_max - score_min) * (bottom - top)
            )

        x = left + int((level_index + 1) * (right - left) / (len(levels) + 1))
        cv2.line(canvas, (x, score_y(low)), (x, score_y(high)), (70, 70, 70), 2)
        cv2.rectangle(
            canvas,
            (x - 22, score_y(q75)),
            (x + 22, score_y(q25)),
            (31, 119, 180),
            2,
        )
        cv2.line(
            canvas,
            (x - 22, score_y(median)),
            (x + 22, score_y(median)),
            (214, 39, 40),
            2,
        )
        cv2.line(canvas, (x - 10, score_y(low)), (x + 10, score_y(low)), (70, 70, 70), 2)
        cv2.line(canvas, (x - 10, score_y(high)), (x + 10, score_y(high)), (70, 70, 70), 2)
        cv2.putText(canvas, str(level), (x - 5, bottom + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

    cv2.putText(
        canvas,
        "Test scores by original EyePACS level",
        (left, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 0, 0),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(canvas, "EyePACS level", (left + 170, bottom + 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(
        str(output_dir / "anomaly_score_distributions.png"),
        cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR),
    )


@torch.inference_mode()
def save_reconstruction_examples(
    model: nn.Module,
    data_loader: DataLoader,
    output_dir: Path,
    device: torch.device,
    use_amp: bool,
    mask_threshold: float,
    examples_per_class: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    saved = {0: 0, 1: 0}
    model.eval()

    for batch in data_loader:
        targets = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            reconstructions = model(targets)
        masks = create_retinal_mask(targets, threshold=mask_threshold)
        error_maps = torch.abs(reconstructions - targets).mean(dim=1, keepdim=True)
        error_maps = error_maps * masks

        for index in range(targets.shape[0]):
            label = int(batch["binary_label"][index])
            if saved[label] >= examples_per_class:
                continue

            original = targets[index].float().cpu().permute(1, 2, 0).numpy()
            reconstruction = (
                reconstructions[index].float().cpu().permute(1, 2, 0).numpy()
            )
            error_map = error_maps[index, 0].float().cpu().numpy()
            nonzero_errors = error_map[error_map > 0]
            vmax = (
                float(np.quantile(nonzero_errors, 0.99))
                if nonzero_errors.size
                else 1.0
            )
            image_name = str(batch["image_name"][index])
            level = int(batch["level"][index])
            class_name = "healthy" if label == 0 else "dr_positive"

            original_uint8 = (np.clip(original, 0, 1) * 255).astype(np.uint8)
            reconstruction_uint8 = (
                np.clip(reconstruction, 0, 1) * 255
            ).astype(np.uint8)
            normalized_error = np.clip(error_map / max(vmax, 1e-8), 0, 1)
            heatmap_bgr = cv2.applyColorMap(
                (normalized_error * 255).astype(np.uint8),
                cv2.COLORMAP_INFERNO,
            )
            heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

            panels = []
            for panel, title in (
                (original_uint8, "Original"),
                (reconstruction_uint8, "Reconstruction"),
                (heatmap_rgb, f"Masked error (p99={vmax:.4f})"),
            ):
                titled_panel = np.full(
                    (panel.shape[0] + 42, panel.shape[1], 3),
                    255,
                    dtype=np.uint8,
                )
                titled_panel[42:] = panel
                cv2.putText(
                    titled_panel,
                    title,
                    (10, 27),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 0),
                    1,
                    cv2.LINE_AA,
                )
                panels.append(titled_panel)
            composite = np.hstack(panels)
            header = np.full((42, composite.shape[1], 3), 255, dtype=np.uint8)
            cv2.putText(
                header,
                f"{image_name} | EyePACS level {level}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )
            composite = np.vstack((header, composite))
            cv2.imwrite(
                str(output_dir / f"{class_name}_{image_name}.png"),
                cv2.cvtColor(composite, cv2.COLOR_RGB2BGR),
            )
            saved[label] += 1

        if all(count >= examples_per_class for count in saved.values()):
            break

    if any(count == 0 for count in saved.values()):
        raise RuntimeError("Could not save examples for both healthy and DR-positive classes")
