"""Compare frozen-autoencoder anomaly scores on the validation split only."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import sklearn
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.eyepacs_paths import PROJECT_ROOT
from src.anomaly.anomaly_detection import create_retinal_mask
from src.anomaly.anomaly_scoring import (
    SCORE_METHODS,
    calculate_all_anomaly_scores,
    calculate_pixel_residuals,
    validate_per_image_score_table,
)
from src.autoencoders.autoencoder_dataset import AutoencoderEyePACSDataset
from src.autoencoders.autoencoder_model import ConvolutionalAutoencoder
from src.data.splits import create_patient_level_split
from src.autoencoders.runtime import resolve_device, set_seed
from src.anomaly.validation_inputs import seed_worker, sha256_file
from src.anomaly.score_reports import (
    build_comparison_table,
    build_severity_table,
    save_figures,
    write_analysis_summary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare localized reconstruction-residual scores from one frozen "
            "autoencoder checkpoint. Only the patient-level validation split is used."
        )
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "results/autoencoder/crop_resize/ae256_long_seed42/best_model.pt"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/autoencoder_scoring/ae256_long_seed42"),
    )
    parser.add_argument(
        "--labels-csv",
        type=Path,
        default=None,
        help="Optional relocation of the labels file recorded in the source run config.",
    )
    parser.add_argument(
        "--images-dir",
        type=Path,
        default=None,
        help="Optional relocation of the image directory recorded in the source run config.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use CUDA mixed precision for model inference; residuals remain float32.",
    )
    parser.add_argument(
        "--patch-min-mask-coverage",
        type=float,
        default=0.25,
        help="Minimum retinal-mask fraction required for a patch to be scored.",
    )
    parser.add_argument("--examples-per-class", type=int, default=2)
    parser.add_argument(
        "--residual-vmax",
        type=float,
        default=0.10,
        help="Fixed maximum residual used by every heatmap (pixel values are in [0,1]).",
    )
    parser.add_argument(
        "--max-validation-samples",
        type=int,
        default=None,
        help=(
            "Deterministic stratified validation subset for a tiny smoke run only. "
            "Omit for the controlled comparison."
        ),
    )
    return parser.parse_args()


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def validate_args(args: argparse.Namespace) -> None:
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.num_workers < 0:
        raise ValueError("--num-workers cannot be negative")
    if not 0.0 <= args.patch_min_mask_coverage <= 1.0:
        raise ValueError("--patch-min-mask-coverage must be between 0 and 1")
    if args.examples_per_class < 0:
        raise ValueError("--examples-per-class cannot be negative")
    if args.residual_vmax <= 0.0:
        raise ValueError("--residual-vmax must be positive")
    if args.max_validation_samples is not None and args.max_validation_samples < 2:
        raise ValueError("--max-validation-samples must be at least 2")


def validate_unused_output_directory(output_dir: Path) -> None:
    """Refuse to add to or overwrite a nonempty experiment directory."""
    if output_dir.exists() and not output_dir.is_dir():
        raise FileExistsError(f"Output path exists and is not a directory: {output_dir}")
    if output_dir.is_dir() and next(output_dir.iterdir(), None) is not None:
        raise FileExistsError(
            "Refusing to overwrite or append to a nonempty result directory: "
            f"{output_dir}"
        )


def create_output_directories(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir()
    return figures_dir


def sha256_image_list(images: list[str]) -> str:
    return hashlib.sha256("\n".join(images).encode("utf-8")).hexdigest()


def load_checkpoint_and_source_config(
    checkpoint_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], Path]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if checkpoint_path.name != "best_model.pt":
        raise ValueError(
            "This comparison requires a validation-selected best_model.pt, not a "
            "last/resume checkpoint."
        )
    source_config_path = checkpoint_path.parent / "run_config.json"
    if not source_config_path.is_file():
        raise FileNotFoundError(
            "The source run_config.json is required to reproduce the patient split: "
            f"{source_config_path}"
        )
    with source_config_path.open("r", encoding="utf-8") as file:
        source_config = json.load(file)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if "model_state_dict" not in checkpoint:
        raise ValueError(
            "Selected checkpoint does not have the frozen best-model state format."
        )
    if checkpoint.get("checkpoint_type") == "eyepacs_autoencoder_training_state":
        raise ValueError("A last/resume training checkpoint cannot be evaluated here")
    return checkpoint, source_config, source_config_path


def select_validation_only(labels_with_splits: pd.DataFrame) -> pd.DataFrame:
    validation = labels_with_splits.loc[
        labels_with_splits["split"] == "val"
    ].copy()
    if validation.empty:
        raise RuntimeError("The reproduced patient split has no validation samples")
    if set(validation["split"].unique()) != {"val"}:
        raise RuntimeError("Non-validation rows entered the scoring data frame")
    validation["binary_label"] = (validation["level"].astype(int) > 0).astype(int)
    if set(validation["binary_label"].unique()) != {0, 1}:
        raise RuntimeError("Validation scoring requires both healthy and DR-positive eyes")
    return validation.reset_index(drop=True)


def deterministic_stratified_subset(
    validation: pd.DataFrame,
    sample_count: int,
    seed: int,
) -> pd.DataFrame:
    validation = validation.copy()
    validation["_validation_order"] = np.arange(len(validation))
    allocations = {0: sample_count // 2, 1: sample_count - sample_count // 2}
    selected = []
    for label, count in allocations.items():
        class_frame = validation[validation["binary_label"] == label]
        if class_frame.empty:
            raise RuntimeError(f"No validation samples for binary label {label}")
        selected.append(
            class_frame.sample(
                n=min(count, len(class_frame)),
                random_state=seed + label,
            )
        )
    subset = pd.concat(selected).sort_values("_validation_order")
    return subset.drop(columns="_validation_order").reset_index(drop=True)


def reproduce_validation_frame(
    source_arguments: dict[str, Any],
    labels_csv: Path,
    maximum_samples: int | None,
) -> tuple[pd.DataFrame, int]:
    labels = pd.read_csv(labels_csv)
    missing = {"image", "level"}.difference(labels.columns)
    if missing:
        raise ValueError(f"Labels CSV is missing columns: {sorted(missing)}")
    seed = int(source_arguments["seed"])
    split_frame = create_patient_level_split(
        labels,
        train_size=float(source_arguments["train_size"]),
        val_size=float(source_arguments["val_size"]),
        test_size=float(source_arguments["test_size"]),
        random_seed=seed,
    )
    validation = select_validation_only(split_frame)
    full_count = len(validation)
    if maximum_samples is not None and maximum_samples < full_count:
        validation = deterministic_stratified_subset(
            validation, maximum_samples, seed
        )
    return validation, full_count


def load_frozen_model(
    checkpoint: dict[str, Any],
    device: torch.device,
) -> tuple[ConvolutionalAutoencoder, dict[str, int]]:
    model_config = checkpoint.get("model_config", {})
    architecture = {
        "base_channels": int(model_config.get("base_channels", 32)),
        "latent_channels": int(model_config.get("latent_channels", 256)),
    }
    model = ConvolutionalAutoencoder(**architecture)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.requires_grad_(False)
    model.eval()
    return model.to(device), architecture


@torch.inference_mode()
def score_validation_loader(
    model: ConvolutionalAutoencoder,
    data_loader: DataLoader,
    device: torch.device,
    *,
    use_amp: bool,
    mask_threshold: float,
    patch_min_mask_coverage: float,
    examples_per_class: int,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    rows: list[dict[str, Any]] = []
    examples: list[dict[str, object]] = []
    example_counts = {0: 0, 1: 0}
    amp_enabled = use_amp and device.type == "cuda"

    for batch in tqdm(data_loader, desc="Scoring validation", unit="batch"):
        originals = batch["image"].to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            reconstructions = model(originals)

        residuals = calculate_pixel_residuals(originals, reconstructions)
        masks = create_retinal_mask(originals.float(), threshold=mask_threshold)[:, 0]
        scores, patch_maps = calculate_all_anomaly_scores(
            residuals,
            masks,
            min_patch_mask_coverage=patch_min_mask_coverage,
        )

        batch_size = originals.shape[0]
        for index in range(batch_size):
            label = int(batch["binary_label"][index])
            row: dict[str, Any] = {
                "image": str(batch["image_name"][index]),
                "patient_id": str(batch["patient_id"][index]),
                "split": str(batch["split"][index]),
                "level": int(batch["level"][index]),
                "binary_label": label,
            }
            row.update(
                {
                    method: float(values[index].detach().cpu())
                    for method, values in scores.items()
                }
            )
            rows.append(row)

            if example_counts[label] < examples_per_class:
                examples.append(
                    {
                        "image": row["image"],
                        "binary_label": label,
                        "level": row["level"],
                        "original": originals[index]
                        .float()
                        .detach()
                        .cpu()
                        .permute(1, 2, 0)
                        .numpy(),
                        "reconstruction": reconstructions[index]
                        .float()
                        .detach()
                        .cpu()
                        .permute(1, 2, 0)
                        .numpy(),
                        "residual": residuals[index].detach().cpu().numpy(),
                        "mask": masks[index].detach().cpu().numpy(),
                        "patch16_map": patch_maps[16][index].detach().cpu().numpy(),
                        "patch32_map": patch_maps[32][index].detach().cpu().numpy(),
                    }
                )
                example_counts[label] += 1

    return pd.DataFrame(rows), examples


def main() -> None:
    args = parse_args()
    validate_args(args)
    checkpoint_path = project_path(args.checkpoint).resolve()
    output_dir = project_path(args.output_dir).resolve()
    validate_unused_output_directory(output_dir)

    checkpoint, source_config, source_config_path = load_checkpoint_and_source_config(
        checkpoint_path
    )
    source_arguments = source_config.get("arguments")
    if not isinstance(source_arguments, dict):
        raise ValueError("Source run_config.json has no arguments object")
    required_source_arguments = {
        "labels_csv",
        "images_dir",
        "preprocessing",
        "image_size",
        "train_size",
        "val_size",
        "test_size",
        "seed",
    }
    missing_source_arguments = required_source_arguments.difference(source_arguments)
    if missing_source_arguments:
        raise ValueError(
            "Source run config cannot reproduce evaluation: missing "
            f"{sorted(missing_source_arguments)}"
        )

    labels_csv = project_path(
        args.labels_csv or Path(source_arguments["labels_csv"])
    ).resolve()
    images_dir = project_path(
        args.images_dir or Path(source_arguments["images_dir"])
    ).resolve()
    if not labels_csv.is_file():
        raise FileNotFoundError(f"Labels CSV not found: {labels_csv}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    checkpoint_image_size = int(checkpoint["image_size"])
    checkpoint_preprocessing = str(checkpoint["preprocessing"])
    if checkpoint_image_size != int(source_arguments["image_size"]):
        raise ValueError("Checkpoint and source run config disagree on image size")
    if checkpoint_preprocessing != str(source_arguments["preprocessing"]):
        raise ValueError("Checkpoint and source run config disagree on preprocessing")
    if checkpoint_image_size % 32 != 0:
        raise ValueError("Image resolution must be divisible by both patch sizes")

    seed = int(checkpoint.get("seed", source_arguments["seed"]))
    if seed != int(source_arguments["seed"]):
        raise ValueError("Checkpoint and source run config disagree on split seed")
    set_seed(seed)
    validation, full_validation_count = reproduce_validation_frame(
        source_arguments,
        labels_csv,
        args.max_validation_samples,
    )
    expected_images = validation["image"].astype(str).tolist()
    dataset = AutoencoderEyePACSDataset(
        validation,
        images_dir,
        preprocessing=checkpoint_preprocessing,
        image_size=checkpoint_image_size,
    )
    loader_generator = torch.Generator().manual_seed(seed)
    device = resolve_device(args.device)
    data_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.num_workers > 0,
        worker_init_fn=seed_worker,
        generator=loader_generator,
    )
    model, architecture = load_frozen_model(checkpoint, device)
    mask_threshold = float(checkpoint.get("mask_threshold", 0.02))

    figures_dir = create_output_directories(output_dir)
    started_at = datetime.now(timezone.utc)
    start_time = time.perf_counter()
    score_table, examples = score_validation_loader(
        model,
        data_loader,
        device,
        use_amp=args.amp,
        mask_threshold=mask_threshold,
        patch_min_mask_coverage=args.patch_min_mask_coverage,
        examples_per_class=args.examples_per_class,
    )
    elapsed_seconds = time.perf_counter() - start_time
    validate_per_image_score_table(score_table, expected_images)
    if set(score_table["split"].unique()) != {"val"}:
        raise RuntimeError("Scored table contains a split other than validation")

    comparison = build_comparison_table(score_table)
    severity = build_severity_table(score_table)
    score_table.to_csv(output_dir / "per_image_scores.csv", index=False)
    comparison.to_csv(output_dir / "scoring_comparison.csv", index=False)
    severity.to_csv(output_dir / "per_severity_scores.csv", index=False)
    save_figures(
        figures_dir,
        score_table,
        comparison,
        examples,
        args.residual_vmax,
    )
    write_analysis_summary(
        output_dir / "analysis_summary.md",
        comparison,
        score_table,
        checkpoint_path=checkpoint_path,
        full_validation_count=full_validation_count,
        patch_min_mask_coverage=args.patch_min_mask_coverage,
        is_subset=len(score_table) != full_validation_count,
    )

    run_config = {
        "created_at_utc": started_at.isoformat(),
        "protocol": "frozen_best_checkpoint_validation_only_scoring_comparison",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "checkpoint_type": checkpoint.get("checkpoint_type"),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "source_run_config": str(source_config_path),
        "labels_csv": str(labels_csv),
        "images_dir": str(images_dir),
        "output_dir": str(output_dir),
        "preprocessing": checkpoint_preprocessing,
        "image_size": checkpoint_image_size,
        "model_config": architecture,
        "mask_threshold": mask_threshold,
        "split": {
            "name": "val",
            "train_size": float(source_arguments["train_size"]),
            "val_size": float(source_arguments["val_size"]),
            "test_size": float(source_arguments["test_size"]),
            "seed": seed,
            "full_validation_count": full_validation_count,
            "scored_count": len(score_table),
            "validation_image_list_sha256": sha256_image_list(expected_images),
            "smoke_subset": len(score_table) != full_validation_count,
        },
        "scoring": {
            "score_direction": "higher_is_more_anomalous_fixed_in_advance",
            "pixel_residual": "float32_mean_channel_absolute_error",
            "patch_stride": "non_overlapping",
            "patch_min_mask_coverage": args.patch_min_mask_coverage,
            "methods": [
                {"name": method.name, "description": method.description}
                for method in SCORE_METHODS
            ],
        },
        "inference": {
            "device": str(device),
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "requested_amp": args.amp,
            "effective_amp": args.amp and device.type == "cuda",
            "torch_inference_mode": True,
            "model_parameters_trainable": 0,
            "elapsed_seconds": elapsed_seconds,
        },
        "figures": {
            "examples_per_class": args.examples_per_class,
            "residual_vmax": args.residual_vmax,
            "distribution_normalization": "per_method_validation_z_score_for_plot_only",
            "raw_scores_used_for_metrics": True,
        },
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "opencv": cv2.__version__,
        },
        "test_split_accessed": False,
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2), encoding="utf-8"
    )

    print("\nValidation-only scoring comparison complete")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Images scored: {len(score_table)}")
    print(f"Output: {output_dir}")
    print(
        comparison[
            ["method", "roc_auc", "average_precision", "roc_auc_rank", "average_precision_rank"]
        ].to_string(index=False)
    )
