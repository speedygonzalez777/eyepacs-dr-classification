"""Evaluate frozen autoencoder encoder features against healthy references."""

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

from src.eyepacs_paths import PROJECT_ROOT
from src.autoencoders.autoencoder_dataset import AutoencoderEyePACSDataset
from src.autoencoders.autoencoder_model import ConvolutionalAutoencoder
from src.anomaly.feature_anomaly import (
    fit_local_memory_reference,
    fit_regularized_mahalanobis,
    parse_encoder_layers,
)
from src.data.splits import create_patient_level_split
from src.anomaly.feature_reports import (
    METHODS,
    build_comparison,
    build_severity,
    save_figures,
    write_analysis_summary,
)
from src.autoencoders.runtime import set_seed
from src.anomaly.validation_inputs import seed_worker, sha256_file
from src.anomaly.feature_references import (
    evaluate_validation,
    extract_global_references,
    extract_local_reference_candidates,
    inspect_encoder,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit healthy-train feature references from a frozen autoencoder encoder "
            "and evaluate the patient-separated validation split only."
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
        default=Path("results/autoencoder_features/ae256_long_seed42"),
    )
    parser.add_argument("--labels-csv", type=Path, default=None)
    parser.add_argument("--images-dir", type=Path, default=None)
    parser.add_argument(
        "--global-feature-layer",
        type=int,
        default=3,
        help="Zero-based encoder stage used for global average pooling.",
    )
    parser.add_argument(
        "--local-feature-layers",
        type=str,
        default="2,3",
        help="Comma-separated encoder stages fused for local embeddings.",
    )
    parser.add_argument(
        "--global-reference-images",
        type=int,
        default=0,
        help="Healthy train images for the global model; 0 uses all available.",
    )
    parser.add_argument("--local-reference-images", type=int, default=250)
    parser.add_argument("--patches-per-reference-image", type=int, default=32)
    parser.add_argument("--max-memory-bank-size", type=int, default=4096)
    parser.add_argument("--local-pool-kernel", type=int, default=3)
    parser.add_argument("--feature-mask-min-coverage", type=float, default=0.50)
    parser.add_argument("--knn-k", type=int, default=1)
    parser.add_argument("--query-chunk-size", type=int, default=512)
    parser.add_argument("--memory-chunk-size", type=int, default=4096)
    parser.add_argument(
        "--local-l2-normalize",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument(
        "--amp", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--examples-per-class", type=int, default=2)
    parser.add_argument(
        "--heatmap-vmax",
        type=float,
        default=0.0,
        help="Shared heatmap maximum; 0 derives the 99th percentile of saved examples.",
    )
    parser.add_argument(
        "--max-validation-samples",
        type=int,
        default=None,
        help="Deterministic stratified validation subset for smoke evaluation only.",
    )
    return parser.parse_args()


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def validate_args(args: argparse.Namespace) -> None:
    positive = (
        "local_reference_images",
        "patches_per_reference_image",
        "max_memory_bank_size",
        "local_pool_kernel",
        "knn_k",
        "query_chunk_size",
        "memory_chunk_size",
        "batch_size",
        "examples_per_class",
    )
    for name in positive:
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.global_reference_images < 0:
        raise ValueError("--global-reference-images cannot be negative")
    if args.local_pool_kernel % 2 == 0:
        raise ValueError("--local-pool-kernel must be odd")
    if args.num_workers < 0:
        raise ValueError("Worker count cannot be negative")
    if not 0.0 <= args.feature_mask_min_coverage <= 1.0:
        raise ValueError("--feature-mask-min-coverage must be between 0 and 1")
    if args.heatmap_vmax < 0.0:
        raise ValueError("--heatmap-vmax cannot be negative")
    if args.max_validation_samples is not None and args.max_validation_samples < 2:
        raise ValueError("--max-validation-samples must be at least 2")


def validate_unused_output_directory(output_dir: Path) -> None:
    if output_dir.exists() and not output_dir.is_dir():
        raise FileExistsError(f"Output path is not a directory: {output_dir}")
    if output_dir.is_dir() and next(output_dir.iterdir(), None) is not None:
        raise FileExistsError(
            "Refusing to overwrite or append to nonempty feature results: "
            f"{output_dir}"
        )


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sha256_image_list(images: list[str]) -> str:
    return hashlib.sha256("\n".join(images).encode("utf-8")).hexdigest()


def load_checkpoint_context(
    checkpoint_path: Path,
) -> tuple[dict[str, Any], dict[str, Any], Path]:
    if checkpoint_path.name != "best_model.pt" or not checkpoint_path.is_file():
        raise FileNotFoundError(
            "A validation-selected best_model.pt checkpoint is required: "
            f"{checkpoint_path}"
        )
    source_config_path = checkpoint_path.parent / "run_config.json"
    if not source_config_path.is_file():
        raise FileNotFoundError(f"Missing source run config: {source_config_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("checkpoint_type") != "best_healthy_validation_model":
        raise ValueError("Checkpoint is not the healthy-validation-selected best model")
    if "model_state_dict" not in checkpoint:
        raise ValueError("Checkpoint has no model_state_dict")
    with source_config_path.open("r", encoding="utf-8") as file:
        source_config = json.load(file)
    return checkpoint, source_config, source_config_path


def deterministic_subset(
    data_frame: pd.DataFrame,
    count: int,
    seed: int,
) -> pd.DataFrame:
    if count <= 0 or count >= len(data_frame):
        return data_frame.reset_index(drop=True).copy()
    return data_frame.sample(n=count, random_state=seed).reset_index(drop=True)


def stratified_validation_subset(
    validation: pd.DataFrame,
    count: int,
    seed: int,
) -> pd.DataFrame:
    if count >= len(validation):
        return validation.reset_index(drop=True).copy()
    validation = validation.copy()
    validation["_order"] = np.arange(len(validation))
    allocations = {0: count // 2, 1: count - count // 2}
    selected = []
    for label, allocation in allocations.items():
        class_frame = validation[validation["binary_label"] == label]
        if class_frame.empty:
            raise RuntimeError(f"Validation has no binary label {label}")
        selected.append(
            class_frame.sample(
                n=min(allocation, len(class_frame)), random_state=seed + label
            )
        )
    return (
        pd.concat(selected)
        .sort_values("_order")
        .drop(columns="_order")
        .reset_index(drop=True)
    )


def prepare_data_frames(
    source_arguments: dict[str, Any],
    labels_csv: Path,
    *,
    global_reference_count: int,
    local_reference_count: int,
    maximum_validation_samples: int | None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int]]:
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
    healthy_train = split_frame.loc[
        (split_frame["split"] == "train") & (split_frame["level"] == 0)
    ].copy()
    validation = split_frame.loc[split_frame["split"] == "val"].copy()
    validation["binary_label"] = (validation["level"].astype(int) > 0).astype(int)
    if healthy_train.empty or set(validation["binary_label"].unique()) != {0, 1}:
        raise RuntimeError("Healthy training references or both validation classes missing")
    if set(healthy_train["patient_id"]) & set(validation["patient_id"]):
        raise RuntimeError("Patient leakage between feature references and validation")

    full_counts = {
        "healthy_train_images": len(healthy_train),
        "healthy_train_patients": healthy_train["patient_id"].nunique(),
        "validation_images": len(validation),
    }
    global_frame = deterministic_subset(
        healthy_train, global_reference_count, seed + 101
    )
    local_frame = deterministic_subset(
        healthy_train, local_reference_count, seed + 202
    )
    if maximum_validation_samples is not None:
        validation = stratified_validation_subset(
            validation, maximum_validation_samples, seed
        )
    return global_frame, local_frame, validation.reset_index(drop=True), full_counts


def make_loader(
    data_frame: pd.DataFrame,
    images_dir: Path,
    *,
    preprocessing: str,
    image_size: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    seed: int,
) -> DataLoader:
    dataset = AutoencoderEyePACSDataset(
        data_frame,
        images_dir,
        preprocessing=preprocessing,
        image_size=image_size,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
    )


def load_frozen_model(
    checkpoint: dict[str, Any], device: torch.device
) -> ConvolutionalAutoencoder:
    model = ConvolutionalAutoencoder(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.requires_grad_(False)
    model.eval()
    return model.to(device)


def validate_score_table(table: pd.DataFrame, expected_images: list[str]) -> None:
    required = {"image", "split", "level", "binary_label", *METHODS}
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"Feature score table is missing: {sorted(missing)}")
    if table["image"].astype(str).tolist() != expected_images:
        raise RuntimeError("Validation image list/order changed during feature scoring")
    if table["image"].duplicated().any() or set(table["split"].unique()) != {"val"}:
        raise RuntimeError("Duplicate or non-validation image entered feature scoring")
    if not np.isfinite(table[list(METHODS)].to_numpy(dtype=float)).all():
        raise RuntimeError("Feature scoring produced a non-finite value")


def main() -> None:
    args = parse_args()
    validate_args(args)
    checkpoint_path = project_path(args.checkpoint).resolve()
    output_dir = project_path(args.output_dir).resolve()
    validate_unused_output_directory(output_dir)

    checkpoint, source_config, source_config_path = load_checkpoint_context(
        checkpoint_path
    )
    source_arguments = source_config.get("arguments")
    required_source = {
        "labels_csv",
        "images_dir",
        "preprocessing",
        "image_size",
        "train_size",
        "val_size",
        "test_size",
        "seed",
    }
    if not isinstance(source_arguments, dict) or required_source.difference(
        source_arguments
    ):
        raise ValueError("Source run config cannot reproduce the data protocol")
    labels_csv = project_path(
        args.labels_csv or Path(source_arguments["labels_csv"])
    ).resolve()
    images_dir = project_path(
        args.images_dir or Path(source_arguments["images_dir"])
    ).resolve()
    if not labels_csv.is_file() or not images_dir.is_dir():
        raise FileNotFoundError("Configured labels or image directory is unavailable")

    image_size = int(checkpoint["image_size"])
    preprocessing = str(checkpoint["preprocessing"])
    seed = int(checkpoint["seed"])
    if (
        image_size != int(source_arguments["image_size"])
        or preprocessing != str(source_arguments["preprocessing"])
        or seed != int(source_arguments["seed"])
    ):
        raise ValueError("Checkpoint and source run config disagree")
    set_seed(seed)
    device = resolve_device(args.device)
    model = load_frozen_model(checkpoint, device)
    stage_count = len(model.encoder)
    local_layers = parse_encoder_layers(args.local_feature_layers, stage_count)
    if not 0 <= args.global_feature_layer < stage_count:
        raise ValueError(
            f"--global-feature-layer must be between 0 and {stage_count - 1}"
        )
    encoder_shapes, receptive_fields = inspect_encoder(model, image_size, device)

    global_frame, local_frame, validation, full_counts = prepare_data_frames(
        source_arguments,
        labels_csv,
        global_reference_count=args.global_reference_images,
        local_reference_count=args.local_reference_images,
        maximum_validation_samples=args.max_validation_samples,
    )
    loaders = {
        "global": make_loader(
            global_frame,
            images_dir,
            preprocessing=preprocessing,
            image_size=image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
            seed=seed + 1,
        ),
        "local": make_loader(
            local_frame,
            images_dir,
            preprocessing=preprocessing,
            image_size=image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
            seed=seed + 2,
        ),
        "validation": make_loader(
            validation,
            images_dir,
            preprocessing=preprocessing,
            image_size=image_size,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            device=device,
            seed=seed + 3,
        ),
    }
    retinal_threshold = float(checkpoint.get("mask_threshold", 0.02))

    global_embeddings = extract_global_references(
        model,
        loaders["global"],
        layer=args.global_feature_layer,
        device=device,
        use_amp=args.amp,
    )
    global_reference = fit_regularized_mahalanobis(global_embeddings)
    del global_embeddings
    local_candidates = extract_local_reference_candidates(
        model,
        loaders["local"],
        layers=local_layers,
        pool_kernel=args.local_pool_kernel,
        patches_per_image=args.patches_per_reference_image,
        retinal_threshold=retinal_threshold,
        min_mask_coverage=args.feature_mask_min_coverage,
        device=device,
        use_amp=args.amp,
        seed=seed + 404,
    )
    local_reference = fit_local_memory_reference(
        local_candidates,
        maximum_size=args.max_memory_bank_size,
        seed=seed + 505,
        l2_normalize=args.local_l2_normalize,
    )
    del local_candidates
    if args.knn_k > local_reference.memory_bank.shape[0]:
        raise ValueError("--knn-k exceeds the fitted memory-bank size")

    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = output_dir / "figures"
    figures_dir.mkdir()
    started_at = datetime.now(timezone.utc)
    start_time = time.perf_counter()
    table, examples = evaluate_validation(
        model,
        loaders["validation"],
        global_reference=global_reference,
        global_layer=args.global_feature_layer,
        local_reference=local_reference,
        local_layers=local_layers,
        local_pool_kernel=args.local_pool_kernel,
        retinal_threshold=retinal_threshold,
        min_mask_coverage=args.feature_mask_min_coverage,
        knn_k=args.knn_k,
        query_chunk_size=args.query_chunk_size,
        memory_chunk_size=args.memory_chunk_size,
        device=device,
        use_amp=args.amp,
        examples_per_class=args.examples_per_class,
    )
    elapsed_seconds = time.perf_counter() - start_time
    expected_images = validation["image"].astype(str).tolist()
    validate_score_table(table, expected_images)
    comparison = build_comparison(table)
    severity = build_severity(table)
    table.to_csv(output_dir / "per_image_scores.csv", index=False)
    comparison.to_csv(output_dir / "comparison.csv", index=False)
    severity.to_csv(output_dir / "per_severity_scores.csv", index=False)
    heatmap_vmax = save_figures(
        figures_dir, table, comparison, examples, args.heatmap_vmax
    )
    smoke_subset = len(validation) != full_counts["validation_images"]
    write_analysis_summary(
        output_dir / "analysis_summary.md",
        comparison=comparison,
        table=table,
        full_counts=full_counts,
        global_reference_count=len(global_frame),
        local_reference_count=len(local_frame),
        global_layer=args.global_feature_layer,
        local_layers=local_layers,
        memory_size=local_reference.memory_bank.shape[0],
        shrinkage=global_reference.shrinkage,
        image_size=image_size,
        receptive_fields=receptive_fields,
        smoke_subset=smoke_subset,
    )

    run_config = {
        "created_at_utc": started_at.isoformat(),
        "protocol": "frozen_autoencoder_encoder_healthy_reference_validation_only",
        "exploratory": True,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "source_run_config": str(source_config_path),
        "preprocessing": preprocessing,
        "image_size": image_size,
        "model_config": checkpoint["model_config"],
        "encoder_stage_shapes_chw": encoder_shapes,
        "encoder_receptive_fields": receptive_fields,
        "data": {
            "labels_csv": str(labels_csv),
            "images_dir": str(images_dir),
            "seed": seed,
            "full_counts": full_counts,
            "global_reference_images": len(global_frame),
            "global_reference_patients": global_frame["patient_id"].nunique(),
            "global_reference_list_sha256": sha256_image_list(
                global_frame["image"].astype(str).tolist()
            ),
            "local_reference_images": len(local_frame),
            "local_reference_patients": local_frame["patient_id"].nunique(),
            "local_reference_list_sha256": sha256_image_list(
                local_frame["image"].astype(str).tolist()
            ),
            "validation_images": len(validation),
            "validation_list_sha256": sha256_image_list(expected_images),
            "validation_smoke_subset": smoke_subset,
            "reference_split": "healthy train only",
            "evaluation_split": "validation only",
            "test_split_accessed": False,
        },
        "global_method": {
            "feature_layer": args.global_feature_layer,
            "pooling": "global_average",
            "standardization": "healthy_train_only_per_channel",
            "covariance": "LedoitWolf",
            "shrinkage": global_reference.shrinkage,
            "feature_dimension": global_reference.location.shape[0],
        },
        "local_method": {
            "feature_layers": list(local_layers),
            "alignment_grid": encoder_shapes[min(local_layers)][1:],
            "pool_kernel": args.local_pool_kernel,
            "retinal_mask_threshold": retinal_threshold,
            "feature_mask_min_coverage": args.feature_mask_min_coverage,
            "patches_per_reference_image": args.patches_per_reference_image,
            "candidate_embeddings": local_reference.candidate_count,
            "memory_bank_size": local_reference.memory_bank.shape[0],
            "memory_sampling": "deterministic_uniform_without_replacement",
            "standardization": "healthy_train_patches_only_per_channel",
            "l2_normalized": local_reference.l2_normalized,
            "knn_k": args.knn_k,
            "query_chunk_size": args.query_chunk_size,
            "memory_chunk_size": args.memory_chunk_size,
            "image_aggregations": ["maximum", "highest_5_percent_mean"],
        },
        "inference": {
            "device": str(device),
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
            "requested_amp": args.amp,
            "effective_amp": args.amp and device.type == "cuda",
            "feature_arithmetic": "float32_after_encoder_forward",
            "torch_inference_mode": True,
            "trainable_parameters": 0,
            "validation_elapsed_seconds": elapsed_seconds,
        },
        "figures": {
            "examples_per_class": args.examples_per_class,
            "shared_heatmap_vmax": heatmap_vmax,
            "heatmap_interpretation": "feature dissimilarity, not lesion localization",
        },
        "software": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "opencv": cv2.__version__,
        },
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2), encoding="utf-8"
    )
    print("\nFrozen-encoder feature experiment complete")
    print(f"Healthy global references: {len(global_frame)}")
    print(f"Healthy local references: {len(local_frame)}")
    print(f"Validation images: {len(validation)}")
    print(f"Output: {output_dir}")
    print(
        comparison[
            ["method", "roc_auc", "average_precision", "roc_auc_rank", "average_precision_rank"]
        ].to_string(index=False)
    )
