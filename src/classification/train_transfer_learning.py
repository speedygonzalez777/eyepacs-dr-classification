import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import re
from pathlib import Path
import subprocess
import sys
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from torchvision import __version__ as torchvision_version

from src.eyepacs_paths import DATASET_MANIFESTS, PROJECT_ROOT, REFERENCE_SPLIT, TRAIN_EVAL_MANIFEST
from src.classification.checkpoint_selection import BCE_MONITOR, F2_MONITOR
from src.classification.evaluation import read_dataset, sha256_file
from src.data.splits import create_patient_level_split
from src.classification.transfer_learning_model import (
    set_convnext_trainable_features,
    set_efficientnet_b3_trainable_features,
)
from src.classification.architectures import IMAGENET_WEIGHTS, TIMM_MODELS
from src.classification.training_config import (
    MAX_LENS_BATCH_SIZE, PREPROCESSED_VARIANTS, TrainingConfig, optimizer_settings, with_preprocessed_input,
)
from src.data.preprocessing import PREPROCESSING_FUNCTIONS
from src.classification.presets import (
    EXPERIMENT_CONFIGS,
    DEFAULT_CONFIG,
    EFFICIENTNET_EXPERIMENT,
    EFFICIENTNET_FINETUNE_START_EPOCH,
    EVALUATION_THRESHOLD,
    FIVE_CLASS_CONFIGS,
    IMAGES_DIR,
    LABELS_CSV,
    PLATEAU_SETTINGS,
    RESULTS_DIR,
    RUN_NAME,
    SPLIT_FRACTIONS,
    TINY_EXPERIMENT,
    TINY_LAST_STAGE,
    TINY_PARTIAL,
    TRAIN_EVAL_SIZE,
    UNFREEZE_SCHEDULE,
)
from src.classification.training import (
    configure_training_mode,
    count_parameters,
    create_dataloader,
    create_model,
    create_optimizer,
    evaluate,
    print_metrics,
    set_seed,
    train_eval_sample,
    train_one_epoch,
)
from src.classification.saved_run import evaluate_checkpoint, evaluate_saved_run


def save_experiment_config(
    output_dir: Path,
    experiment: str | None,
    config: TrainingConfig,
    device: torch.device,
    early_stopping_start_epoch: int,
    split_hash: str,
    train_eval_manifest: str = "train_eval.csv",
    dataset: str | None = None,
    pretrained: bool = True,
    *,
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None

    source_files = (
        "src/classification/train_transfer_learning.py",
        "src/classification/presets.py",
        "src/classification/architectures.py",
        "src/classification/training_config.py",
        "src/classification/training.py",
        "src/classification/saved_run.py",
        "src/classification/dataset.py",
        "src/data/preprocessing.py",
        "src/data/splits.py",
        "src/classification/transfer_learning_model.py",
        "requirements.txt",
    )
    if experiment == "efficientnet_b3_full":
        source_files += ("src/classification/numerical_checks.py",)
    efficientnet_partial = config.training_mode == EFFICIENTNET_EXPERIMENT
    metadata = {
        "run_id": output_dir.name,
        "experiment": experiment,
        "training": asdict(config),
        "pretrained_weights": IMAGENET_WEIGHTS[config.model_name] if pretrained else None,
        "optimizer": "AdamW",
        **({"optimizer_param_groups": optimizer_settings(optimizer)} if optimizer is not None else {}),
        "loss": "BCEWithLogitsLoss",
        "scheduler": (
            {"name": "ReduceLROnPlateau", "monitor": "val_roc_auc", **PLATEAU_SETTINGS}
            if config.use_scheduler else None
        ),
        "unfreeze_schedule": [
            {"first_epoch": epoch, "first_trainable_feature": index}
            for epoch, index in UNFREEZE_SCHEDULE
        ] if config.training_mode == "gradual_unfreeze" else None,
        "early_stopping_start_epoch": early_stopping_start_epoch,
        "data": {
            "labels_csv": str(LABELS_CSV),
            "images_dir": str(IMAGES_DIR),
            "split_manifest": DATASET_MANIFESTS[dataset].name if dataset else "split.csv",
            **({"dataset": dataset} if dataset else {}),
            "split_sha256": split_hash,
            "split_fractions": dict(zip(("train", "val", "test"), SPLIT_FRACTIONS)),
            "augmentation_splits": ["train"],
        },
        "evaluation": {
            "checkpoint_monitor": "val_roc_auc",
            "threshold": EVALUATION_THRESHOLD,
            "probability_dtype": "float32",
        },
        "environment": {
            "device": str(device),
            "amp": device.type == "cuda",
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torchvision": torchvision_version,
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        "git_commit": commit,
        "source_sha256": {
            name: sha256((PROJECT_ROOT / name).read_bytes()).hexdigest()
            for name in source_files
        },
    }
    if efficientnet_partial:
        metadata["unfreeze_schedule"] = [
            {"first_epoch": 1, "trainable_modules": ["classifier"]},
            {
                "first_epoch": EFFICIENTNET_FINETUNE_START_EPOCH,
                "trainable_modules": ["classifier", "features[-2][-1]", "features[-1]"],
            },
        ]
    if config.model_name == "efficientnet_b3":
        metadata["evaluation"]["early_stopping_monitor"] = "val_roc_auc"
        metadata["environment"]["amp_dtype"] = "float16" if device.type == "cuda" else None
    if experiment == "efficientnet_b3_full":
        metadata["evaluation"]["forward_dtype"] = "float32"
    if experiment in {TINY_EXPERIMENT, TINY_PARTIAL}:
        metadata["environment"]["amp_dtype"] = "bfloat16"
        metadata["evaluation"].update(checkpoint_monitor="val_loss", early_stopping_monitor="val_loss",
                                      min_delta_val_loss=config.min_delta_val_loss)
        metadata["data"].update(train_eval_manifest=train_eval_manifest, train_eval_size=TRAIN_EVAL_SIZE,
                                train_eval_stratify="level")
    if experiment == TINY_PARTIAL:
        metadata["trainable_modules"] = [f"features[{TINY_LAST_STAGE}]", "classifier"]
    (output_dir / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def run_training(
    config: TrainingConfig,
    output_dir: Path,
    experiment: str | None = None,
    dataset: str | None = None,
    pretrained: bool = True,
) -> None:
    set_seed(config.random_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tiny = config.model_name == "convnext_tiny"
    tiny_partial = config.training_mode == TINY_PARTIAL
    if tiny and (device.type != "cuda" or not torch.cuda.is_bf16_supported(including_emulation=False)):
        raise RuntimeError(f"{experiment or config.model_name} requires CUDA with native BF16 support.")
    amp_dtype = torch.bfloat16 if tiny else None
    output_dir.mkdir(parents=True, exist_ok=False)
    efficientnet_partial = config.training_mode == EFFICIENTNET_EXPERIMENT
    torch.backends.cudnn.benchmark = efficientnet_partial or device.type == "cuda"
    gradual_unfreeze = config.training_mode == "gradual_unfreeze"
    # Select checkpoints from every stage, but count patience only during full fine-tuning.
    early_stopping_start_epoch = UNFREEZE_SCHEDULE[-1][0] if gradual_unfreeze else 1
    if efficientnet_partial:
        early_stopping_start_epoch = EFFICIENTNET_FINETUNE_START_EPOCH

    print("Device:", device)
    print("Model:", config.model_name)
    print("Training mode:", config.training_mode)
    print("Preprocessing:", config.preprocessing)
    print("Image size:", config.image_size)
    print("Batch size:", config.batch_size)
    print("Learning rate:", config.learning_rate)
    print("Weight decay:", config.weight_decay)
    print("Classifier dropout:", config.classifier_dropout)
    print("Epochs:", config.num_epochs)
    print("Output directory:", output_dir)
    print("TensorBoard:")
    print("  tensorboard --logdir results/classification/transfer_learning")

    if dataset is not None:
        labels_df, split_hash = read_dataset(dataset)
    else:
        train_size, val_size, test_size = SPLIT_FRACTIONS
        labels_df = create_patient_level_split(
            pd.read_csv(LABELS_CSV),
            train_size=train_size,
            val_size=val_size,
            test_size=test_size,
            random_seed=config.random_seed,
        )
    sample = train_eval_sample(labels_df, config.random_seed) if tiny else None
    train_eval_manifest = "train_eval.csv"
    if sample is not None:
        columns = ["image", "patient_id", "level", "binary_label"]
        sample_bytes = sample[columns].to_csv(index=False, lineterminator="\r\n").encode("utf-8")
        if sha256(sample_bytes).hexdigest() == sha256_file(TRAIN_EVAL_MANIFEST):
            train_eval_manifest = TRAIN_EVAL_MANIFEST.relative_to(PROJECT_ROOT).as_posix()
        else:
            (output_dir / train_eval_manifest).write_bytes(sample_bytes)

    if dataset is None:
        manifest = output_dir / "split.csv"
        labels_df[["image", "patient_id", "level", "binary_label", "split"]].to_csv(
            manifest, index=False, lineterminator="\r\n"
        )
        split_hash = sha256_file(manifest)
        if split_hash == sha256_file(REFERENCE_SPLIT):
            manifest.unlink()

    full_b3 = config.model_name == "efficientnet_b3" and config.training_mode == "full_finetune"
    diagnostic_log = output_dir / "numerics.jsonl" if full_b3 else None
    train_loader = create_dataloader(labels_df, "train", config, include_names=full_b3)
    val_loader = create_dataloader(labels_df, "val", config, include_names=full_b3)
    train_eval_loader = None
    if sample is not None:
        train_eval_loader = create_dataloader(sample, "train_eval", config)

    model = create_model(config.model_name, pretrained=pretrained, dropout=config.classifier_dropout)
    model = configure_training_mode(model, config)
    model = model.to(device)
    total_parameters, _ = count_parameters(model)
    print("Total parameters:", total_parameters)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = create_optimizer(model, config)
    save_experiment_config(output_dir, experiment, config, device, early_stopping_start_epoch,
                           split_hash, train_eval_manifest, dataset, pretrained, optimizer=optimizer)
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **PLATEAU_SETTINGS)
        if config.use_scheduler else None
    )

    scaler = torch.amp.GradScaler(enabled=device.type == "cuda" and not tiny)
    writer = SummaryWriter(log_dir=output_dir / "tensorboard")

    best_val_roc_auc = -1.0
    best_val_loss = float("inf")
    patience_reference_loss = float("inf")
    epochs_without_improvement = 0

    history = []

    best_model_path = output_dir / "best_model.pt"
    history_path = output_dir / "history.csv"

    for epoch in range(1, config.num_epochs + 1):
        print(f"\nEpoch {epoch}/{config.num_epochs}")

        model.train()
        if config.training_mode == "head_only":
            configure_training_mode(model, config)
        first_trainable_feature = 0
        early_stopping_active = epoch >= early_stopping_start_epoch
        if gradual_unfreeze:
            first_trainable_feature = next(
                index for start, index in reversed(UNFREEZE_SCHEDULE) if epoch >= start
            )
            set_convnext_trainable_features(model, first_trainable_feature)
        elif tiny_partial:
            # model.train() also enables stochastic depth in frozen stages.
            first_trainable_feature = TINY_LAST_STAGE
            set_convnext_trainable_features(model, first_trainable_feature)
        elif efficientnet_partial:
            set_efficientnet_b3_trainable_features(
                model, finetune_backbone=epoch >= EFFICIENTNET_FINETUNE_START_EPOCH
            )
        _, trainable_parameters = count_parameters(model)
        learning_rate = optimizer.param_groups[0]["lr"]
        print(f"Trainable parameters: {trainable_parameters:,}/{total_parameters:,}")

        train_loss = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device, diagnostic_log=diagnostic_log, epoch=epoch,
            amp_dtype=amp_dtype,
        )

        val_loss, val_metrics = evaluate(
            model=model,
            data_loader=val_loader,
            criterion=criterion,
            device=device, diagnostic_log=diagnostic_log, epoch=epoch,
            use_amp=not full_b3,
            amp_dtype=amp_dtype,
        )

        print(f"Train loss: {train_loss:.4f}")
        print_metrics("Val", val_loss, val_metrics)

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Val/roc_auc", val_metrics["roc_auc"], epoch)
        writer.add_scalar("Val/pr_auc", val_metrics["pr_auc"], epoch)
        writer.add_scalar("Val/balanced_accuracy", val_metrics["balanced_accuracy"], epoch)
        writer.add_scalar("Val/precision", val_metrics["precision"], epoch)
        writer.add_scalar("Val/recall", val_metrics["recall"], epoch)
        writer.add_scalar("Val/specificity", val_metrics["specificity"], epoch)
        writer.add_scalar("Val/f1", val_metrics["f1"], epoch)
        epoch_result = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            **{f"val_{key}": value for key, value in val_metrics.items()}
        }
        if experiment is not None:
            epoch_result.update(
                learning_rate=learning_rate,
                trainable_parameters=trainable_parameters,
            )
            if (config.model_name in TIMM_MODELS or config.model_name == "efficientnet_b3"
                    or tiny or config.split_learning_rates):
                backbone_lr = optimizer.param_groups[1]["lr"] if early_stopping_active else 0.0
                epoch_result["backbone_learning_rate"] = backbone_lr
                writer.add_scalar("Train/backbone_learning_rate", backbone_lr, epoch)
            else:
                epoch_result["first_trainable_feature"] = first_trainable_feature
            epoch_result["early_stopping_active"] = early_stopping_active
            writer.add_scalar("Train/learning_rate", learning_rate, epoch)
            writer.add_scalar("Train/trainable_parameters", trainable_parameters, epoch)
        if train_eval_loader is not None:
            train_eval_loss, _ = evaluate(model, train_eval_loader, criterion, device, amp_dtype=amp_dtype)
            print(f"Train eval loss: {train_eval_loss:.4f}")
            epoch_result["train_eval_loss"] = train_eval_loss
            writer.add_scalar("Loss/train_eval", train_eval_loss, epoch)
            if tiny_partial:
                loss_gap = val_loss - train_eval_loss
                epoch_result["val_minus_train_eval_loss"] = loss_gap
                writer.add_scalar("Loss/val_minus_train_eval", loss_gap, epoch)
                print(f"Val loss minus train eval loss: {loss_gap:+.4f}")
        writer.flush()
        history.append(epoch_result)

        current_val_roc_auc = float(val_metrics["roc_auc"])
        if scheduler is not None:
            scheduler.step(current_val_roc_auc)
            next_learning_rate = optimizer.param_groups[0]["lr"]
            if next_learning_rate != learning_rate:
                print(f"Learning rate for next epoch: {next_learning_rate:g}")

        if tiny:
            save_best = val_loss < best_val_loss
            best_val_loss = min(best_val_loss, val_loss)
            reset_patience = val_loss < patience_reference_loss - config.min_delta_val_loss
            if reset_patience:
                patience_reference_loss = val_loss
        else:
            save_best = current_val_roc_auc > best_val_roc_auc + config.min_delta_roc_auc
            reset_patience = save_best
            if save_best:
                best_val_roc_auc = current_val_roc_auc
        if reset_patience:
            epochs_without_improvement = 0
        if save_best:
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "model_name": config.model_name,
                "training_mode": config.training_mode,
                "preprocessing": config.preprocessing,
                "image_size": config.image_size,
                "batch_size": config.batch_size,
                "learning_rate": config.learning_rate,
                "classifier_learning_rate": config.classifier_learning_rate,
                "backbone_last_stage_learning_rate": config.backbone_last_stage_learning_rate,
                "weight_decay": config.weight_decay,
                "min_delta_roc_auc": config.min_delta_roc_auc,
            }
            if tiny:
                checkpoint.update(best_val_loss=val_loss, val_roc_auc=current_val_roc_auc,
                                  min_delta_val_loss=config.min_delta_val_loss)
            else:
                checkpoint["best_val_roc_auc"] = best_val_roc_auc
            if experiment is not None:
                checkpoint.update(
                    experiment=experiment,
                    run_id=output_dir.name,
                    scaler_state_dict=scaler.state_dict(),
                    split_sha256=split_hash,
                )
                if not efficientnet_partial:
                    checkpoint["first_trainable_feature"] = first_trainable_feature
                if scheduler is not None:
                    checkpoint["scheduler_state_dict"] = scheduler.state_dict()
            # Replace the previous best only once the new checkpoint is fully written.
            tmp_model_path = best_model_path.with_suffix(".pt.tmp")
            torch.save(checkpoint, tmp_model_path)
            tmp_model_path.replace(best_model_path)

            print(f"Saved new best model: {best_model_path}")
        if not reset_patience and early_stopping_active:
            epochs_without_improvement += 1
            print(
                f"No improvement for {epochs_without_improvement}/"
                f"{config.early_stopping_patience} epochs"
            )

        pd.DataFrame(history).to_csv(history_path, index=False)

        if epochs_without_improvement >= config.early_stopping_patience:
            print("Early stopping triggered.")
            break

    writer.close()
    if not best_model_path.is_file():
        raise RuntimeError("Training produced no checkpoint with a valid validation score.")

    if experiment is None:
        test_loader = create_dataloader(labels_df, "test", config)
        evaluate_checkpoint(model, test_loader, device, output_dir)

    print("\nDone.")
    if tiny:
        print("Best validation loss:", best_val_loss)
    else:
        print("Best validation ROC-AUC:", best_val_roc_auc)
    print("Results saved to:", output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EyePACS transfer-learning models.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--experiment", choices=tuple(EXPERIMENT_CONFIGS), help="Train a named experiment.")
    mode.add_argument("--evaluate-test", type=Path, metavar="RUN_DIR", help="Test a selected experiment run.")
    parser.add_argument("--use-best-val-ce", action="store_true", help="Evaluate a run's secondary validation CE checkpoint.")
    parser.add_argument("--dataset", choices=tuple(DATASET_MANIFESTS), help="Use a versioned image roster.")
    preprocessing = parser.add_mutually_exclusive_group()
    preprocessing.add_argument("--no-clahe", action="store_true", help="Use crop_resize for a named timm or LENS experiment.")
    preprocessing.add_argument("--preprocessing", choices=tuple(PREPROCESSING_FUNCTIONS))
    parser.add_argument("--random-init", action="store_true", help="Initialize a new ImageNet experiment without pretrained weights.")
    parser.add_argument("--preprocessed", action="store_true", help="Read preprocessed 512-pixel PNGs.")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--epochs", "--num-epochs", dest="num_epochs", type=int)
    parser.add_argument("--backbone-lr", "--backbone-learning-rate", dest="backbone_lr", type=float)
    parser.add_argument("--classifier-lr", "--classifier-learning-rate", dest="classifier_learning_rate", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--dropout", dest="classifier_dropout", type=float)
    parser.add_argument("--early-stopping-patience", type=int)
    parser.add_argument("--early-stopping-min-delta", type=float)
    parser.add_argument("--checkpoint-monitor", choices=("bce", "f2"), help="Select the five-grade checkpoint metric.")
    parser.add_argument("--min-specificity", type=float, help="Minimum validation specificity for F2 selection.")
    parser.add_argument("--ordinal-loss-weight", type=float, help="Override the LENS ordinal BCE weight.")
    parser.add_argument("--dr01-loss-weight", type=float, help="Override the LENS balanced DR0/DR1 BCE weight.")
    parser.add_argument("--run-id", help="Assign a unique ID to a named experiment.")
    parser.add_argument("--dry-run", action="store_true", help="Print the resolved settings without training.")
    args = parser.parse_args()
    positive = ("batch_size", "num_epochs", "backbone_lr", "classifier_learning_rate", "early_stopping_patience")
    lens_only = ("ordinal_loss_weight", "dr01_loss_weight")
    nonnegative = ("weight_decay", "classifier_dropout", "early_stopping_min_delta", "min_specificity", *lens_only)
    overrides = {name: getattr(args, name) for name in (*positive, *nonnegative) if getattr(args, name) is not None}

    if args.evaluate_test is not None:
        if (overrides or args.preprocessed or args.dataset or args.no_clahe or args.preprocessing
                or args.random_init or args.run_id or args.dry_run or args.checkpoint_monitor):
            parser.error("--evaluate-test uses the settings recorded by the run")
        evaluate_saved_run(args.evaluate_test, use_best_val_ce=args.use_best_val_ce)
        return
    if args.use_best_val_ce:
        parser.error("--use-best-val-ce requires --evaluate-test")

    if (args.dataset or args.run_id) and not args.experiment:
        parser.error("--dataset and --run-id require --experiment")
    if args.run_id is not None and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", args.run_id):
        parser.error("--run-id must contain 1?80 letters, digits, hyphens or underscores")
    for name, value in overrides.items():
        minimum = 0 if name in nonnegative else 1 if isinstance(value, int) else 0
        if not math.isfinite(value) or value < minimum or (name in positive and value == 0):
            parser.error(f"Invalid value for --{name.replace('_', '-')}: {value}")
    if args.classifier_dropout is not None and args.classifier_dropout > 1:
        parser.error("--dropout must be at most 1")

    config = EXPERIMENT_CONFIGS[args.experiment] if args.experiment else DEFAULT_CONFIG
    five_class = args.experiment in FIVE_CLASS_CONFIGS
    timm = config.model_name in TIMM_MODELS
    lens = config.training_mode == "from_scratch"
    if not lens and any(name in overrides for name in lens_only):
        parser.error("Auxiliary loss weights require a LENS experiment")
    if not five_class and (args.checkpoint_monitor or args.min_specificity is not None):
        parser.error("--checkpoint-monitor and --min-specificity require a named five-grade experiment")
    if args.checkpoint_monitor:
        overrides["checkpoint_monitor"] = F2_MONITOR if args.checkpoint_monitor == "f2" else BCE_MONITOR
    uses_f2 = overrides.get("checkpoint_monitor", config.checkpoint_monitor) == F2_MONITOR
    if args.min_specificity is not None and (not uses_f2 or args.min_specificity > 1):
        parser.error("--min-specificity requires F2 selection and a value in [0, 1]")
    if (args.no_clahe or args.random_init) and not (timm or lens):
        parser.error("--no-clahe and --random-init require a named timm or LENS experiment")
    if args.preprocessing or args.no_clahe:
        overrides["preprocessing"] = args.preprocessing or "crop_resize"
    if args.preprocessed and (overrides.get("preprocessing", config.preprocessing) not in PREPROCESSED_VARIANTS
                              or config.image_size != 512):
        parser.error("--preprocessed requires crop_resize or crop_clahe_resize at 512 pixels")

    min_delta = overrides.pop("early_stopping_min_delta", None)
    if min_delta is not None:
        field = "min_delta_val_loss" if five_class or config.model_name == "convnext_tiny" else "min_delta_roc_auc"
        overrides["min_delta_f2" if uses_f2 else field] = min_delta

    backbone_lr = overrides.pop("backbone_lr", None)
    grouped = timm or config.model_name in {"convnext_tiny", "efficientnet_b3"} or config.training_mode == "convnext_partial_finetune"
    if backbone_lr is not None:
        overrides["backbone_last_stage_learning_rate" if grouped else "learning_rate"] = backbone_lr
    if not grouped and args.classifier_learning_rate is not None:
        overrides["split_learning_rates"] = True

    if args.preprocessed:
        config = with_preprocessed_input(config)
    config = replace(config, **overrides)
    if lens and config.batch_size > MAX_LENS_BATCH_SIZE:
        parser.error(f"LENS physical batch size cannot exceed {MAX_LENS_BATCH_SIZE}")
    if config.effective_batch_size and config.effective_batch_size % config.batch_size:
        parser.error(f"--batch-size must divide the effective batch size ({config.effective_batch_size})")
    dataset = args.dataset or ("clean_dataset" if timm or lens else "original" if five_class else None)
    if config.kd_teacher_run is not None and (
        dataset != "clean_dataset" or config.preprocessing != "crop_clahe_resize" or not uses_f2
        or config.dr01_loss_weight
    ):
        parser.error("The LENS KD preset requires clean_dataset, crop_clahe_resize, F2 selection and disabled DR0/DR1 loss")
    pretrained = not (args.random_init or lens)
    if args.dry_run:
        print(json.dumps({"experiment": args.experiment, "dataset": dataset, "five_class": five_class,
                          "pretrained": pretrained, "training": asdict(config)}, indent=2))
        return

    if args.experiment is None:
        run_training(config, RESULTS_DIR / config.model_name / RUN_NAME)
        return
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = args.run_id or f"{timestamp}-{uuid4().hex[:8]}"
    output_dir = RESULTS_DIR / config.model_name / args.experiment / run_id
    if five_class:
        from src.classification.train_convnext_tiny_5class import run_five_class

        run_five_class(output_dir, args.experiment, dataset, config=config, pretrained=pretrained)
    else:
        run_training(config, output_dir, args.experiment, dataset, pretrained=pretrained)
