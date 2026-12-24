import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
import math
import re
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
from filelock import FileLock, Timeout
from torch import nn
from torch.utils.tensorboard import SummaryWriter
from torchvision import __version__ as torchvision_version

from src.classification.augmentation_ablation import ablation_factors
from src.eyepacs_paths import DATASET_MANIFESTS, PROJECT_ROOT, REFERENCE_SPLIT, TRAIN_EVAL_MANIFEST
from src.classification.checkpoint_selection import BCE_MONITOR, F2_MONITOR
from src.classification.detail_data import DETAIL_1024_AUGMENTATION, DetailAugmentation
from src.classification.detail_dr01 import DETAIL_EXPERIMENTS, DETAIL_FINETUNE, DETAIL_FINETUNE_1024
from src.classification.detail_multitask import DETAIL_MULTITASK_1024
from src.classification.dr01_specialist import SPECIALIST_MODEL
from src.classification.grade_resume import ResumeError, require_run_directory
from src.classification.result_paths import resolve_result_path, result_run_directory, training_method
from src.classification.lens_dual import DUAL_MODEL
from src.classification.lens_net_v3a import LENS_GENERATION_MODELS, generation_architecture
from src.classification.evaluation import read_dataset, sha256_file
from src.data.splits import create_patient_level_split
from src.classification.transfer_learning_model import (
    set_convnext_trainable_features,
    set_efficientnet_b3_trainable_features,
)
from src.classification.architectures import IMAGENET_WEIGHTS, TIMM_MODELS
from src.classification.training_config import (
    MAX_LENS_BATCH_SIZE, MAX_SPECIALIST_BATCH_SIZE, PREPROCESSED_VARIANTS, TrainingConfig,
    optimizer_settings, with_preprocessed_input,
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
    LENS_GENERATION_KD_EXPERIMENTS,
    LENS_V2_KD_SNAPSHOT_EPOCHS,
    LENS_V1_AUGMENTATION_ABLATIONS,
    PLATEAU_SETTINGS,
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
    set_seed,
    train_eval_sample,
    train_one_epoch,
)
from src.classification.saved_run import evaluate_checkpoint, evaluate_saved_run
from src.classification.training_progress import (
    report_checkpoint, report_binary_metrics, report_early_stopping, report_epoch_start,
)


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
        "method": training_method(pretrained=pretrained),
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


def binary_training_device(experiment, model_name):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if model_name == "convnext_tiny" and (
        device.type != "cuda" or not torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        raise RuntimeError(f"{experiment or model_name} requires CUDA with native BF16 support.")
    return device


def run_training(
    config: TrainingConfig,
    output_dir: Path,
    experiment: str | None = None,
    dataset: str | None = None,
    pretrained: bool = True,
) -> None:
    set_seed(config.random_seed)

    device = binary_training_device(experiment, config.model_name)
    tiny = config.model_name == "convnext_tiny"
    tiny_partial = config.training_mode == TINY_PARTIAL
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
    print("  tensorboard --logdir results/classification")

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
        report_epoch_start(epoch, config.num_epochs, trainable_parameters)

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
            min_specificity=config.min_specificity,
        )

        report_binary_metrics(train_loss, val_loss, val_metrics)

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
            epoch_result["train_eval_loss"] = train_eval_loss
            writer.add_scalar("Loss/train_eval", train_eval_loss, epoch)
            if tiny_partial:
                loss_gap = val_loss - train_eval_loss
                epoch_result["val_minus_train_eval_loss"] = loss_gap
                writer.add_scalar("Loss/val_minus_train_eval", loss_gap, epoch)
        writer.flush()
        history.append(epoch_result)

        current_val_roc_auc = float(val_metrics["roc_auc"])
        if scheduler is not None:
            scheduler.step(current_val_roc_auc)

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

            report_checkpoint(best_model_path, "val_loss" if tiny else "val_roc_auc",
                              val_loss if tiny else current_val_roc_auc)
        if not reset_patience and early_stopping_active:
            epochs_without_improvement += 1

        pd.DataFrame(history).to_csv(history_path, index=False)

        if epochs_without_improvement >= config.early_stopping_patience:
            report_early_stopping("val_loss" if tiny else "val_roc_auc", epoch=epoch,
                                  best=best_val_loss if tiny else best_val_roc_auc)
            break

    writer.close()
    if not best_model_path.is_file():
        raise RuntimeError("Training produced no checkpoint with a valid validation score.")

    if experiment is None:
        test_loader = create_dataloader(labels_df, "test", config)
        evaluate_checkpoint(model, test_loader, device, output_dir)

    print("\nDone.")
    print("Results saved to:", output_dir)


def run_named_five_class(output_dir, experiment=None, dataset=None, config=None, *, pretrained=False, resume=False):
    from src.classification.train_convnext_tiny_5class import run_five_class

    if resume:
        require_run_directory(output_dir)
    else:
        output_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(output_dir.parent / f".{output_dir.name}.lock", timeout=0):
            run_five_class(output_dir, experiment, dataset, config=config, pretrained=pretrained, resume=resume)
    except Timeout as error:
        raise ResumeError(f"Another training process holds the run lock for {output_dir}.") from error


def main() -> None:
    parser = argparse.ArgumentParser(description="Train EyePACS transfer-learning models.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--experiment", choices=tuple(EXPERIMENT_CONFIGS), help="Train a named experiment.")
    mode.add_argument("--resume", type=Path, metavar="RUN_DIR", help="Continue a five-grade run from the latest committed epoch.")
    mode.add_argument("--evaluate-test", type=Path, metavar="RUN_DIR", help="Test a selected experiment run.")
    mode.add_argument("--evaluate-validation", type=Path, metavar="RUN_DIR", help="Evaluate a saved run on validation.")
    checkpoint = parser.add_mutually_exclusive_group()
    checkpoint.add_argument("--use-best-val-ce", action="store_true", help="Evaluate the secondary validation CE checkpoint.")
    checkpoint.add_argument("--use-best-macro-f1", action="store_true", help="Evaluate the named macro F1 checkpoint.")
    checkpoint.add_argument("--use-best-tuned-f2", action="store_true", help="Evaluate the secondary tuned F2 checkpoint.")
    checkpoint.add_argument("--specialist-checkpoint", choices=("f2", "dr01_bce", "recommended"))
    checkpoint.add_argument("--detail-checkpoint", choices=("auc", "ap", "f1", "f2", "bce"))
    parser.add_argument("--detail-stage", choices=("head", "finetune"), help="Evaluate a stage-specific Detail checkpoint.")
    parser.add_argument("--export-predictions", type=Path, help="Export standalone Detail validation predictions to CSV.")
    parser.add_argument("--detail-augmentation-json", type=Path, help="Override the standalone Detail augmentation settings.")
    parser.add_argument("--detail-augmentation-profile", choices=("legacy", "extended"), help="Select the Detail augmentation profile.")
    parser.add_argument("--save-attention", action="store_true", help="Save per-image Dual patch attention during evaluation.")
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
    parser.add_argument("--local-loss-weight", type=float, help="Override the Dual local auxiliary CE weight.")
    parser.add_argument("--specialist-pos-weight", type=float, help="Override the specialist's train-derived DR1 weight.")
    parser.add_argument("--run-id", help="Assign a unique ID to a named experiment.")
    parser.add_argument("--dry-run", action="store_true", help="Print the resolved settings without training.")
    args = parser.parse_args()
    positive = ("batch_size", "num_epochs", "backbone_lr", "classifier_learning_rate", "early_stopping_patience",
                "specialist_pos_weight")
    lens_only = ("ordinal_loss_weight", "dr01_loss_weight")
    nonnegative = (
        "weight_decay", "classifier_dropout", "early_stopping_min_delta", "min_specificity", "local_loss_weight", *lens_only,
    )
    overrides = {name: getattr(args, name) for name in (*positive, *nonnegative) if getattr(args, name) is not None}

    if args.evaluate_test is not None or args.evaluate_validation is not None:
        if (overrides or args.preprocessed or args.dataset or args.no_clahe or args.preprocessing
                or args.random_init or args.run_id or args.dry_run or args.checkpoint_monitor or args.detail_augmentation_json
                or args.detail_augmentation_profile):
            parser.error("Saved-run evaluation uses the settings recorded by the run")
        evaluate_saved_run(resolve_result_path(args.evaluate_test or args.evaluate_validation), use_best_val_ce=args.use_best_val_ce,
                           use_best_macro_f1=args.use_best_macro_f1, use_best_tuned_f2=args.use_best_tuned_f2,
                           split="test" if args.evaluate_test else "val",
                           save_attention=args.save_attention, specialist_checkpoint=args.specialist_checkpoint,
                           detail_checkpoint=args.detail_checkpoint, predictions_file=args.export_predictions,
                           detail_stage=args.detail_stage)
        return
    if (args.use_best_val_ce or args.use_best_macro_f1 or args.use_best_tuned_f2 or args.save_attention or args.specialist_checkpoint
            or args.detail_checkpoint or args.detail_stage or args.export_predictions):
        parser.error("Checkpoint and attention options require saved-run evaluation")
    if args.resume is not None:
        if (overrides or args.preprocessed or args.dataset or args.no_clahe or args.preprocessing
                or args.random_init or args.run_id or args.dry_run or args.checkpoint_monitor or args.detail_augmentation_json
                or args.detail_augmentation_profile):
            parser.error("Resume uses the settings recorded by the run")
        try:
            directory = resolve_result_path(args.resume)
            if directory.parent.name == "segments" and (directory.parent.parent / "resume_provenance.json").is_file():
                directory = directory.parent.parent
            run_named_five_class(directory, resume=True)
        except ResumeError as error:
            parser.error(str(error))
        return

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
    multitask = config.model_name == DETAIL_MULTITASK_1024
    lens = config.training_mode == "from_scratch" or config.model_name in (DETAIL_FINETUNE, DETAIL_FINETUNE_1024) or multitask
    specialist = config.model_name == SPECIALIST_MODEL
    detail = config.model_name in DETAIL_EXPERIMENTS
    detail_finetune = config.model_name in (DETAIL_FINETUNE, DETAIL_FINETUNE_1024)
    if multitask and (args.random_init or args.classifier_dropout is not None or any(name in overrides for name in lens_only)):
        parser.error("Multitask preserves the source DR01 head and uses the two preset BCE losses.")
    if detail_finetune and args.random_init:
        parser.error("Use lens_detail_dr01 for random initialization.")
    if (args.detail_augmentation_json or args.detail_augmentation_profile) and not detail:
        parser.error("Detail augmentation options require a standalone Detail preset")
    if detail and (any(name in overrides for name in lens_only)
                   or (args.classifier_learning_rate is not None and config.model_name != DETAIL_FINETUNE_1024)):
        parser.error("Standalone Detail uses a single learning rate and its own BCE only")
    if args.specialist_pos_weight is not None and not specialist:
        parser.error("--specialist-pos-weight requires the DR01 specialist")
    if specialist and (args.checkpoint_monitor or args.classifier_learning_rate is not None):
        parser.error("The specialist uses DR01 AUC selection and a single optimizer parameter group")
    if not lens and any(name in overrides for name in lens_only):
        parser.error("Auxiliary loss weights require a LENS experiment")
    if not five_class and (args.checkpoint_monitor or (args.min_specificity is not None and not detail)):
        parser.error("--checkpoint-monitor and --min-specificity require a named five-grade experiment")
    if args.checkpoint_monitor:
        overrides["checkpoint_monitor"] = F2_MONITOR if args.checkpoint_monitor == "f2" else BCE_MONITOR
    uses_f2 = overrides.get("checkpoint_monitor", config.checkpoint_monitor) == F2_MONITOR or specialist
    if args.min_specificity is not None and (not (uses_f2 or detail) or args.min_specificity > 1):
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
    grouped = (timm or config.model_name in {"convnext_tiny", "efficientnet_b3", DETAIL_FINETUNE_1024, DETAIL_MULTITASK_1024}
               or config.training_mode == "convnext_partial_finetune")
    if backbone_lr is not None:
        overrides["backbone_last_stage_learning_rate" if grouped else "learning_rate"] = backbone_lr
    if not grouped and args.classifier_learning_rate is not None:
        overrides["split_learning_rates"] = True

    if args.preprocessed and config.model_name not in LENS_GENERATION_MODELS:
        config = with_preprocessed_input(config)
    config = replace(config, **overrides)
    max_batch = MAX_SPECIALIST_BATCH_SIZE if specialist or detail else MAX_LENS_BATCH_SIZE
    if lens and config.batch_size > max_batch:
        parser.error(f"LENS physical batch size cannot exceed {max_batch}")
    if config.effective_batch_size and config.effective_batch_size % config.batch_size:
        parser.error(f"--batch-size must divide the effective batch size ({config.effective_batch_size})")
    dataset = args.dataset or ("clean_dataset" if timm or lens else "original" if five_class else None)
    fixed_ablation = args.experiment in LENS_V1_AUGMENTATION_ABLATIONS
    if fixed_ablation and (dataset != "clean_dataset" or config != FIVE_CLASS_CONFIGS[args.experiment]):
        parser.error("The LensNet V1 augmentation ablation uses the fixed clean_dataset preset.")
    if config.model_name in LENS_GENERATION_MODELS and (
        dataset != "clean_dataset" or config.preprocessing != "crop_clahe_resize" or config.num_epochs > 120
        or config.checkpoint_monitor != FIVE_CLASS_CONFIGS[args.experiment].checkpoint_monitor
        or config.ordinal_loss_weight or config.dr01_loss_weight or config.split_learning_rates
    ):
        parser.error("The LensNet generation presets use clean_dataset, CLAHE and Macro F1, up to 120 epochs")
    if (detail or multitask) and (dataset != "clean_dataset" or config.preprocessing != "crop_clahe_resize"):
        parser.error("Standalone Detail requires clean_dataset and its matching CLAHE cache")
    augmentation = None
    if detail:
        try:
            profile = args.detail_augmentation_profile or ("extended" if config.model_name == DETAIL_FINETUNE_1024 else "legacy")
            augmentation = DETAIL_1024_AUGMENTATION if profile == "extended" else DetailAugmentation()
            if args.detail_augmentation_json:
                values = json.loads(args.detail_augmentation_json.read_text(encoding="utf-8"))
                augmentation = replace(augmentation, **values)
        except (OSError, ValueError, TypeError) as error:
            parser.error(str(error))
    dual = config.model_name == DUAL_MODEL
    if specialist and (
        dataset != "clean_dataset" or config.preprocessing != "crop_clahe_resize"
        or config.ordinal_loss_weight or config.dr01_loss_weight or args.random_init
    ):
        parser.error("The specialist requires clean_dataset, CLAHE, the frozen global checkpoint and its own BCE only")
    if args.local_loss_weight is not None and not dual:
        parser.error("--local-loss-weight requires a LENS-Dual experiment")
    if dual and (dataset != "clean_dataset" or config.preprocessing != "crop_clahe_resize" or not uses_f2
                 or config.ordinal_loss_weight or config.dr01_loss_weight):
        parser.error("LENS-Dual requires clean_dataset, CLAHE, F2 selection and disabled ordinal/DR0/DR1 losses")
    if config.kd_teacher_run is not None and (
        dataset != "clean_dataset" or config.preprocessing != "crop_clahe_resize"
        or not (uses_f2 or args.experiment in LENS_GENERATION_KD_EXPERIMENTS)
        or config.dr01_loss_weight
    ):
        parser.error("LENS KD requires clean_dataset, crop_clahe_resize, the preset monitor and disabled DR0/DR1 loss")
    pretrained = detail_finetune or multitask or not (args.random_init or lens)
    method = training_method(
        pretrained=pretrained, teacher=config.kd_teacher_run is not None, hierarchy=specialist or multitask,
        task_checkpoint=detail_finetune or multitask, frozen_source=specialist or multitask,
    )
    experiment = args.experiment or RUN_NAME
    output_dir = result_run_directory(method, config.model_name, experiment, args.run_id)
    if args.dry_run:
        print(json.dumps({"experiment": args.experiment, "dataset": dataset, "five_class": five_class,
                          "pretrained": pretrained, "training": asdict(config),
                          "method": method, "output_dir": str(output_dir),
                          **({"augmentation_ablation": ablation_factors(args.experiment)} if fixed_ablation else {}),
                          **({"architecture": generation_architecture(config.model_name)}
                             if config.model_name in LENS_GENERATION_MODELS else {}),
                          **({"snapshot_epochs": LENS_V2_KD_SNAPSHOT_EPOCHS}
                             if args.experiment in LENS_GENERATION_KD_EXPERIMENTS else {}),
                          **({"augmentation": asdict(augmentation)} if detail else {}),
                          **({"augmentation": asdict(DETAIL_1024_AUGMENTATION),
                              "severity_head": [256, 64, 1], "severity_weight": .5,
                              "accumulation": 32 // config.batch_size} if multitask else {})}, indent=2))
        return

    if args.experiment is None:
        run_training(config, output_dir, pretrained=pretrained)
        return
    if multitask:
        from src.classification.train_detail_multitask import run_detail_multitask

        run_detail_multitask(output_dir, config)
    elif detail:
        from src.classification.train_detail_dr01 import run_detail_dr01

        run_detail_dr01(output_dir, config, augmentation)
    elif five_class:
        run_named_five_class(output_dir, args.experiment, dataset, config, pretrained=pretrained)
    else:
        run_training(config, output_dir, args.experiment, dataset, pretrained=pretrained)
