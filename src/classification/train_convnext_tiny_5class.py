"""Five-grade training with binary DR validation and checkpoint selection."""
from dataclasses import asdict, replace
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from src.classification.binary_operating_points import binary_operating_metrics, f2_from_counts, optimize_binary_threshold
from src.classification.checkpoint_selection import F2_MONITOR, GRADE_CE_MONITOR, TUNED_THRESHOLD, CheckpointSelection
from src.classification.distillation import GradeDistillationLoss
from src.classification.evaluation import read_dataset, sha256_file, verify_checkpoint
from src.classification.grade_metrics import dr01_metrics, grading_metrics
from src.classification.lens_losses import LENSGradeLoss
from src.classification.lens_net import LENS_VARIANTS, LENSNet
from src.eyepacs_paths import PROJECT_ROOT, DATASET_MANIFESTS, project_path

from src.classification.presets import (
    EVALUATION_THRESHOLD,
    FIVE_CLASS_CONFIGS,
    IMAGES_DIR,
    TINY_CONFIG,
)
from src.classification.architectures import IMAGENET_WEIGHTS, TIMM_MODELS
from src.classification.training_config import MAX_LENS_BATCH_SIZE, TrainingConfig, optimizer_settings, with_preprocessed_input
from src.classification.training import (
    calculate_binary_metrics,
    create_dataloader,
    create_optimizer,
    create_model,
    configure_training_mode,
    set_seed,
    train_one_epoch,
)


GRADES = (0, 1, 2, 3, 4)


def create_grade_model(pretrained: bool = True, dropout: float = TINY_CONFIG.classifier_dropout,
                       model_name: str = "convnext_tiny", *, config: TrainingConfig | None = None) -> nn.Module:
    if model_name in LENS_VARIANTS:
        config = config or FIVE_CLASS_CONFIGS[f"{model_name}_5class"]
        return LENSNet(model_name, kernel_sizes=config.lens_kernel_sizes, expansion_ratio=config.lens_expansion_ratio,
                       nested_fusion=config.lens_nested_fusion, spatial_attention=config.lens_spatial_attention,
                       dropout=config.classifier_dropout, drop_path=config.lens_drop_path)
    if model_name in TIMM_MODELS:
        return create_model(model_name, pretrained, num_classes=len(GRADES), dropout=dropout)
    if model_name != "convnext_tiny":
        raise ValueError(f"Unsupported five-grade model: {model_name}")
    model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
    model.classifier[2] = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(model.classifier[2].in_features, len(GRADES)),
    )
    return model


def load_distillation_teacher(config: TrainingConfig, dataset: str, split_hash: str, device: torch.device
                              ) -> tuple[GradeDistillationLoss, dict]:
    run_dir = project_path(config.kd_teacher_run)
    metadata = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    training = metadata["training"]
    if (
        training["model_name"] not in {"convnext_tiny", "convnextv2_pico"}
        or metadata["target"] != "level"
        or tuple(metadata["classes"]) != GRADES
        or training["image_size"] != config.image_size
        or metadata["data"].get("dataset") != dataset
        or metadata["data"].get("split_sha256") != split_hash
    ):
        raise ValueError("The distillation teacher must use five grades, the same image size and the same dataset split.")
    teacher_config = TrainingConfig(**{
        key: training[key]
        for key in ("model_name", "training_mode", "preprocessing", "image_size", "batch_size", "classifier_dropout")
    })
    checkpoint_path = run_dir / "best_model.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    history = pd.read_csv(run_dir / "history.csv", float_precision="round_trip")
    verify_checkpoint(checkpoint, metadata, teacher_config, history, split_hash, five_class=True)
    teacher = create_grade_model(False, teacher_config.classifier_dropout, teacher_config.model_name)
    teacher.load_state_dict(checkpoint["model_state_dict"], strict=True)
    provenance = {
        "run_id": metadata["run_id"], "model_name": teacher_config.model_name, "epoch": checkpoint["epoch"],
        "preprocessing": teacher_config.preprocessing, "checkpoint_sha256": sha256_file(checkpoint_path),
    }
    criterion = GradeDistillationLoss(teacher, config.kd_temperature, config.kd_weight, config.ordinal_loss_weight)
    return criterion.to(device), provenance


@torch.no_grad()
def evaluate_grades(model, loader, device, split: str = "val", *,
                    amp_dtype: torch.dtype | None = torch.bfloat16,
                    validation_thresholds: dict[int, float] | None = None,
                    min_specificity: float | None = None,
                    decision_threshold: float | None = None) -> dict[str, float | None]:
    if min_specificity is not None and (split != "val" or decision_threshold is not None):
        raise ValueError("Binary threshold fitting is only allowed on validation without a supplied threshold.")
    model.eval()
    ce_sum = bce_sum = 0.0
    grades, predicted_grades, dr_probabilities, dr01_margins = [], [], [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda" and amp_dtype is not None):
            logits = model(images)
        logits = logits.float()
        probs = logits.softmax(dim=1)
        # log[P(DR) / P(no DR)] directly from the five logits.
        dr_logits = torch.logsumexp(logits[:, 1:] - logits[:, :1], dim=1)
        ce_sum += F.cross_entropy(logits, labels, reduction="sum").item()
        bce_sum += F.binary_cross_entropy_with_logits(
            dr_logits, (labels > 0).float(), reduction="sum"
        ).item()
        grades.append(labels.cpu().numpy())
        predicted_grades.append(logits.argmax(dim=1).cpu().numpy())
        dr_probabilities.append(probs[:, 1:].sum(dim=1).cpu().numpy())
        dr01_margins.append((logits[:, 1] - logits[:, 0]).cpu().numpy())

    if not grades:
        raise ValueError(f"The {split} split is empty.")
    targets = np.concatenate(grades)
    predictions = np.concatenate(predicted_grades)
    binary_targets = targets > 0
    dr_scores = np.concatenate(dr_probabilities)
    binary = calculate_binary_metrics(binary_targets, dr_scores)
    binary["f2"] = float(f2_from_counts(binary["tp"], binary["fp"], binary["fn"]))
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, labels=GRADES, zero_division=0,
    )
    matrix = confusion_matrix(targets, predictions, labels=GRADES)
    metrics = {
        f"{split}_5class_ce": ce_sum / len(targets),
        f"{split}_binary_bce": bce_sum / len(targets),
        f"{split}_5class_accuracy": float(accuracy_score(targets, predictions)),
        f"{split}_5class_macro_f1": float(f1.mean()),
        **{f"{split}_binary_{key}": float(value) if isinstance(value, np.floating) else value
           for key, value in binary.items()},
        **grading_metrics(targets, predictions, matrix, split),
        **dr01_metrics(targets, np.concatenate(dr01_margins), split, validation_thresholds),
    }
    if min_specificity is not None or decision_threshold is not None:
        # Float32 summation of probabilities can round just above one.
        bounded_scores = dr_scores.clip(0, 1)
        if min_specificity is not None:
            tuned = optimize_binary_threshold(binary_targets, bounded_scores, min_specificity=min_specificity)
        else:
            tuned = binary_operating_metrics(binary_targets, bounded_scores, decision_threshold)
        metrics.update({f"{split}_binary_tuned_{key}": value for key, value in tuned.items()})
    for grade in GRADES:
        prefix = f"{split}_grade_{grade}"
        metrics.update({
            f"{prefix}_precision": float(precision[grade]),
            f"{prefix}_recall": float(recall[grade]),
            f"{prefix}_f1": float(f1[grade]),
            f"{prefix}_support": int(support[grade]),
        })
        metrics.update({f"{prefix}_pred_{pred}": int(matrix[grade, pred]) for pred in GRADES})
    return metrics


def print_epoch_scores(scores: dict[str, float]) -> None:
    print((
        "Train loss: {training_loss:.4f}\n"
        "Val loss: {val_5class_ce:.4f}\n"
        "Binary val loss: {val_binary_bce:.4f}\n"
        "ROC-AUC: {val_binary_roc_auc:.4f} | PR-AUC: {val_binary_pr_auc:.4f} | "
        "Balanced acc: {val_binary_balanced_accuracy:.4f} | Precision: {val_binary_precision:.4f} | "
        "Recall: {val_binary_recall:.4f} | Specificity: {val_binary_specificity:.4f} | "
        "F1: {val_binary_f1:.4f} | F2: {val_binary_f2:.4f}\n"
        "5-class accuracy: {val_5class_accuracy:.4f} | Macro F1: {val_5class_macro_f1:.4f}\n"
        "TN: {val_binary_tn:.4f} | FP: {val_binary_fp:.4f} | FN: {val_binary_fn:.4f} | TP: {val_binary_tp:.4f}"
    ).format_map({**scores, "training_loss": scores.get(
        "train_total_loss", scores.get("train_loss", scores.get("train_5class_ce")),
    )}), flush=True)
    if "train_kd_loss" in scores:
        components = "Train CE: {train_ce_loss:.4f} | Train KD: {train_kd_loss:.4f}"
        if "train_ordinal_loss" in scores:
            components += " | Train ordinal: {train_ordinal_loss:.4f}"
        print(components.format_map(scores), flush=True)
    if TUNED_THRESHOLD in scores:
        print(("Tuned threshold: {val_binary_tuned_threshold:.8f} | F2: {val_binary_tuned_f2:.4f} | "
               "Recall: {val_binary_tuned_recall:.4f} | Specificity: {val_binary_tuned_specificity:.4f}"
               ).format_map(scores), flush=True)


def grade_amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.float16
    return torch.bfloat16


def warmup_cosine(epoch_index: int, warmup: int, epochs: int) -> float:
    if epoch_index < warmup:
        return (epoch_index + 1) / warmup
    return (1 + math.cos(math.pi * (epoch_index - warmup) / max(1, epochs - warmup))) / 2


def run_five_class(output_dir: Path, experiment: str = "convnext_tiny_5class", dataset: str | None = None,
                   *, no_clahe: bool = False, pretrained: bool = True, preprocessed: bool = False,
                   config: TrainingConfig | None = None) -> None:
    config = config or FIVE_CLASS_CONFIGS[experiment]
    if preprocessed:
        config = with_preprocessed_input(config)
    if no_clahe:
        config = replace(config, preprocessing="crop_resize")
    lens = config.model_name in LENS_VARIANTS
    monitor = config.checkpoint_monitor
    optimize_f2 = monitor == F2_MONITOR
    distilling = config.kd_teacher_run is not None
    auxiliary = bool(config.ordinal_loss_weight or config.dr01_loss_weight)
    if distilling and (config.dr01_loss_weight or not lens or not optimize_f2):
        raise ValueError("This distillation protocol requires LENS, F2 selection and disabled DR0/DR1 loss.")
    min_delta = config.min_delta_f2 if optimize_f2 else config.min_delta_val_loss
    selection = CheckpointSelection(monitor, min_delta, config.early_stopping_patience, config.warmup_epochs)
    if optimize_f2 and not 0 <= config.min_specificity <= 1:
        raise ValueError("Minimum specificity must be in [0, 1].")
    if lens and not 1 <= config.batch_size <= MAX_LENS_BATCH_SIZE:
        raise ValueError(f"LENS physical batch size must be in [1, {MAX_LENS_BATCH_SIZE}].")
    pretrained = pretrained and not lens
    dataset = dataset or ("clean_dataset" if lens or config.model_name in TIMM_MODELS else "original")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = grade_amp_dtype(device)
    if (not lens or config.require_bf16) and (device.type != "cuda" or amp_dtype != torch.bfloat16):
        raise RuntimeError(f"{experiment} requires CUDA with native BF16 support.")
    effective_batch = config.effective_batch_size or config.batch_size
    if effective_batch < config.batch_size or effective_batch % config.batch_size:
        raise ValueError("The physical batch size must divide the effective batch size.")
    accumulation_steps = effective_batch // config.batch_size
    torch.backends.cudnn.benchmark = device.type == "cuda"
    set_seed(config.random_seed)
    source_split = DATASET_MANIFESTS[dataset]
    rows, split_hash = read_dataset(dataset)
    train = create_dataloader(rows, "train", config, use_grade_labels=True)
    val = create_dataloader(rows, "val", config, use_grade_labels=True)

    model = create_grade_model(pretrained, config.classifier_dropout, config.model_name, config=config).to(device)
    if config.model_name in TIMM_MODELS:
        configure_training_mode(model, config)
    optimizer = create_optimizer(model, config)
    groups = optimizer_settings(optimizer)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda epoch: warmup_cosine(epoch, config.warmup_epochs, config.num_epochs),
    ) if lens and config.use_scheduler else None
    criterion = nn.CrossEntropyLoss()
    if distilling:
        criterion, teacher_provenance = load_distillation_teacher(config, dataset, split_hash, device)
    elif auxiliary:
        train_counts = rows.loc[rows["split"].eq("train"), "level"].value_counts().reindex(GRADES, fill_value=0)
        criterion = LENSGradeLoss(config.ordinal_loss_weight, config.dr01_loss_weight,
                                  train_counts.tolist()).to(device)

    training = asdict(config)
    del training["min_delta_roc_auc"]
    if not lens:
        del training["backbone_last_stage_learning_rate"]
        training["learning_rate"] = training["backbone_learning_rate"] = groups["backbone"]["learning_rate"]
    else:
        training["lens_kernel_sizes"] = list(config.lens_kernel_sizes)
    metadata = {
        "experiment": experiment, "run_id": output_dir.name,
        "training": training, "classes": GRADES, "target": "level",
        "pretrained_weights": IMAGENET_WEIGHTS[config.model_name] if pretrained else None,
        "optimizer": "AdamW", "optimizer_param_groups": groups, "loss": type(criterion).__name__,
        "scheduler": "warmup_cosine" if scheduler else None,
        "amp_dtype": str(amp_dtype).removeprefix("torch.") if device.type == "cuda" else "float32",
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "checkpoint_monitor": monitor, "early_stopping_monitor": monitor,
        "min_delta_binary_bce": config.min_delta_val_loss, "binary_threshold": EVALUATION_THRESHOLD,
        "data": {"dataset": dataset, "images_dir": str(IMAGES_DIR), "split_manifest": source_split.name,
                 "source_split": source_split.relative_to(PROJECT_ROOT).as_posix(), "split_sha256": split_hash,
                 "augmentation_splits": ["train"]},
    }
    if optimize_f2:
        metadata.update(min_delta_f2=min_delta, min_specificity=config.min_specificity)
    if distilling:
        metadata.update(distillation_teacher=teacher_provenance, secondary_checkpoint_monitor=GRADE_CE_MONITOR)
    if config.dr01_loss_weight:
        metadata["dr01_class_weights"] = criterion.dr01_class_weights.tolist()
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda" and amp_dtype == torch.float16)
    history = []
    best_grade_ce = math.inf
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Run directory:", output_dir)
    with SummaryWriter(log_dir=output_dir / "tensorboard") as writer:
        for epoch in range(1, config.num_epochs + 1):
            print(f"\nEpoch {epoch}/{config.num_epochs}\nTrainable parameters: {trainable:,}", flush=True)
            model.train()
            if config.training_mode == "head_only":
                configure_training_mode(model, config)
            train_loss = train_one_epoch(model, train, criterion, optimizer, scaler, device,
                                         amp_dtype=amp_dtype, accumulation_steps=accumulation_steps)
            metrics = evaluate_grades(model, val, device, amp_dtype=amp_dtype,
                                      min_specificity=config.min_specificity if optimize_f2 else None)
            if isinstance(train_loss, dict):
                train_scores = {"train_5class_ce": train_loss["train_ce_loss"], **train_loss}
            else:
                train_scores = {"train_loss" if auxiliary else "train_5class_ce": train_loss}
            scores = {**train_scores, **metrics}
            if scheduler is not None:
                scores["learning_rate"] = scheduler.get_last_lr()[0]
            invalid = [name for name, value in scores.items() if value is not None and not np.isfinite(value)]
            if invalid:
                raise FloatingPointError(f"Non-finite metrics at epoch {epoch}: {', '.join(invalid)}")
            for name, value in scores.items():
                if value is not None:
                    writer.add_scalar(name, value, epoch)
            writer.flush()
            history.append({"epoch": epoch, **scores})
            pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
            print_epoch_scores(scores)

            save_checkpoint, should_stop = selection.update(metrics[monitor], epoch)
            checkpoints = {"best_model.pt": monitor} if save_checkpoint else {}
            if distilling and metrics[GRADE_CE_MONITOR] < best_grade_ce:
                best_grade_ce = metrics[GRADE_CE_MONITOR]
                checkpoints["best_val_ce_model.pt"] = GRADE_CE_MONITOR
            if checkpoints:
                checkpoint = {
                    "experiment": metadata["experiment"], "run_id": output_dir.name,
                    "epoch": epoch, "metrics": scores,
                    "model_name": config.model_name, "training_mode": config.training_mode,
                    "preprocessing": config.preprocessing, "image_size": config.image_size,
                    "batch_size": config.batch_size, "split_sha256": split_hash,
                    "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                }
                if optimize_f2:
                    checkpoint["binary_decision_threshold"] = scores[TUNED_THRESHOLD]
                if lens:
                    checkpoint["lens_model_settings"] = {
                        key: value for key, value in training.items() if key.startswith("lens_")
                    }
                if scheduler is not None:
                    checkpoint.update(scheduler_state_dict=scheduler.state_dict(), scaler_state_dict=scaler.state_dict())
                for filename, selected_by in checkpoints.items():
                    score = metrics[selected_by]
                    destination = output_dir / filename
                    tmp = destination.with_suffix(".pt.tmp")
                    torch.save({**checkpoint, "checkpoint_monitor": selected_by, f"best_{selected_by}": score}, tmp)
                    tmp.replace(destination)
                    print(f"Saved best checkpoint ({selected_by}: {score:.4f}): {destination}")
            if scheduler is not None:
                scheduler.step()
            if selection.stale_epochs:
                print(f"Epochs without {monitor} improvement greater than {min_delta:.4f}: "
                      f"{selection.stale_epochs}/{config.early_stopping_patience}")
            if should_stop:
                print(f"Early stopping at epoch {epoch}. Best {monitor}: {selection.best:.4f}", flush=True)
                break
    print("Training completed.", flush=True)
