from pathlib import Path
import random

import numpy as np
import cv2
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.classification.dataset import EyePACSDataset
from src.classification.distillation import GradeDistillationLoss
from src.eyepacs_paths import PREPROCESSED_ROOT
from src.classification.numerical_checks import BatchChecks
from src.classification.architectures import TIMM_MODELS, create_model
from src.classification.transfer_learning_model import (
    configure_convnext_classifier_dropout,
    configure_convnext_partial_finetuning,
    efficientnet_b3_finetunable_features,
    set_convnext_trainable_features,
    set_efficientnet_b3_trainable_features,
)

from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from src.classification.presets import (
    EFFICIENTNET_EXPERIMENT,
    EVALUATION_THRESHOLD,
    IMAGES_DIR,
    TINY_LAST_STAGE,
    TINY_PARTIAL,
    TRAIN_EVAL_SIZE,
)
from src.classification.training_config import PREPROCESSED_VARIANTS, TrainingConfig


def train_eval_sample(labels_df: pd.DataFrame, seed: int) -> pd.DataFrame:
    train_rows = labels_df.loc[labels_df["split"] == "train"]
    sample, _ = train_test_split(train_rows, train_size=TRAIN_EVAL_SIZE, random_state=seed,
                                 stratify=train_rows["level"])
    return sample.assign(split="train_eval")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def configure_png_worker(worker_id: int) -> None:
    # Each worker handles a separate image. Avoid nested OpenCV thread pools.
    cv2.setNumThreads(1)


def prepared_image_directory(config: TrainingConfig) -> Path | None:
    if not config.preprocessed:
        return None
    if config.image_size != 512 or config.preprocessing not in PREPROCESSED_VARIANTS:
        raise ValueError("Preprocessed PNGs support crop_resize and crop_clahe_resize at 512 pixels")
    directory = PREPROCESSED_ROOT / f"{config.preprocessing}_{config.image_size}"
    if not directory.is_dir():
        raise FileNotFoundError(f"Prepare the EyePACS PNGs first: {directory}")
    return directory


def create_dataloader(
    labels_df: pd.DataFrame,
    split: str,
    config: TrainingConfig,
    images_dir: Path = IMAGES_DIR,
    include_names: bool = False,
    use_grade_labels: bool = False,
) -> DataLoader:
    is_training = split == "train"
    dataset = EyePACSDataset(
        labels_df=labels_df.loc[labels_df["split"] == split],
        images_dir=images_dir,
        preprocessing=config.preprocessing,
        image_size=config.image_size,
        use_augmentations=is_training,
        include_names=include_names,
        use_grade_labels=use_grade_labels,
        preprocessed_dir=prepared_image_directory(config),
    )
    # Keep data order and worker seeds independent of stochastic depth in the model.
    generator = None
    if config.dataloader_seed is not None:
        generator = torch.Generator().manual_seed(config.dataloader_seed)

    print(f"{split.capitalize()} samples:", len(dataset))
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=is_training,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        generator=generator,
        worker_init_fn=configure_png_worker if config.preprocessed else None,
        prefetch_factor=config.prefetch_factor if config.num_workers else None,
        persistent_workers=config.persistent_workers and config.num_workers > 0 and is_training,
    )


def count_parameters(model: nn.Module) -> tuple[int, int]:
    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )
    return total_parameters, trainable_parameters


def configure_training_mode(model: nn.Module, config: TrainingConfig) -> nn.Module:
    if config.model_name in TIMM_MODELS:
        if config.training_mode not in {"full_finetune", "head_only"}:
            raise ValueError(f"Unsupported fine-tuning mode: {config.training_mode}")
        full = config.training_mode == "full_finetune"
        model.requires_grad_(full).train(full)
        model.get_classifier().requires_grad_(True).train()
        return model
    if config.training_mode == TINY_PARTIAL:
        if config.model_name != "convnext_tiny":
            raise ValueError("convnext_tiny_partial requires ConvNeXt-Tiny.")
        set_convnext_trainable_features(model, TINY_LAST_STAGE)
        return configure_convnext_classifier_dropout(model, dropout=config.classifier_dropout)

    if config.model_name == "efficientnet_b3" and config.training_mode in {
        EFFICIENTNET_EXPERIMENT, "full_finetune",
    }:
        if config.classifier_dropout is not None:
            model.classifier[0].p = config.classifier_dropout
        if config.training_mode == EFFICIENTNET_EXPERIMENT:
            set_efficientnet_b3_trainable_features(model, finetune_backbone=False)
        else:
            model.requires_grad_(True)
        return model

    if config.training_mode == "convnext_partial_finetune":
        if config.model_name != "convnext_large":
            raise ValueError(
                "TRAINING_MODE='convnext_partial_finetune' requires "
                "MODEL_NAME='convnext_large'."
            )
        return configure_convnext_partial_finetuning(model)

    if config.training_mode in {"full_finetune", "gradual_unfreeze"}:
        if config.model_name.startswith("convnext_") and config.classifier_dropout is not None:
            model = configure_convnext_classifier_dropout(
                model,
                dropout=config.classifier_dropout,
            )
        return model

    raise ValueError(
        f"Unknown training mode: {config.training_mode}. "
        "Available modes: full_finetune, convnext_partial_finetune, gradual_unfreeze, "
        f"{EFFICIENTNET_EXPERIMENT}"
    )


def create_optimizer(model: nn.Module, config: TrainingConfig) -> torch.optim.Optimizer:
    if config.model_name in TIMM_MODELS:
        classifier = list(model.get_classifier().parameters())
        head_ids = {id(p) for p in classifier}
        backbone = [p for p in model.parameters() if id(p) not in head_ids]
        return torch.optim.AdamW([
            {"params": classifier, "lr": config.classifier_learning_rate},
            {"params": backbone, "lr": config.backbone_last_stage_learning_rate},
        ], weight_decay=config.weight_decay)
    if config.model_name in {"efficientnet_b3", "convnext_tiny"}:
        backbone_parameters = model.features.parameters()
        if config.training_mode == TINY_PARTIAL:
            backbone_parameters = model.features[TINY_LAST_STAGE].parameters()
        elif config.training_mode == EFFICIENTNET_EXPERIMENT:
            backbone_parameters = [
                parameter
                for block in efficientnet_b3_finetunable_features(model)
                for parameter in block.parameters()
            ]
        return torch.optim.AdamW(
            [
                {"params": model.classifier.parameters(), "lr": config.classifier_learning_rate},
                {"params": backbone_parameters, "lr": config.backbone_last_stage_learning_rate},
            ],
            weight_decay=config.weight_decay,
        )

    if config.training_mode == "convnext_partial_finetune":
        classifier_parameters = [
            parameter
            for parameter in model.classifier.parameters()
            if parameter.requires_grad
        ]
        last_stage_parameters = [
            parameter
            for parameter in model.features[-1].parameters()
            if parameter.requires_grad
        ]

        return torch.optim.AdamW(
            [
                {
                    "params": classifier_parameters,
                    "lr": config.classifier_learning_rate,
                },
                {
                    "params": last_stage_parameters,
                    "lr": config.backbone_last_stage_learning_rate,
                },
            ],
            weight_decay=config.weight_decay,
        )

    if config.split_learning_rates:
        classifier = model.head if config.model_name == "swin_v2_tiny" else model.classifier
        classifier_parameters = list(classifier.parameters())
        classifier_ids = {id(parameter) for parameter in classifier_parameters}
        return torch.optim.AdamW([
            {"params": classifier_parameters, "lr": config.classifier_learning_rate},
            {"params": [p for p in model.parameters() if id(p) not in classifier_ids], "lr": config.learning_rate},
        ], weight_decay=config.weight_decay)

    return torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )


def calculate_binary_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = EVALUATION_THRESHOLD,
) -> dict[str, float]:
    predictions = (probabilities >= threshold).astype(int)

    if len(np.unique(labels)) < 2:
        roc_auc = float("nan")
        pr_auc = float("nan")
    else:
        roc_auc = roc_auc_score(labels, probabilities)
        pr_auc = average_precision_score(labels, probabilities)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    metrics = {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "precision": precision_score(labels, predictions, zero_division=0),
        "recall": recall_score(labels, predictions, zero_division=0),
        "specificity": specificity,
        "f1": f1_score(labels, predictions, zero_division=0),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    return metrics


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    diagnostic_log: Path | None = None,
    epoch: int | None = None,
    amp_dtype: torch.dtype | None = None,
    accumulation_steps: int = 1,
) -> float | dict[str, float]:
    total_loss = 0.0
    total_samples = 0
    group_samples = 0
    nominal_batch = train_loader.batch_size * accumulation_steps if accumulation_steps > 1 else None
    distilling = isinstance(criterion, GradeDistillationLoss)
    component_sums = (
        torch.zeros(len(criterion.component_names), device=device, dtype=torch.float64) if distilling else None
    )

    progress_bar = tqdm(train_loader, desc="Training", leave=False)

    for batch_index, batch in enumerate(progress_bar, 1):
        images, labels = batch[:2]
        checks = None
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if diagnostic_log is not None:
            checks = BatchChecks(diagnostic_log, "train", epoch, batch_index, batch[2])
            if batch_index == 1:
                checks.state("before_forward.parameters", model.named_parameters())
                checks.batch_norm(model, "before_forward")
            checks.tensor("input.images", images, per_image=True)
            checks.tensor("input.labels", labels, per_image=True)

        if (batch_index - 1) % accumulation_steps == 0:
            optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda", dtype=amp_dtype):
            # Release the teacher's transient activations before building the student graph.
            if distilling:
                soft_targets = criterion.teacher_logits(images)
            logits = model(images).squeeze(1)
            if checks:
                checks.batch_norm(model)
                checks.tensor("forward.logits", logits, per_image=True)
            if isinstance(criterion, nn.CrossEntropyLoss):
                # Keep the CE log-softmax in FP32 even when the head returns BF16.
                logits = logits.float()
            if distilling:
                loss, *components = criterion(logits, labels, soft_targets)
                component_sums.add_(torch.stack([value.detach() for value in components]), alpha=images.size(0))
            else:
                loss = criterion(logits, labels)
            if checks:
                checks.tensor("forward.loss", loss)

        batch_size = images.size(0)
        group_samples += batch_size
        scaler.scale(loss * (batch_size / nominal_batch) if nominal_batch else loss).backward()
        if batch_index % accumulation_steps == 0 or batch_index == len(train_loader):
            if checks:
                scaler.unscale_(optimizer)
            if nominal_batch and group_samples != nominal_batch:
                for param in model.parameters():
                    if param.grad is not None:
                        param.grad.mul_(nominal_batch / group_samples)
            if checks:
                # GradScaler skips the step and lowers the scale on a backward overflow.
                checks.state("backward.gradients", ((k, p.grad) for k, p in model.named_parameters()),
                             fatal=not scaler.is_enabled(), scale=scaler.get_scale())
            scaler.step(optimizer)
            scaler.update()
            if checks:
                checks.state("optimizer.parameters", model.named_parameters())
            group_samples = 0

        total_loss += loss.item() * batch_size
        total_samples += batch_size
        progress_bar.set_postfix(train_loss=f"{total_loss / total_samples:.4f}")

    mean_loss = total_loss / total_samples
    if distilling:
        means = (component_sums / total_samples).tolist()
        return {**dict(zip(criterion.component_names, means, strict=True)), "train_total_loss": mean_loss}
    return mean_loss


def evaluate(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    diagnostic_log: Path | None = None,
    epoch: int | None = None,
    phase: str = "val",
    use_amp: bool = True,
    amp_dtype: torch.dtype | None = None,
) -> tuple[float, dict[str, float]]:
    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_labels = []
    all_probabilities = []

    with torch.no_grad():
        for batch_index, batch in enumerate(data_loader, 1):
            images, labels = batch[:2]
            checks = None
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if diagnostic_log is not None:
                checks = BatchChecks(diagnostic_log, phase, epoch, batch_index, batch[2])
                if batch_index == 1:
                    checks.state("before_forward.parameters", model.named_parameters())
                    checks.batch_norm(model, "before_forward")
                checks.tensor("input.images", images, per_image=True)
                checks.tensor("input.labels", labels, per_image=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda", dtype=amp_dtype):
                logits = model(images).squeeze(1)
                if checks:
                    checks.tensor("forward.logits", logits, per_image=True)
                loss = criterion(logits, labels)
                if checks:
                    checks.tensor("forward.loss", loss)

            # Avoid extra ranking ties when AMP produces half-precision logits.
            probabilities = torch.sigmoid(logits.float())

            batch_size = images.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            all_labels.append(labels.detach().cpu().numpy())
            all_probabilities.append(probabilities.detach().cpu().numpy())

    labels_np = np.concatenate(all_labels)
    probabilities_np = np.concatenate(all_probabilities)

    metrics = calculate_binary_metrics(labels_np, probabilities_np)
    average_loss = total_loss / total_samples

    return average_loss, metrics


def print_metrics(prefix: str, loss: float, metrics: dict[str, float]) -> None:
    print(
        f"{prefix} loss: {loss:.4f} | "
        f"roc_auc: {metrics['roc_auc']:.4f} | "
        f"pr_auc: {metrics['pr_auc']:.4f} | "
        f"balanced_acc: {metrics['balanced_accuracy']:.4f} | "
        f"precision: {metrics['precision']:.4f} | "
        f"recall: {metrics['recall']:.4f} | "
        f"specificity: {metrics['specificity']:.4f} | "
        f"f1: {metrics['f1']:.4f}"
    )
