from itertools import islice
from pathlib import Path
import random

import numpy as np
import cv2
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.classification.binary_operating_points import f2_from_counts, optimize_binary_threshold
from src.classification.class_balanced_sampler import BalancedSamplingWindow, ClassBalancedSampler
from src.classification.fundus_augmentation import HeavyFundusAugmentation
from src.classification.training_progress import TrainingProgress
from src.classification.dataset import EyePACSDataset
from src.classification.detail_data import DetailAugmentation, DetailEyePACSDataset, transfer_detail_inputs
from src.classification.detail_dr01 import DETAIL_EXPERIMENTS, DETAIL_FINETUNE_1024, DetailDR01Loss
from src.classification.distillation import CachedGradeDistillationLoss, GradeDistillationLoss
from src.classification.dr01_specialist import DR01SpecialistLoss, SPECIALIST_MODEL
from src.classification.dual_data import (
    DualEyePACSDataset, SpecialistEyePACSDataset, detail_cache, specialist_normalization, transfer_specialist_inputs,
)
from src.classification.dual_loss import DualGradeLoss
from src.classification.lens_losses import GroupedDR2PlusLoss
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
    frozen_val_logits: dict[str, torch.Tensor] | None = None,
    detail_augmentation: DetailAugmentation | None = None,
    balance_classes: bool = False,
    heavy_augmentation: HeavyFundusAugmentation | None = None,
    detail_all_grades: bool = False,
) -> DataLoader:
    is_training = split == "train"
    rows = labels_df.loc[labels_df["split"] == split]
    detail = detail_all_grades or config.model_name in DETAIL_EXPERIMENTS
    prepared = None if detail else prepared_image_directory(config)
    dataset_class, options = EyePACSDataset, {}
    if frozen_val_logits is not None and (
        split != "val" or config.model_name != SPECIALIST_MODEL or config.lens_detail_size is None
    ):
        raise ValueError("Frozen logits are only supported on specialist validation.")
    if detail:
        expected_size = 1024 if detail_all_grades or config.model_name == DETAIL_FINETUNE_1024 else 768
        if config.image_size != expected_size or not config.preprocessed or config.preprocessing != "crop_clahe_resize":
            raise ValueError(f"{config.model_name} requires the CLAHE cache at {expected_size} pixels.")
        dataset_class, options = DetailEyePACSDataset, {"augmentation": detail_augmentation}
        if detail_all_grades:
            options["all_grades"] = True
    elif config.lens_detail_size is not None:
        if prepared is None or config.preprocessing != "crop_clahe_resize" or not use_grade_labels:
            raise ValueError("Dual inputs require the CLAHE cache and grade labels.")
        if split != "test":
            missing = set(rows.image) - {path.stem for path in detail_cache(config.lens_detail_size).glob("*.png")}
            if missing:
                raise FileNotFoundError(f"{len(missing)} detail inputs are missing for {split}. Run preprocess_lens_dual_images.py.")
        dataset_class, options = DualEyePACSDataset, {"detail_size": config.lens_detail_size}
        if config.model_name == SPECIALIST_MODEL:
            dataset_class = SpecialistEyePACSDataset
            options["frozen_logits"] = frozen_val_logits
    if is_training and heavy_augmentation is not None:
        if dataset_class is not EyePACSDataset or config.image_size != 512:
            raise ValueError("Heavy fundus augmentation requires a single 512-pixel image.")
        options["heavy_augmentation"] = heavy_augmentation
    dataset = dataset_class(
        labels_df=rows,
        images_dir=images_dir,
        preprocessing=config.preprocessing,
        image_size=config.image_size,
        use_augmentations=is_training,
        include_names=include_names,
        use_grade_labels=use_grade_labels,
        preprocessed_dir=prepared,
        **options,
    )
    # Keep data order and worker seeds independent of stochastic depth in the model.
    generator = None
    if config.dataloader_seed is not None:
        generator = torch.Generator().manual_seed(config.dataloader_seed)
    sampler = None
    if is_training and balance_classes:
        sampler = BalancedSamplingWindow(ClassBalancedSampler(rows.level, config.random_seed), len(dataset))

    print(f"{split.capitalize()} samples:", len(dataset))
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=is_training and sampler is None,
        sampler=sampler,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        generator=generator,
        worker_init_fn=configure_png_worker if config.preprocessed else None,
        prefetch_factor=config.prefetch_factor if config.num_workers else None,
        persistent_workers=config.persistent_workers and config.num_workers > 0 and (
            is_training or detail or config.lens_detail_size is not None
        ),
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
        (p for p in model.parameters() if p.requires_grad) if config.model_name == SPECIALIST_MODEL else model.parameters(),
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


def binary_validation_metrics(labels, probabilities, min_specificity):
    """Fixed-threshold metrics and the shared validation-only F2 operating point."""
    metrics = calculate_binary_metrics(labels, probabilities)
    metrics["f2"] = float(f2_from_counts(metrics["tp"], metrics["fp"], metrics["fn"]))
    tuned = optimize_binary_threshold(labels, probabilities, min_specificity=min_specificity)
    return {**metrics, **{f"tuned_{key}": score for key, score in tuned.items()}}


def _weighted_batches(loader, steps, class_weights):
    iterator = iter(loader)
    while group := list(islice(iterator, steps)):
        masses = [class_weights[batch[1]].sum().item() for batch in group]
        samples = sum(len(batch[1]) for batch in group)
        total_mass = sum(masses)
        for batch, mass in zip(group, masses, strict=True):
            yield batch, mass, mass * samples / (total_mass * len(batch[1]))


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
    max_grad_norm: float | None = None,
    positive_min_grade: int | None = None,
) -> float | dict[str, float]:
    total_loss = 0.0
    total_samples = 0
    group_samples = 0
    nominal_batch = train_loader.batch_size * accumulation_steps if accumulation_steps > 1 else None
    dual = isinstance(criterion, DualGradeLoss)
    detail = isinstance(criterion, DetailDR01Loss)
    component_loss = detail or isinstance(criterion, GroupedDR2PlusLoss)
    detail_inputs = detail or isinstance(train_loader.dataset, DetailEyePACSDataset)
    specialist = isinstance(criterion, DR01SpecialistLoss) and not detail
    normalization = specialist_normalization(train_loader, device) if specialist else None
    if detail_inputs:
        normalization = (train_loader.dataset.mean.to(device), train_loader.dataset.std.to(device))
    teacher = criterion.distillation if dual else criterion if isinstance(criterion, GradeDistillationLoss) else None
    component_names = criterion.component_names if component_loss or dual or teacher is not None else ()
    component_sums = (
        torch.zeros(len(component_names), device=device, dtype=torch.float64) if component_names else None
    )
    weight_sum = 0.0

    batches = _weighted_batches(train_loader, accumulation_steps, criterion.class_weights.cpu()) if dual else (
        (batch, None, None) for batch in train_loader
    )
    progress = TrainingProgress(len(train_loader))
    for batch_index, (batch, local_mass, local_scale) in enumerate(progress.track(batches), 1):
        images, labels = batch[:2]
        checks = None
        if detail_inputs:
            images = transfer_detail_inputs(images, device, *normalization)
            global_images = images[0]
        elif specialist:
            images = transfer_specialist_inputs(images, device, normalization)
            global_images = images[0]
        elif dual:
            images = tuple(value.to(device, non_blocking=True) for value in images)
            global_images = images[0]
        else:
            global_images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if positive_min_grade is not None:
            labels = labels.ge(positive_min_grade).float()
        if diagnostic_log is not None:
            checks = BatchChecks(diagnostic_log, "train", epoch, batch_index, batch[2])
            if batch_index == 1:
                checks.state("before_forward.parameters", model.named_parameters())
                checks.batch_norm(model, "before_forward")
            checks.tensor("input.images", global_images, per_image=True)
            checks.tensor("input.labels", labels, per_image=True)

        if (batch_index - 1) % accumulation_steps == 0:
            optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda", dtype=amp_dtype):
            # Release the teacher's transient activations before building the student graph.
            if isinstance(teacher, CachedGradeDistillationLoss):
                soft_targets = teacher.cached_logits(batch[2], batch[1])
            else:
                soft_targets = teacher.teacher_logits(global_images) if teacher is not None else None
            heads = model.forward_heads(*images) if dual else None
            if detail_inputs:
                logits = model(*images).squeeze(1)
            elif specialist:
                logits = model.training_margin(*images)
            else:
                logits = heads.final if dual else model(global_images).squeeze(1)
            if checks:
                checks.batch_norm(model)
                checks.tensor("forward.logits", logits, per_image=True)
            if isinstance(criterion, nn.CrossEntropyLoss):
                # Keep the CE log-softmax in FP32 even when the head returns BF16.
                logits = logits.float()
            if dual:
                loss, *components = criterion(logits, heads.local_logits, labels, soft_targets)
                scaled_loss = loss + criterion.local_weight * (local_scale - 1) * components[-1]
                weight_sum += local_mass
            elif component_loss:
                loss, components = criterion(logits, labels)
            elif teacher is not None:
                loss, *components = criterion(logits, labels, soft_targets)
            else:
                loss = criterion(logits, labels.float() if specialist else labels)
            if checks:
                checks.tensor("forward.loss", loss)

        batch_size = global_images.size(0)
        if component_names:
            values = torch.stack([value.detach() for value in components]).double()
            if dual:
                component_sums[:-1].add_(values[:-1], alpha=batch_size)
                component_sums[-1].add_(values[-1], alpha=local_mass)
            else:
                component_sums.add_(values, alpha=batch_size)
        group_samples += batch_size
        backward_loss = scaled_loss if dual else loss
        scaler.scale(backward_loss * (batch_size / nominal_batch) if nominal_batch else backward_loss).backward()
        if batch_index % accumulation_steps == 0 or batch_index == len(train_loader):
            if checks or max_grad_norm is not None:
                scaler.unscale_(optimizer)
            if nominal_batch and group_samples != nominal_batch:
                for param in model.parameters():
                    if param.grad is not None:
                        param.grad.mul_(nominal_batch / group_samples)
            if max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True)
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
        progress.update(total_loss / total_samples)

    mean_loss = total_loss / total_samples
    if component_names:
        means = (component_sums / total_samples).tolist()
        if dual:
            means[-1] *= total_samples / weight_sum
        scores = dict(zip(component_names, means, strict=True))
        scores["train_total_loss"] = criterion.total_from_means(scores) if dual else mean_loss
        return scores
    return mean_loss


def predict_binary(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    diagnostic_log: Path | None = None,
    epoch: int | None = None,
    phase: str = "val",
    use_amp: bool = True,
    amp_dtype: torch.dtype | None = None,
    positive_min_grade: int | None = None,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return BCE, the original loader labels and the positive-class probabilities."""
    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_labels = []
    all_probabilities = []
    detail = isinstance(data_loader.dataset, DetailEyePACSDataset)
    if detail:
        mean, std = data_loader.dataset.mean.to(device), data_loader.dataset.std.to(device)

    with torch.no_grad():
        for batch_index, batch in enumerate(data_loader, 1):
            images, labels = batch[:2]
            checks = None
            inputs = transfer_detail_inputs(images, device, mean, std) if detail else (
                images.to(device, non_blocking=True),
            )
            labels = labels.to(device, non_blocking=True)
            targets = labels if positive_min_grade is None else labels.ge(positive_min_grade).float()
            if diagnostic_log is not None:
                checks = BatchChecks(diagnostic_log, phase, epoch, batch_index, batch[2])
                if batch_index == 1:
                    checks.state("before_forward.parameters", model.named_parameters())
                    checks.batch_norm(model, "before_forward")
                checks.tensor("input.images", inputs[0], per_image=True)
                checks.tensor("input.labels", targets, per_image=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda", dtype=amp_dtype):
                logits = model(*inputs).squeeze(1)
                if checks:
                    checks.tensor("forward.logits", logits, per_image=True)
                loss = criterion(logits, targets)
                if checks:
                    checks.tensor("forward.loss", loss)

            # Avoid extra ranking ties when AMP produces half-precision logits.
            probabilities = torch.sigmoid(logits.float())

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

            all_labels.append(labels.detach().cpu().numpy())
            all_probabilities.append(probabilities.detach().cpu().numpy())

    return total_loss / total_samples, np.concatenate(all_labels), np.concatenate(all_probabilities)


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
    min_specificity: float | None = None,
) -> tuple[float, dict[str, float]]:
    average_loss, labels_np, probabilities_np = predict_binary(
        model, data_loader, criterion, device, diagnostic_log, epoch, phase, use_amp, amp_dtype,
    )

    if min_specificity is None:
        metrics = calculate_binary_metrics(labels_np, probabilities_np)
    else:
        metrics = binary_validation_metrics(labels_np, probabilities_np, min_specificity)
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
