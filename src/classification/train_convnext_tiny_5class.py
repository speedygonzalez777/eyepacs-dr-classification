"""Five-grade training with binary DR validation and checkpoint selection."""
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from src.classification.evaluation import read_dataset
from src.eyepacs_paths import PROJECT_ROOT, DATASET_MANIFESTS

from src.classification.presets import (
    EVALUATION_THRESHOLD,
    FIVE_CLASS_CONFIGS,
    IMAGES_DIR,
    TINY_CONFIG,
)
from src.classification.architectures import IMAGENET_WEIGHTS, TIMM_MODELS
from src.classification.training_config import TrainingConfig, optimizer_settings, with_preprocessed_input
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
                       model_name: str = "convnext_tiny") -> nn.Module:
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


@torch.no_grad()
def evaluate_grades(model, loader, device, split: str = "val") -> dict[str, float]:
    model.eval()
    ce_sum = bce_sum = 0.0
    grades, predicted_grades, dr_probabilities = [], [], []
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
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

    if not grades:
        raise ValueError(f"The {split} split is empty.")
    targets = np.concatenate(grades)
    predictions = np.concatenate(predicted_grades)
    binary = calculate_binary_metrics(targets > 0, np.concatenate(dr_probabilities))
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, labels=GRADES, zero_division=0,
    )
    metrics = {
        f"{split}_5class_ce": ce_sum / len(targets),
        f"{split}_binary_bce": bce_sum / len(targets),
        f"{split}_5class_accuracy": float(accuracy_score(targets, predictions)),
        f"{split}_5class_macro_f1": float(f1.mean()),
        **{f"{split}_binary_{key}": float(value) if isinstance(value, np.floating) else value
           for key, value in binary.items()},
    }
    if split == "test":
        matrix = confusion_matrix(targets, predictions, labels=GRADES)
        for grade in GRADES:
            prefix = f"test_grade_{grade}"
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
        "Train loss: {train_5class_ce:.4f}\n"
        "Val loss: {val_5class_ce:.4f}\n"
        "Binary val loss: {val_binary_bce:.4f}\n"
        "ROC-AUC: {val_binary_roc_auc:.4f} | PR-AUC: {val_binary_pr_auc:.4f} | "
        "Balanced acc: {val_binary_balanced_accuracy:.4f} | Precision: {val_binary_precision:.4f} | "
        "Recall: {val_binary_recall:.4f} | Specificity: {val_binary_specificity:.4f} | F1: {val_binary_f1:.4f}\n"
        "5-class accuracy: {val_5class_accuracy:.4f} | Macro F1: {val_5class_macro_f1:.4f}\n"
        "TN: {val_binary_tn:.4f} | FP: {val_binary_fp:.4f} | FN: {val_binary_fn:.4f} | TP: {val_binary_tp:.4f}"
    ).format_map(scores), flush=True)


def run_five_class(output_dir: Path, experiment: str = "convnext_tiny_5class", dataset: str | None = None,
                   *, no_clahe: bool = False, pretrained: bool = True, preprocessed: bool = False,
                   config: TrainingConfig | None = None) -> None:
    config = config or FIVE_CLASS_CONFIGS[experiment]
    if preprocessed:
        config = with_preprocessed_input(config)
    if no_clahe:
        config = replace(config, preprocessing="crop_resize")
    dataset = dataset or ("clean_dataset" if config.model_name in TIMM_MODELS else "original")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError(f"{experiment} requires CUDA with native BF16 support.")
    device = torch.device("cuda")
    torch.backends.cudnn.benchmark = True
    set_seed(config.random_seed)
    source_split = DATASET_MANIFESTS[dataset]
    output_dir.mkdir(parents=True, exist_ok=False)
    rows, split_hash = read_dataset(dataset)
    train = create_dataloader(rows, "train", config, use_grade_labels=True)
    val = create_dataloader(rows, "val", config, use_grade_labels=True)

    model = create_grade_model(pretrained, config.classifier_dropout, config.model_name).to(device)
    if config.model_name in TIMM_MODELS:
        configure_training_mode(model, config)
    optimizer = create_optimizer(model, config)
    groups = optimizer_settings(optimizer)

    training = asdict(config)
    del training["min_delta_roc_auc"]
    del training["backbone_last_stage_learning_rate"]
    training["learning_rate"] = training["backbone_learning_rate"] = groups["backbone"]["learning_rate"]
    metadata = {
        "experiment": experiment, "run_id": output_dir.name,
        "training": training, "classes": GRADES, "target": "level",
        "pretrained_weights": IMAGENET_WEIGHTS[config.model_name] if pretrained else None,
        "optimizer": "AdamW", "optimizer_param_groups": groups, "loss": "CrossEntropyLoss", "scheduler": None,
        "amp_dtype": "bfloat16", "cudnn_benchmark": True,
        "checkpoint_monitor": "val_binary_bce", "early_stopping_monitor": "val_binary_bce",
        "min_delta_binary_bce": config.min_delta_val_loss, "binary_threshold": EVALUATION_THRESHOLD,
        "data": {"dataset": dataset, "images_dir": str(IMAGES_DIR), "split_manifest": source_split.name,
                 "source_split": source_split.relative_to(PROJECT_ROOT).as_posix(), "split_sha256": split_hash,
                 "augmentation_splits": ["train"]},
    }
    (output_dir / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler(enabled=False)
    best_bce = patience_reference = float("inf")
    stale_epochs = 0
    history = []
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Run directory:", output_dir)
    with SummaryWriter(log_dir=output_dir / "tensorboard") as writer:
        for epoch in range(1, config.num_epochs + 1):
            print(f"\nEpoch {epoch}/{config.num_epochs}\nTrainable parameters: {trainable:,}", flush=True)
            model.train()
            if config.training_mode == "head_only":
                configure_training_mode(model, config)
            train_ce = train_one_epoch(model, train, criterion, optimizer, scaler, device,
                                       amp_dtype=torch.bfloat16)
            metrics = evaluate_grades(model, val, device)
            scores = {"train_5class_ce": train_ce, **metrics}
            invalid = [name for name, value in scores.items() if not np.isfinite(value)]
            if invalid:
                raise FloatingPointError(f"Non-finite metrics at epoch {epoch}: {', '.join(invalid)}")
            for name, value in scores.items():
                writer.add_scalar(name, value, epoch)
            writer.flush()
            history.append({"epoch": epoch, **scores})
            pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
            print_epoch_scores(scores)

            bce = metrics["val_binary_bce"]
            if bce < best_bce:
                best_bce = bce
                tmp = output_dir / "best_model.pt.tmp"
                torch.save({
                    "experiment": metadata["experiment"], "run_id": output_dir.name,
                    "epoch": epoch, "best_val_binary_bce": bce, "metrics": scores,
                    "model_name": config.model_name, "training_mode": config.training_mode,
                    "preprocessing": config.preprocessing, "image_size": config.image_size,
                    "batch_size": config.batch_size, "split_sha256": split_hash,
                    "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                }, tmp)
                tmp.replace(output_dir / "best_model.pt")
                print(f"Saved best checkpoint (binary val loss: {bce:.4f}): {output_dir / 'best_model.pt'}")
            if bce < patience_reference - config.min_delta_val_loss:
                patience_reference = bce
                stale_epochs = 0
            else:
                stale_epochs += 1
                print(f"Epochs without improvement greater than {config.min_delta_val_loss:.4f}: "
                      f"{stale_epochs}/{config.early_stopping_patience}")
                if stale_epochs >= config.early_stopping_patience:
                    print(f"Early stopping at epoch {epoch}. Best binary val loss: {best_bce:.4f}", flush=True)
                    break
    print("Training completed.", flush=True)
