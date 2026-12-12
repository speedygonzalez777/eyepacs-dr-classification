from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.classification.dinov3_linear_probe_model import DINOv3LinearProbe, MODEL_NAME
from src.classification.grade_resume import save_checkpoint
from src.classification.probe_embeddings import (
    BATCH_SIZE,
    EARLY_STOPPING_PATIENCE,
    IMAGE_SIZE,
    LINEAR_PROBE_LEARNING_RATE,
    NUM_EPOCHS,
    PREPROCESSING,
    RANDOM_SEED,
    WEIGHT_DECAY,
    build_embedding_cache,
    cache_is_complete,
    create_embedding_loaders,
    create_image_datasets,
    create_processor,
    load_embedding_cache,
    smoke_test,
)
from src.classification.training import print_metrics, set_seed
from src.classification.result_paths import result_run_directory, training_method
from src.classification.training_progress import (
    TrainingProgress, report_checkpoint, report_dr01_metrics, report_early_stopping, report_epoch_start,
)


def calculate_binary_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    threshold: float = 0.5,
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
        labels=[0, 1],
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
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


def train_one_epoch(
    classifier: nn.Linear,
    data_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    classifier.train()
    total_loss = 0.0
    total_samples = 0

    progress = TrainingProgress(len(data_loader))
    for embeddings, labels in progress.track(data_loader):
        embeddings = embeddings.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = classifier(embeddings).squeeze(1)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = embeddings.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size
        progress.update(total_loss / total_samples)

    return total_loss / total_samples


def evaluate(
    classifier: nn.Linear,
    data_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, dict[str, float]]:
    classifier.eval()
    total_loss = 0.0
    total_samples = 0
    labels_all = []
    probabilities_all = []

    with torch.no_grad():
        for embeddings, labels in data_loader:
            embeddings = embeddings.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            logits = classifier(embeddings).squeeze(1)
            loss = criterion(logits, labels)
            probabilities = torch.sigmoid(logits)

            batch_size = embeddings.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            labels_all.append(labels.cpu().numpy())
            probabilities_all.append(probabilities.cpu().numpy())

    labels_np = np.concatenate(labels_all)
    probabilities_np = np.concatenate(probabilities_all)
    metrics = calculate_binary_metrics(labels_np, probabilities_np)
    return total_loss / total_samples, metrics


def log_tensorboard(
    writer: SummaryWriter,
    epoch: int,
    train_loss: float,
    val_loss: float,
    metrics: dict[str, float],
) -> None:
    writer.add_scalar("Loss/train", train_loss, epoch)
    writer.add_scalar("Loss/val", val_loss, epoch)
    for metric_name in (
        "roc_auc",
        "pr_auc",
        "balanced_accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
    ):
        writer.add_scalar(f"Val/{metric_name}", metrics[metric_name], epoch)
    writer.flush()


def train_classifier(
    cache: dict[str, dict[str, torch.Tensor | int | str]],
    device: torch.device,
    output_dir: Path,
) -> None:
    train_loader, val_loader, test_loader = create_embedding_loaders(cache)
    hidden_size = int(cache["train"]["hidden_size"])

    classifier = nn.Linear(hidden_size, 1).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        classifier.parameters(),
        lr=LINEAR_PROBE_LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    best_model_path = output_dir / "best_model.pt"
    history_path = output_dir / "history.csv"
    writer = SummaryWriter(log_dir=output_dir / "tensorboard")
    best_val_roc_auc = -1.0
    epochs_without_improvement = 0
    history = []

    try:
        for epoch in range(1, NUM_EPOCHS + 1):
            report_epoch_start(epoch, NUM_EPOCHS)
            train_loss = train_one_epoch(
                classifier,
                train_loader,
                criterion,
                optimizer,
                device,
            )
            val_loss, val_metrics = evaluate(
                classifier,
                val_loader,
                criterion,
                device,
            )

            report_dr01_metrics({"train_weighted_bce": train_loss, "train_unweighted_bce": train_loss,
                                 "val_unweighted_bce": val_loss, "val_dr01_roc_auc": val_metrics["roc_auc"],
                                 "val_dr01_pr_auc": val_metrics["pr_auc"]})
            log_tensorboard(writer, epoch, train_loss, val_loss, val_metrics)

            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    **{
                        f"val_{key}": value
                        for key, value in val_metrics.items()
                    },
                }
            )
            pd.DataFrame(history).to_csv(history_path, index=False)

            val_roc_auc = val_metrics["roc_auc"]
            if val_roc_auc > best_val_roc_auc:
                best_val_roc_auc = val_roc_auc
                epochs_without_improvement = 0
                save_checkpoint(
                    best_model_path,
                    {
                        "epoch": epoch,
                        "classifier_state_dict": classifier.state_dict(),
                        "best_val_roc_auc": best_val_roc_auc,
                        "hidden_size": hidden_size,
                        "model_name": MODEL_NAME,
                        "preprocessing": PREPROCESSING,
                    },
                )
                report_checkpoint(best_model_path.name, "val_roc_auc", val_roc_auc)
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= EARLY_STOPPING_PATIENCE:
                report_early_stopping("validation ROC-AUC")
                break
    finally:
        writer.close()

    checkpoint = torch.load(best_model_path, map_location=device)
    classifier.load_state_dict(checkpoint["classifier_state_dict"])
    test_loss, test_metrics = evaluate(
        classifier,
        test_loader,
        criterion,
        device,
    )
    print_metrics("Test", test_loss, test_metrics)

    pd.DataFrame(
        [
            {
                "test_loss": test_loss,
                **{
                    f"test_{key}": value
                    for key, value in test_metrics.items()
                },
            }
        ]
    ).to_csv(output_dir / "test_results.csv", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a linear probe on frozen DINOv3 embeddings."
    )
    parser.add_argument(
        "--recompute-embeddings",
        action="store_true",
        help="Recompute train, validation, and test embedding cache.",
    )
    parser.add_argument(
        "--smoke-test-only",
        action="store_true",
        help="Run input, embedding, logits, and frozen-backbone checks only.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(RANDOM_SEED)
    method = training_method(pretrained=True)
    experiment = "vits16_crop_clahe_resize"
    output_dir = result_run_directory(method, "dinov3_vits16", experiment)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = device.type == "cuda"

    print("Device:", device)
    print("Model:", MODEL_NAME)
    print("Preprocessing:", PREPROCESSING)
    print("Image size:", IMAGE_SIZE)
    print("Output directory:", output_dir)

    processor = create_processor()
    datasets = create_image_datasets(processor)

    if args.smoke_test_only:
        model = DINOv3LinearProbe().to(device)
        smoke_test(model, datasets["train"], device)
        return

    output_dir.mkdir(parents=True, exist_ok=False)
    if cache_is_complete() and not args.recompute_embeddings:
        cache = load_embedding_cache()
    else:
        cache = build_embedding_cache(datasets, device, output_dir / "embeddings")
    with (output_dir / "config.json").open("x", encoding="utf-8") as stream:
        json.dump({"experiment": experiment, "run_id": output_dir.name, "method": method,
                   "pretrained_weights": MODEL_NAME, "backbone": "frozen", "preprocessing": PREPROCESSING,
                   "image_size": IMAGE_SIZE, "batch_size": BATCH_SIZE, "num_epochs": NUM_EPOCHS,
                   "optimizer": "AdamW", "learning_rate": LINEAR_PROBE_LEARNING_RATE,
                   "weight_decay": WEIGHT_DECAY, "random_seed": RANDOM_SEED}, stream, indent=2)
    train_classifier(cache, device, output_dir)
