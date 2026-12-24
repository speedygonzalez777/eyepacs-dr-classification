"""Fit one-logit LensNet models for DR0–DR1 versus DR2–DR4."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from src.classification import detail_joint
from src.classification.binary_operating_points import binary_operating_metrics
from src.classification.checkpoint_selection import F2_MONITOR, TUNED_THRESHOLD, CheckpointSelection
from src.classification.detail_data import DETAIL_1024_AUGMENTATION
from src.classification.dual_data import detail_cache
from src.classification.evaluation import read_dataset
from src.classification.grade_resume import capture_rng, commit_epoch, initialize_run
from src.classification.presets import EVALUATION_THRESHOLD, IMAGES_DIR
from src.classification.result_paths import result_run_directory, training_method
from src.classification.train_convnext_tiny_5class import create_grade_model, grade_training_device, warmup_cosine
from src.classification.training import (
    binary_validation_metrics, calculate_binary_metrics, count_parameters, create_dataloader, create_optimizer,
    predict_binary, prepared_image_directory, set_seed, train_one_epoch,
)
from src.classification.training_config import DR2PLUS_TARGET, TrainingConfig
from src.classification.training_progress import report_binary_metrics, report_early_stopping, report_epoch_start
from src.eyepacs_paths import CLEAN_DATASET_MANIFEST, PROJECT_ROOT


EXPERIMENTS = {
    "lens_v2_tiny_dr2plus": ("lens_v2_tiny", 512),
    "lens_detail_1024_dr2plus": ("lens_detail", 1024),
    "lens_v1_tiny_dr2plus": ("lens_tiny", 512),
}
DATASET = "clean_dataset"
POSITIVE_MIN_GRADE = 2
DETAIL = "lens_detail"
LEGACY_JPEG_DIR = PROJECT_ROOT.parent / "dataset/original/train"


def load_config(experiment):
    settings = json.loads((PROJECT_ROOT / "configs" / f"{experiment}.json").read_text(encoding="utf-8"))
    model, size = EXPERIMENTS[experiment]
    return TrainingConfig(
        model_name=model, image_size=size, training_mode="from_scratch", preprocessed=True,
        prefetch_factor=1, use_scheduler=True, checkpoint_monitor=F2_MONITOR, require_bf16=True,
        dataloader_seed=settings["random_seed"], **settings,
    )


def create_binary_model(config):
    if config.model_name == DETAIL:
        model = detail_joint.DetailGrades(update_bn=True)
        head = model.readout.head
        head[0].p = config.classifier_dropout
    else:
        model = create_grade_model(False, config.classifier_dropout, config.model_name, config=config)
        head = model.classifier
    head[-1] = nn.Linear(head[-1].in_features, 1)
    return model


def input_directory(config):
    return detail_cache(config.image_size) if config.model_name == DETAIL else prepared_image_directory(config)


def check_inputs(rows, config, images_dir=None):
    directory = input_directory(config)
    missing = set(rows.image) - {path.stem for path in directory.glob("*.png")}
    if images_dir is not None and config.model_name == DETAIL:
        missing -= {path.stem for path in images_dir.glob("*.jpeg")}
    if missing:
        raise FileNotFoundError(f"{len(missing)} required images are missing from {directory}.")


def make_loader(rows, split, config, images_dir=IMAGES_DIR):
    detail = config.model_name == DETAIL
    return create_dataloader(
        rows, split, config, images_dir, use_grade_labels=True, detail_all_grades=detail,
        detail_augmentation=DETAIL_1024_AUGMENTATION if detail and split == "train" else None,
    )


def grade_breakdown(grades, probabilities, threshold):
    # Float64 preserves a validation threshold immediately above a tied score.
    predictions = np.asarray(probabilities, dtype=np.float64) >= threshold
    metrics = {}
    for grade in range(5):
        grade_predictions = predictions[grades == grade]
        support = int(grade_predictions.size)
        positive = int(grade_predictions.sum())
        correct = positive if grade >= POSITIVE_MIN_GRADE else support - positive
        metrics.update({
            f"grade_{grade}_support": support,
            f"grade_{grade}_pred_0": support - positive,
            f"grade_{grade}_pred_1": positive,
            f"grade_{grade}_correct_rate": correct / support if support else None,
        })
    return metrics


def save_predictions(directory, split, rows, grades, probabilities, threshold):
    frame = rows.loc[rows.split.eq(split), ["image", "patient_id", "level"]].copy()
    if not np.array_equal(frame.level.to_numpy(), grades):
        raise ValueError(f"{split} predictions do not match the manifest grade order.")
    scores = np.asarray(probabilities, dtype=np.float64)
    frame["binary_target"] = (grades >= POSITIVE_MIN_GRADE).astype(int)
    frame["probability_dr2plus"] = scores
    frame["prediction_0_5"] = (scores >= EVALUATION_THRESHOLD).astype(int)
    frame["prediction_validation_threshold"] = (scores >= threshold).astype(int)
    frame.to_csv(directory / f"{split}_predictions.csv", index=False)


def run_training(experiment, config, directory, rows, split_hash, device, amp_dtype):
    set_seed(config.random_seed)
    torch.backends.cudnn.benchmark = False
    train = make_loader(rows, "train", config)
    val = make_loader(rows, "val", config)
    model = create_binary_model(config).to(device, memory_format=torch.channels_last)
    detail = config.model_name == DETAIL
    if detail:
        lr = config.learning_rate
        detail_schedule = detail_joint.ScratchProtocol(
            epochs=config.num_epochs, warmup=config.warmup_epochs, decay=config.weight_decay,
            early_lr=lr, late_lr=lr, projection_lr=lr, pool_lr=lr, head_lr=lr,
        )
        optimizer = detail_joint.optimizer_for(model, None, detail_schedule)
        scheduler = None
        warmup = max(0, detail_schedule.minimum_epochs - config.early_stopping_patience)
    else:
        optimizer = create_optimizer(model, config)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda epoch: warmup_cosine(epoch, config.warmup_epochs, config.num_epochs),
        )
        warmup = config.warmup_epochs
    scaler = torch.amp.GradScaler(enabled=False)
    criterion = nn.BCEWithLogitsLoss()
    selection = CheckpointSelection(F2_MONITOR, config.min_delta_f2, config.early_stopping_patience, warmup)
    accumulation = config.effective_batch_size // config.batch_size
    _, trainable = count_parameters(model)
    identity = dict(experiment=experiment, run_id=directory.name, model_name=config.model_name, target=DR2PLUS_TARGET)
    metadata = {
        **identity, "training": asdict(config), "method": training_method(), "pretrained_weights": None,
        "classes": {"0": [0, 1], "1": [2, 3, 4]}, "loss": "BCEWithLogitsLoss", "optimizer": "AdamW",
        "scheduler": "detail_scratch_cosine" if detail else "warmup_cosine",
        "amp_dtype": str(amp_dtype).removeprefix("torch."),
        "checkpoint_monitor": F2_MONITOR, "early_stopping_monitor": F2_MONITOR,
        "binary_threshold": EVALUATION_THRESHOLD, "min_specificity": config.min_specificity,
        "data": {"dataset": DATASET, "source_split": CLEAN_DATASET_MANIFEST.relative_to(PROJECT_ROOT).as_posix(),
                 "split_sha256": split_hash, "cache": str(input_directory(config)), "sampling": "uniform_shuffle",
                 "augmentation": asdict(DETAIL_1024_AUGMENTATION) if detail else "standard",
                 "augmentation_splits": ["train"]},
    }
    initialize_run(directory, metadata)
    print(f"Results directory {directory}", flush=True)
    history = []
    with SummaryWriter(log_dir=directory / "tensorboard") as writer:
        for epoch in range(1, config.num_epochs + 1):
            model.train()
            if detail:
                detail_joint.schedule(optimizer, epoch, detail_schedule)
            rate = optimizer.param_groups[0]["lr"]
            report_epoch_start(epoch, config.num_epochs, trainable)
            train_loss = train_one_epoch(
                model, train, criterion, optimizer, scaler, device, amp_dtype=amp_dtype,
                accumulation_steps=accumulation, max_grad_norm=1.0 if detail else None,
                positive_min_grade=POSITIVE_MIN_GRADE,
            )
            val_loss, grades, probabilities = predict_binary(
                model, val, criterion, device, amp_dtype=amp_dtype, positive_min_grade=POSITIVE_MIN_GRADE,
            )
            scores = binary_validation_metrics(grades >= POSITIVE_MIN_GRADE, probabilities, config.min_specificity)
            report_binary_metrics(train_loss, val_loss, scores)
            metrics = {f"val_binary_{key}": value.item() if isinstance(value, np.generic) else value
                       for key, value in scores.items()}
            for name, threshold in (("fixed", EVALUATION_THRESHOLD), ("tuned", scores["tuned_threshold"])):
                metrics.update({f"val_{name}_{key}": value for key, value in
                                grade_breakdown(grades, probabilities, threshold).items()})
            row = dict(epoch=epoch, learning_rate=rate, trainable_parameters=trainable,
                       train_loss=train_loss, val_loss=val_loss, **metrics)
            history.append(row)
            improved, stop = selection.update(metrics[F2_MONITOR], epoch)
            if scheduler is not None:
                scheduler.step()
            checkpoint = {
                **identity, "epoch": epoch, "metrics": row, "split_sha256": split_hash,
                "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                "val_grades": torch.from_numpy(grades), "val_probabilities": torch.from_numpy(probabilities),
            }
            commit_epoch(
                directory, checkpoint, history, {"best_model.pt": F2_MONITOR} if improved else {},
                {"early_stopping": selection.state_dict(), "rng": capture_rng(device)},
            )
            for key, value in row.items():
                if key != "epoch" and value is not None:
                    writer.add_scalar(key, value, epoch)
            if stop:
                report_early_stopping(F2_MONITOR, epoch=epoch, best=selection.best)
                break

    best = torch.load(directory / "best_model.pt", map_location="cpu", weights_only=True)
    save_predictions(directory, "val", rows, best["val_grades"].numpy(), best["val_probabilities"].numpy(),
                     best["metrics"][TUNED_THRESHOLD])


def evaluate_test(directory, images_dir):
    metadata = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    experiment = metadata["experiment"]
    config = TrainingConfig(**metadata["training"])
    rows, split_hash = read_dataset(DATASET)
    checkpoint = torch.load(directory / "best_model.pt", map_location="cpu", weights_only=True)
    if (metadata["target"] != DR2PLUS_TARGET or checkpoint["target"] != DR2PLUS_TARGET
            or checkpoint["experiment"] != experiment or checkpoint["run_id"] != metadata["run_id"]
            or checkpoint["split_sha256"] != split_hash or metadata["data"]["split_sha256"] != split_hash
            or checkpoint["checkpoint_monitor"] != F2_MONITOR):
        raise ValueError("The checkpoint does not match this DR2+ run and data split.")
    threshold = checkpoint["metrics"][TUNED_THRESHOLD]
    images_dir = images_dir or (IMAGES_DIR if IMAGES_DIR.is_dir() else LEGACY_JPEG_DIR)
    check_inputs(rows.loc[rows.split.eq("test")], config, images_dir)
    device, amp_dtype = grade_training_device(experiment, config.require_bf16)
    loader = make_loader(rows, "test", config, images_dir)
    model = create_binary_model(config).to(device, memory_format=torch.channels_last)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    loss, grades, probabilities = predict_binary(
        model, loader, nn.BCEWithLogitsLoss(), device, amp_dtype=amp_dtype, positive_min_grade=POSITIVE_MIN_GRADE,
    )
    targets = grades >= POSITIVE_MIN_GRADE
    ranking = calculate_binary_metrics(targets, probabilities)
    results = {"epoch": checkpoint["epoch"], "loss": loss,
               "roc_auc": ranking["roc_auc"], "pr_auc": ranking["pr_auc"]}
    for name, cutoff in (("fixed", EVALUATION_THRESHOLD), ("validation_threshold", threshold)):
        results[name] = {**binary_operating_metrics(targets, probabilities, cutoff),
                         **grade_breakdown(grades, probabilities, cutoff)}
    save_predictions(directory, "test", rows, grades, probabilities, threshold)
    (directory / "test_metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    entry = parser.add_mutually_exclusive_group(required=True)
    entry.add_argument("--experiment", choices=EXPERIMENTS)
    entry.add_argument("--evaluate-test", type=Path, metavar="RUN_DIR")
    parser.add_argument("--verify-only", action="store_true", help="Check configuration and development inputs.")
    parser.add_argument("--images-dir", type=Path, help="Override the raw JPEG directory for test evaluation.")
    args = parser.parse_args()
    if args.evaluate_test:
        if args.verify_only:
            parser.error("--verify-only requires --experiment.")
        return evaluate_test(args.evaluate_test, args.images_dir)
    if args.images_dir:
        parser.error("--images-dir requires --evaluate-test.")

    experiment = args.experiment
    config = load_config(experiment)
    if (not config.effective_batch_size or not 1 <= config.batch_size <= config.effective_batch_size
            or config.effective_batch_size % config.batch_size or not 0 <= config.warmup_epochs < config.num_epochs):
        parser.error("Invalid batch size, accumulation or warmup in the experiment configuration.")
    rows, split_hash = read_dataset(DATASET, development_only=True)
    check_inputs(rows, config)
    if args.verify_only:
        print(f"{experiment} | split SHA-256 {split_hash} | cache {input_directory(config)}")
        print(rows.groupby(["split", "level"]).size().unstack().to_string())
        return
    device, amp_dtype = grade_training_device(experiment, config.require_bf16)
    directory = result_run_directory(training_method(), config.model_name, experiment)
    run_training(experiment, config, directory, rows, split_hash, device, amp_dtype)


if __name__ == "__main__":
    main()
