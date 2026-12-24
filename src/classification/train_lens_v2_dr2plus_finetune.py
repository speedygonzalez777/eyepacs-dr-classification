"""Fine-tune the pinned LensNet V2 Tiny KD epoch-73 checkpoint for DR2+."""
import argparse
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score
import torch
from torch import nn
from torch.utils.tensorboard import SummaryWriter

from src.classification import evaluate_lens_v2_dr2plus as source
from src.classification.checkpoint_selection import F2_MONITOR, TUNED_THRESHOLD, CheckpointSelection
from src.classification.evaluation import read_dataset
from src.classification.grade_resume import capture_rng, commit_epoch, initialize_run
from src.classification.lens_losses import GroupedDR2PlusLoss
from src.classification.lens_net_v2 import LENS_V2
from src.classification.presets import EVALUATION_THRESHOLD, LENS_V2_KD_CONFIG
from src.classification.result_paths import resolve_result_path, result_run_directory, training_method
from src.classification.train_convnext_tiny_5class import grade_training_device
from src.classification.train_lens_dr2plus import (
    POSITIVE_MIN_GRADE, check_inputs, grade_breakdown, input_directory, make_loader, save_predictions,
)
from src.classification.training import binary_validation_metrics, count_parameters, set_seed, train_one_epoch
from src.classification.training_config import DR2PLUS_TARGET, TrainingConfig
from src.classification.training_progress import report_binary_metrics, report_early_stopping, report_epoch_start
from src.eyepacs_paths import CLEAN_DATASET_MANIFEST, PROJECT_ROOT


EXPERIMENTS = (
    "lens_v2_dr2plus_frozen_head",
    "lens_v2_dr2plus_grouped_bce",
    "lens_v2_dr2plus_grouped_bce_ce",
)
REFERENCE_F2 = 0.8388225607245781


@dataclass(frozen=True)
class FineTunePlan:
    training: TrainingConfig
    frozen_backbone: bool
    grade_ce_weight: float
    first_stale_epoch: int
    cosine_floor: float
    max_grad_norm: float

    def __post_init__(self):
        cfg = self.training
        if (not cfg.effective_batch_size or not 1 <= cfg.batch_size <= cfg.effective_batch_size
                or cfg.effective_batch_size % cfg.batch_size):
            raise ValueError("The physical batch size must divide the effective batch size.")
        if (not 0 <= cfg.warmup_epochs < cfg.num_epochs or not 1 <= self.first_stale_epoch <= cfg.num_epochs
                or not 0 <= self.cosine_floor < 1 or not 0 < self.max_grad_norm < math.inf):
            raise ValueError("Invalid training schedule or gradient norm.")
        if not 0 <= self.grade_ce_weight < math.inf:
            raise ValueError("Invalid grade CE weight.")
        if self.frozen_backbone and self.grade_ce_weight:
            raise ValueError("The one-logit head cannot use grade CE.")


def load_plan(experiment):
    settings = json.loads((PROJECT_ROOT / "configs" / f"{experiment}.json").read_text(encoding="utf-8"))
    options = settings.pop("training")
    frozen_backbone = settings["frozen_backbone"]
    config = TrainingConfig(
        model_name=LENS_V2, training_mode="head_only" if frozen_backbone else "partial_finetune",
        image_size=512, preprocessing="crop_clahe_resize", preprocessed=True, prefetch_factor=1,
        classifier_dropout=LENS_V2_KD_CONFIG.classifier_dropout, require_bf16=True, use_scheduler=True,
        learning_rate=options["classifier_learning_rate"], split_learning_rates=not frozen_backbone,
        checkpoint_monitor=F2_MONITOR, min_specificity=source.MIN_SPECIFICITY,
        dataloader_seed=options["random_seed"], **options,
    )
    return FineTunePlan(training=config, **settings)


def configure_model(model, plan):
    """Keep the original embedding and define each trainable optimizer group."""
    model.requires_grad_(False)
    if plan.frozen_backbone:
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 1)
        groups = {"classifier": (model.classifier[-1],)}
    else:
        groups = {
            "classifier": (model.classifier,),
            "stage4_fusion": (model.downsamples[-1], model.stages[-1], model.fusion),
        }
    for modules in groups.values():
        for module in modules:
            module.requires_grad_(True)
    return groups


def set_training_modes(model, groups):
    model.eval()
    for modules in groups.values():
        for module in modules:
            module.train()


def schedule_factor(index, warmup, epochs, floor):
    if index < warmup:
        return (index + 1) / warmup
    progress = min(1.0, (index - max(0, warmup - 1)) / max(1, epochs - max(1, warmup)))
    return floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2


@torch.inference_mode()
def validate(model, loader, criterion, device, amp_dtype):
    model.eval()
    outputs, labels = [], []
    for images, grades in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda", dtype=amp_dtype):
            output = model(images.to(device, non_blocking=True))
        outputs.append(output.float().cpu())
        labels.append(grades)
    logits, grades = torch.cat(outputs), torch.cat(labels)
    if isinstance(criterion, GroupedDR2PlusLoss):
        val_loss, (bce, ce) = criterion(logits, grades)
        probabilities = source.dr2plus_probability(logits.numpy())
        predicted_grades = logits.argmax(dim=1).numpy()
        extra = {
            "val_5class_ce": ce.item(),
            "val_5class_accuracy": float((predicted_grades == grades.numpy()).mean()),
            "val_5class_macro_f1": float(f1_score(grades.numpy(), predicted_grades,
                                                  labels=range(5), average="macro", zero_division=0)),
        }
    else:
        margin = logits.squeeze(1)
        val_loss = bce = criterion(margin, grades.ge(POSITIVE_MIN_GRADE).float())
        probabilities = margin.double().sigmoid().numpy()
        extra = {}
    return val_loss.item(), grades.numpy(), probabilities, {"val_binary_bce": bce.item(), **extra}


def run_training(experiment, plan, directory, rows, split_hash, device, amp_dtype, checkpoint_path, model, groups):
    config = plan.training
    torch.backends.cudnn.benchmark = False
    train = make_loader(rows, "train", config)
    val = make_loader(rows, "val", config)
    model.to(device, memory_format=torch.channels_last)
    rates = {"classifier": config.classifier_learning_rate, "stage4_fusion": config.backbone_last_stage_learning_rate}
    optimizer = torch.optim.AdamW([
        {"name": name, "lr": rates[name], "params": [p for module in modules for p in module.parameters()]}
        for name, modules in groups.items()
    ], weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: schedule_factor(i, config.warmup_epochs, config.num_epochs, plan.cosine_floor),
    )
    scaler = torch.amp.GradScaler(enabled=False)
    criterion = nn.BCEWithLogitsLoss() if plan.frozen_backbone else GroupedDR2PlusLoss(plan.grade_ce_weight)
    selection = CheckpointSelection(F2_MONITOR, config.min_delta_f2, config.early_stopping_patience,
                                    plan.first_stale_epoch - 1)
    _, trainable = count_parameters(model)
    identity = {"experiment": experiment, "run_id": directory.name, "model_name": LENS_V2, "target": DR2PLUS_TARGET}
    initialization = {"path": str(checkpoint_path), "sha256": source.CHECKPOINT_SHA256, "epoch": source.EPOCH,
                      "run_id": source.RUN_ID}
    metadata = {
        **asdict(plan), **identity, "initialization": initialization,
        "method": training_method(task_checkpoint=True, frozen_source=plan.frozen_backbone),
        "reference_val_binary_tuned_f2": REFERENCE_F2, "classes": {"0": [0, 1], "1": [2, 3, 4]},
        "loss": type(criterion).__name__, "optimizer": "AdamW", "scheduler": "linear_warmup_cosine",
        "optimizer_peak_lr": {name: rates[name] for name in groups},
        "trainable_parameters": trainable, "amp_dtype": str(amp_dtype).removeprefix("torch."),
        "checkpoint_monitor": F2_MONITOR, "data": {
            "dataset": source.DATASET, "source_split": CLEAN_DATASET_MANIFEST.relative_to(PROJECT_ROOT).as_posix(),
            "split_sha256": split_hash, "cache": str(input_directory(config)), "augmentation": "standard",
            "augmentation_splits": ["train"], "sampling": "uniform_shuffle",
        },
    }
    initialize_run(directory, metadata)
    print(f"Results directory {directory}", flush=True)
    accumulation = config.effective_batch_size // config.batch_size
    history = []
    with SummaryWriter(log_dir=directory / "tensorboard") as writer:
        for epoch in range(1, config.num_epochs + 1):
            set_training_modes(model, groups)
            rate_record = {f"lr_{group['name']}": group["lr"] for group in optimizer.param_groups}
            report_epoch_start(epoch, config.num_epochs, trainable)
            training = train_one_epoch(
                model, train, criterion, optimizer, scaler, device, amp_dtype=amp_dtype,
                accumulation_steps=accumulation, max_grad_norm=plan.max_grad_norm,
                positive_min_grade=POSITIVE_MIN_GRADE if plan.frozen_backbone else None,
            )
            train_scores = ({"train_binary_bce": training, "train_total_loss": training}
                            if plan.frozen_backbone else training)
            val_loss, grades, probabilities, extra = validate(model, val, criterion, device, amp_dtype)
            scores = binary_validation_metrics(grades >= POSITIVE_MIN_GRADE, probabilities, config.min_specificity)
            report_binary_metrics(train_scores["train_total_loss"], val_loss, scores)
            metrics = {f"val_binary_{key}": value.item() if isinstance(value, np.generic) else value
                       for key, value in scores.items()}
            for name, threshold in (("fixed", EVALUATION_THRESHOLD), ("tuned", scores["tuned_threshold"])):
                metrics.update({f"val_{name}_{key}": value for key, value in
                                grade_breakdown(grades, probabilities, threshold).items()})
            row = dict(epoch=epoch, trainable_parameters=trainable, train_loss=train_scores["train_total_loss"],
                       val_loss=val_loss, val_f2_delta_vs_e73=metrics[F2_MONITOR] - REFERENCE_F2,
                       **rate_record, **train_scores, **extra, **metrics)
            history.append(row)
            improved, stop = selection.update(metrics[F2_MONITOR], epoch)
            scheduler.step()
            checkpoint = {
                **identity, "epoch": epoch, "metrics": row, "split_sha256": split_hash, "initialization": initialization,
                "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(), "frozen_backbone": plan.frozen_backbone,
                "grade_ce_weight": plan.grade_ce_weight, "val_grades": torch.from_numpy(grades),
                "val_probabilities": torch.from_numpy(probabilities),
            }
            commit_epoch(directory, checkpoint, history, {"best_model.pt": F2_MONITOR} if improved else {},
                         {"early_stopping": selection.state_dict(), "rng": capture_rng(device)})
            for key, value in row.items():
                if key != "epoch" and value is not None:
                    writer.add_scalar(key, value, epoch)
            if stop:
                report_early_stopping(F2_MONITOR, epoch=epoch, best=selection.best)
                break

    best = torch.load(directory / "best_model.pt", map_location="cpu", weights_only=True)
    save_predictions(directory, "val", rows, best["val_grades"].numpy(), best["val_probabilities"].numpy(),
                     best["metrics"][TUNED_THRESHOLD])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    parser.add_argument("--checkpoint", type=Path, help="Override the local path of the byte-identical source.")
    parser.add_argument("--verify-only", action="store_true", help="Check settings, data files and source weights.")
    args = parser.parse_args()
    plan = load_plan(args.experiment)
    rows, split_hash = read_dataset(source.DATASET, development_only=True)
    check_inputs(rows, plan.training)
    checkpoint_path = (args.checkpoint or resolve_result_path(source.CHECKPOINT)).resolve()
    set_seed(plan.training.random_seed)
    try:
        model = source.load_pinned_model(checkpoint_path, split_hash)
    except OSError as error:
        parser.exit(1, f"Could not read the pinned checkpoint {checkpoint_path}: {error}\n")
    groups = configure_model(model, plan)
    if args.verify_only:
        print(f"{args.experiment} | source epoch {source.EPOCH} | SHA-256 {source.CHECKPOINT_SHA256}")
        print(f"Split SHA-256 {split_hash} | trainable parameters {count_parameters(model)[1]:,} | {', '.join(groups)}")
        print(rows.groupby(["split", "level"]).size().unstack().to_string())
        return
    device, amp_dtype = grade_training_device(args.experiment, plan.training.require_bf16)
    directory = result_run_directory(training_method(task_checkpoint=True), LENS_V2, args.experiment)
    run_training(args.experiment, plan, directory, rows, split_hash, device, amp_dtype, checkpoint_path, model, groups)


if __name__ == "__main__":
    main()
