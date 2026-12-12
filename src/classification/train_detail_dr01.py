"""Training and validation-only prediction export for the standalone Detail preset."""
from dataclasses import asdict, replace
import json
import math
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from src.classification.binary_operating_points import binary_operating_metrics, optimize_binary_threshold
from src.classification.checkpoint_selection import (
    BCE_MONITOR, DR01_AP_MONITOR, DR01_AUC_MONITOR, DR01_F1_MONITOR, F2_MONITOR, CheckpointSelection,
)
from src.classification.detail_data import DETAIL_1024_AUGMENTATION, DetailAugmentation, transfer_detail_inputs
from src.classification.detail_dr01 import (
    DETAIL_DR01, DETAIL_EXPERIMENTS, DETAIL_FINETUNE, DETAIL_FINETUNE_1024, DetailDR01Loss, LensDetailDR01, LensDetailFinetune,
    load_detail_dr01,
)
from src.classification.detail_transfer import DETAIL_1024_START_EPOCH, load_detail_768_transfer, load_dual_detail
from src.classification.evaluation import read_dataset
from src.classification.presets import EXPERIMENT_CONFIGS
from src.classification.result_paths import training_method
from src.classification.train_convnext_tiny_5class import warmup_cosine
from src.classification.training import (
    calculate_binary_metrics, count_parameters, create_dataloader, create_optimizer, set_seed, train_one_epoch,
)
from src.classification.training_config import TrainingConfig
from src.classification.training_progress import report_checkpoint, report_dr01_metrics, report_early_stopping, report_epoch_start


DETAIL_CHECKPOINTS = {
    "auc": ("best_model.pt", DR01_AUC_MONITOR),
    "ap": ("best_pr_auc_model.pt", DR01_AP_MONITOR),
    "f1": ("best_f1_model.pt", DR01_F1_MONITOR),
    "f2": ("best_tuned_f2_model.pt", F2_MONITOR),
    "bce": ("best_val_bce_model.pt", BCE_MONITOR),
}
HEAD_EPOCHS = 5


def local_finetune_optimizer(model, config):
    return torch.optim.AdamW(
        [{"params": [*model.encoder.parameters(), *model.pool.parameters()], "lr": config.backbone_last_stage_learning_rate},
         {"params": model.classifier.parameters(), "lr": config.classifier_learning_rate}],
        lr=config.classifier_learning_rate, weight_decay=config.weight_decay,
    )


def detail_thresholds(scores):
    return {policy: scores[f"val_binary_{policy}_threshold"]
            for policy in ("fixed", "tuned_f1", "tuned", "spec90", "spec95")}


def detail_roster():
    rows, digest = read_dataset("clean_dataset")
    rows = rows.loc[rows.split.isin(("train", "val")) & rows.level.isin((0, 1))]
    distribution = rows.groupby(["split", "level"]).size()
    counts = {split: [int(distribution.get((split, grade), 0)) for grade in (0, 1)] for split in ("train", "val")}
    if counts != {"train": [15477, 1535], "val": [3381, 320]}:
        raise ValueError(f"Unexpected clean_dataset DR0/DR1 roster: {counts}")
    return rows, counts, digest


@torch.no_grad()
def detail_predictions(model, loader, device, *, source_head=None):
    model.eval()
    mean, std = loader.dataset.mean.to(device), loader.dataset.std.to(device)
    logits, labels, names = [], [], []
    for images, target, image_ids in loader:
        images = transfer_detail_inputs(images, device, mean, std)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if source_head is None:
                batch_logits = model(*images).squeeze(1).float()
            else:
                archived_logits = source_head(model.forward_embedding(*images)).float()
                batch_logits = archived_logits[:, 1] - archived_logits[:, 0]
        logits.append(batch_logits.cpu())
        labels.append(target.cpu())
        names.extend(image_ids)
    scores = torch.cat(logits)
    targets = torch.cat(labels)
    if not scores.isfinite().all() or len(set(names)) != len(targets):
        raise ValueError("Expected finite logits and one prediction per validation image.")
    return pd.DataFrame({
        "image": names, "grade": targets.int().numpy(), "dr01_logit": scores.numpy(),
        "p_dr1": scores.double().sigmoid().numpy(),
    })


def detail_metrics(predictions, pos_weight, min_specificity=.90, thresholds=None):
    labels = predictions.grade.to_numpy()
    probabilities = predictions.p_dr1.to_numpy()
    logits = torch.from_numpy(predictions.dr01_logit.to_numpy(dtype="float64", copy=True))
    targets = torch.from_numpy(predictions.grade.to_numpy(dtype="float64", copy=True))
    unweighted_bce = F.binary_cross_entropy_with_logits(logits, targets).item()
    weighted_bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=logits.new_tensor(pos_weight)).item()
    fixed = calculate_binary_metrics(labels, probabilities)
    scores = {
        DR01_AUC_MONITOR: fixed["roc_auc"], DR01_AP_MONITOR: fixed["pr_auc"],
        BCE_MONITOR: unweighted_bce, "val_unweighted_bce": unweighted_bce, "val_weighted_bce": weighted_bce,
    }
    policies = {
        "fixed": ("recall", 0), "tuned_f1": ("f1", 0), "tuned": ("f2", min_specificity),
        "spec90": ("recall", .90), "spec95": ("recall", .95),
    }
    for name, (objective, specificity) in policies.items():
        if name == "fixed" or thresholds is not None:
            point = binary_operating_metrics(labels, probabilities, .5 if name == "fixed" else thresholds[name])
        else:
            point = optimize_binary_threshold(labels, probabilities, objective=objective, min_specificity=specificity)
        scores.update({f"val_binary_{name}_{metric}": value for metric, value in point.items()})
    scores[DR01_F1_MONITOR] = scores["val_binary_tuned_f1_f1"]
    return scores


def run_detail_dr01(output_dir: Path, config=None, augmentation=None):
    config = config or EXPERIMENT_CONFIGS[DETAIL_DR01]
    full_transfer = config.model_name == DETAIL_FINETUNE_1024
    augmentation = augmentation or (DETAIL_1024_AUGMENTATION if full_transfer else DetailAugmentation())
    effective = config.effective_batch_size
    if not 1 <= config.batch_size <= 32 or effective != 32 or effective % config.batch_size:
        raise ValueError("The physical batch must divide the effective batch of 32.")
    finetune = config.model_name == DETAIL_FINETUNE
    if (config.model_name not in DETAIL_EXPERIMENTS or config.checkpoint_monitor != DR01_AUC_MONITOR
            or config.kd_teacher_run or config.local_loss_weight or config.ordinal_loss_weight or config.dr01_loss_weight
            or config.split_learning_rates):
        raise ValueError("Standalone Detail uses only its own DR0/DR1 BCE with ROC-AUC early stopping.")
    if finetune and not HEAD_EPOCHS < config.num_epochs <= 40:
        raise ValueError(f"Detail fine-tuning requires {HEAD_EPOCHS + 1}–40 total epochs.")
    if full_transfer and not 1 <= config.num_epochs <= 40:
        raise ValueError("Detail 1024 fine-tuning allows at most 40 epochs.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Standalone Detail training requires CUDA with native BF16.")
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    set_seed(config.random_seed)
    rows, counts, split_hash = detail_roster()
    train = create_dataloader(rows, "train", config, detail_augmentation=augmentation)
    val = create_dataloader(rows, "val", config, include_names=True)
    if full_transfer:
        model, provenance = load_detail_768_transfer(DETAIL_1024_START_EPOCH, split_hash, device)
        model.classifier[2].p = config.classifier_dropout
    elif finetune:
        model = LensDetailFinetune(config.classifier_dropout)
        source_head, provenance = load_dual_detail(model, split_hash)
    else:
        model = LensDetailDR01(config.classifier_dropout)
    model.to(device)
    model.encoder.to(memory_format=torch.channels_last)
    criterion = DetailDR01Loss(counts["train"]).to(device)
    if finetune:
        reference_loader = create_dataloader(
            rows, "val", replace(config, batch_size=provenance["batch_size"], persistent_workers=False),
            include_names=True,
        )
        print("Replaying the archived local classifier on the DR0/DR1 validation cohort.", flush=True)
        source_head.to(device).eval()
        source_predictions = detail_predictions(model, reference_loader, device, source_head=source_head)
        source_metrics = detail_metrics(source_predictions, criterion.pos_weight.item(), config.min_specificity)
        model.initialize_classifier(source_head)
        model.set_head_only(True)
        del reference_loader, source_head
    if full_transfer:
        optimizer = local_finetune_optimizer(model, config)
    elif finetune:
        optimizer = torch.optim.AdamW(model.classifier.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    else:
        optimizer = create_optimizer(model, config)
    scheduler = None if finetune else torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda epoch: warmup_cosine(epoch, config.warmup_epochs, config.num_epochs),
    )
    scaler = torch.amp.GradScaler(enabled=False)
    selections = {
        name: CheckpointSelection(monitor, config.min_delta_roc_auc, config.early_stopping_patience, config.warmup_epochs)
        for name, (_, monitor) in DETAIL_CHECKPOINTS.items()
    }
    stage_best = {}
    output_dir.mkdir(parents=True, exist_ok=False)
    total, trainable = count_parameters(model)
    metadata = {
        "experiment": config.model_name, "run_id": output_dir.name, "training": asdict(config), "augmentation": asdict(augmentation),
        "data": {"dataset": "clean_dataset", "split_sha256": split_hash, "grade_counts": counts},
        "pos_weight": criterion.pos_weight.item(), "target": "DR1", "classes": [0, 1],
        "pretrained_weights": None, "optimizer": "AdamW", "scheduler": "warmup_cosine", "amp_dtype": "bfloat16",
        "method": training_method(task_checkpoint=finetune or full_transfer),
        "parameters": total, "trainable_parameters": trainable, "selection": DETAIL_CHECKPOINTS,
    }
    if finetune:
        metadata.update(
            pretrained_weights=provenance, scheduler="constant_head_then_cosine",
            stages={"head_epochs": HEAD_EPOCHS, "head_lr": config.learning_rate,
                    "finetune_encoder_mil_lr": config.backbone_last_stage_learning_rate,
                    "finetune_head_lr": config.classifier_learning_rate},
            reference_dr01_auc={"detail_from_scratch": .6278, "lens_tiny_kd_epoch_72": .8146,
                                "dual_local_source": source_metrics[DR01_AUC_MONITOR]},
        )
        (output_dir / "source_validation_metrics.json").write_text(json.dumps(source_metrics, indent=2) + "\n", encoding="utf-8")
        source_predictions.to_csv(output_dir / "source_validation_predictions.csv", index=False)
    elif full_transfer:
        metadata["pretrained_weights"] = provenance
        initial = detail_predictions(model, val, device)
        values = detail_metrics(initial, metadata["pos_weight"], config.min_specificity)
        initial.to_csv(output_dir / "initial_validation_predictions.csv", index=False)
        (output_dir / "initial_validation_metrics.json").write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")
        torch.save({
            "model_name": config.model_name, "classifier_dropout": config.classifier_dropout, "image_size": config.image_size,
            "epoch": 0, "source": provenance, "split_sha256": split_hash, "metrics": values,
            "thresholds": detail_thresholds(values), "model_state_dict": model.state_dict(),
        }, output_dir / "initial_model.pt")
    (output_dir / "config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    history = []
    print(f"Run directory: {output_dir}\nTrainable parameters: {trainable:,} | DR1 pos_weight: {criterion.pos_weight.item():.4f}")
    with SummaryWriter(log_dir=output_dir / "tensorboard") as writer:
        for epoch in range(1, config.num_epochs + 1):
            stage = "head" if finetune and epoch <= HEAD_EPOCHS else "finetune" if finetune else None
            if finetune and epoch == HEAD_EPOCHS + 1:
                model.set_head_only(False)
                optimizer = local_finetune_optimizer(model, config)
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.num_epochs - HEAD_EPOCHS)
                selections["auc"].reset_patience()
            if stage:
                print(f"Stage: {stage}", flush=True)
            report_epoch_start(epoch, config.num_epochs)
            model.train()
            scores = train_one_epoch(
                model, train, criterion, optimizer, scaler, device, amp_dtype=torch.bfloat16,
                accumulation_steps=effective // config.batch_size,
            )
            metrics = detail_metrics(detail_predictions(model, val, device), metadata["pos_weight"], config.min_specificity)
            head_lr = optimizer.param_groups[-1]["lr"]
            scores = {**scores, **metrics, "learning_rate": head_lr}
            if stage:
                scores["learning_rate_head"] = head_lr
                scores["learning_rate_encoder_mil"] = 0.0 if stage == "head" else optimizer.param_groups[0]["lr"]
            elif full_transfer:
                scores["learning_rate_head"] = head_lr
                scores["learning_rate_encoder_mil"] = optimizer.param_groups[0]["lr"]
            if not all(math.isfinite(value) for value in scores.values()):
                raise FloatingPointError(f"Nonfinite DR0/DR1 metrics at epoch {epoch}.")
            for name, value in scores.items():
                writer.add_scalar(name, value, epoch)
            writer.flush()
            history.append({"epoch": epoch, **({"stage": stage} if stage else {}), **scores})
            pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
            report_dr01_metrics(scores)
            for name, (filename, monitor) in DETAIL_CHECKPOINTS.items():
                improved, _ = selections[name].update(scores[monitor], epoch)
                filenames = [filename] if improved else []
                if stage:
                    stage_value = -scores[monitor] if monitor == BCE_MONITOR else scores[monitor]
                    key = (stage, name)
                    if stage_value > stage_best.get(key, -math.inf):
                        stage_best[key] = stage_value
                        filenames.append(f"{stage}_{filename}")
                if filenames:
                    checkpoint = {
                        "model_name": config.model_name, "classifier_dropout": config.classifier_dropout,
                        "epoch": epoch, "checkpoint_monitor": monitor, "split_sha256": split_hash,
                        "metrics": scores, "thresholds": detail_thresholds(scores), "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                    }
                    if stage:
                        checkpoint.update(stage=stage, source=provenance)
                    elif full_transfer:
                        checkpoint.update(source=provenance, image_size=config.image_size)
                    for target in filenames:
                        temporary = output_dir / f"{target}.tmp"
                        torch.save(checkpoint, temporary)
                        temporary.replace(output_dir / target)
                        report_checkpoint(target, monitor, scores[monitor])
            if stage != "head" and selections["auc"].stale_epochs >= config.early_stopping_patience:
                report_early_stopping("DR0/DR1 ROC-AUC")
                break
            if scheduler is not None:
                scheduler.step()


def evaluate_detail_run(output_dir: Path, checkpoint_name: str, predictions_file: Path | None = None, stage=None):
    metadata = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    experiment = metadata["experiment"]
    if experiment not in DETAIL_EXPERIMENTS:
        raise ValueError("Expected a standalone Detail DR0/DR1 run.")
    if stage is not None and (experiment != DETAIL_FINETUNE or stage not in ("head", "finetune")):
        raise ValueError("A stage-specific checkpoint requires the Detail fine-tuning preset.")
    if predictions_file is not None and predictions_file.exists():
        raise FileExistsError(predictions_file)
    rows, _, digest = detail_roster()
    device = torch.device("cuda" if torch.cuda.is_available() and
                          torch.cuda.is_bf16_supported(including_emulation=False) else "cpu")
    filename, monitor = DETAIL_CHECKPOINTS[checkpoint_name]
    if stage:
        filename = f"{stage}_{filename}"
    model, checkpoint = load_detail_dr01(output_dir / filename, device)
    if digest != metadata["data"]["split_sha256"] or digest != checkpoint["split_sha256"]:
        raise ValueError("Validation split does not match the saved run.")
    history = pd.read_csv(output_dir / "history.csv", float_precision="round_trip")
    if stage:
        history = history.loc[history["stage"].eq(stage)]
    best = history.loc[history[monitor].idxmin() if monitor == BCE_MONITOR else history[monitor].idxmax()]
    if (checkpoint["epoch"] != int(best.epoch) or checkpoint["checkpoint_monitor"] != monitor
            or checkpoint.get("model_name") != experiment or (stage and checkpoint.get("stage") != stage)):
        raise ValueError("Selected checkpoint does not match the run history.")
    config = TrainingConfig(**metadata["training"])
    loader = create_dataloader(rows, "val", replace(config, persistent_workers=False), include_names=True)
    predictions = detail_predictions(model, loader, device)
    if predictions_file is not None:
        with predictions_file.open("x", encoding="utf-8", newline="") as stream:
            predictions.to_csv(stream, index=False)
    print(json.dumps(detail_metrics(predictions, metadata["pos_weight"], thresholds=checkpoint["thresholds"]), indent=2))
