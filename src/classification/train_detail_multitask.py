"""Fine-tune a shared Detail specialist and select hard routing on validation only."""
from dataclasses import asdict
from itertools import islice
import json

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from scripts.compare_lens_dr01_hierarchy import split
from src.classification.checkpoint_selection import DR01_AUC_MONITOR, CheckpointSelection
from src.classification.detail_data import DETAIL_1024_AUGMENTATION, transfer_detail_inputs
from src.classification.detail_multitask import DetailLogits, MultitaskLoss, multitask_optimizer
from src.classification.detail_multitask_data import ARCHIVE, GLOBAL_SHA, LOCAL_SHA, PROBES, atomic_save, cohorts
from src.classification.detail_multitask_data import image_loader, source_model, validation_archive
from src.classification.detail_multitask_eval import fit_thresholds, hierarchy_metrics, nested_selection
from src.classification.probe_detail_severity import grade_counts, severity_metrics
from src.classification.result_paths import training_method
from src.classification.train_convnext_tiny_5class import warmup_cosine
from src.classification.train_detail_dr01 import detail_metrics
from src.classification.training import set_seed
from src.classification.training_progress import (
    TrainingProgress, report_checkpoint, report_dr01_metrics, report_early_stopping, report_epoch_start,
)


CHECKPOINTS = {
    "val_dr01_roc_auc": "best_model.pt",
    "val_dr01_pr_auc": "best_pr_auc_model.pt",
    "val_binary_tuned_f2": "best_tuned_f2_model.pt",
    "hierarchy_macro_f1": "best_hierarchy_macro_f1_model.pt",
    "hierarchy_dr1_f1": "best_hierarchy_dr1_f1_model.pt",
}


def train_window(model, batches, criterion, optimizer, device, mean, std, on_batch=None):
    batch_pair_counts = [int((grades < 2).sum()) for _, grades, _ in batches]
    pair_count = sum(batch_pair_counts)
    batch_count = sum(grades.numel() for _, grades, _ in batches)
    bce = torch.zeros(4, device=device)
    optimizer.zero_grad(set_to_none=True)
    for (images, grades, _), micro_pair in zip(batches, batch_pair_counts, strict=True):
        inputs = transfer_detail_inputs(images, device, mean, std)
        grades = grades.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            logits = model.forward_heads(*inputs)
        sums = criterion.sums(logits, grades)
        criterion.combine(sums, pair_count, batch_count).backward()
        with torch.no_grad():
            early = grades < 2
            pair_bce = F.binary_cross_entropy_with_logits(
                logits.dr01[early], (grades[early] == 1).float(), reduction="sum",
            )
            severity_bce = F.binary_cross_entropy_with_logits(
                logits.severity, (grades >= 2).float(), reduction="sum",
            )
            bce += torch.stack((pair_bce, sums.dr01, severity_bce, sums.severity))
            if on_batch is not None:
                on_batch(sums, micro_pair, grades.numel())
    optimizer.step()
    return bce, pair_count, batch_count


def train_multitask_epoch(model, loader, criterion, optimizer, device, mean, std, accumulation):
    bce = torch.zeros(4, device=device)
    train_pair = train_all = 0
    weighted_pair = weighted_severity = 0.0
    with TrainingProgress(len(loader)) as progress:
        def report_batch(sums, pair_count, batch_count):
            nonlocal weighted_pair, weighted_severity, train_pair, train_all
            pair, severity = torch.stack(sums).tolist()
            weighted_pair += pair
            weighted_severity += severity
            train_pair += pair_count
            train_all += batch_count
            progress.update(weighted_pair / max(train_pair, 1) + criterion.severity_weight * weighted_severity / train_all)

        iterator = iter(loader)
        while batches := list(islice(iterator, accumulation)):
            sums, _, _ = train_window(model, batches, criterion, optimizer, device, mean, std, report_batch)
            bce += sums
    return bce.cpu().numpy() / [max(train_pair, 1), max(train_pair, 1), train_all, train_all]


@torch.no_grad()
def predict_heads(model, loader, device):
    model.eval()
    mean, std = loader.dataset.mean.to(device), loader.dataset.std.to(device)
    batches = []
    for views, grades, names in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16):
            pair, severity = model.forward_heads(*transfer_detail_inputs(views, device, mean, std))
        batches.append(pd.DataFrame({"image": list(names), "grade": grades.numpy(),
                                     "dr01_logit": pair.cpu().numpy(), "severity_logit": severity.cpu().numpy(),
                                     "p_dr1": pair.double().sigmoid().cpu().numpy(),
                                     "p_severity": severity.double().sigmoid().cpu().numpy()}))
    frame = pd.concat(batches).set_index("image", verify_integrity=True)
    if not np.isfinite(frame.to_numpy()).all():
        raise FloatingPointError("Non-finite local validation predictions.")
    return frame


def validation_heads(predictions, criterion, min_specificity):
    early = predictions.grade.lt(2)
    scores = detail_metrics(predictions.loc[early], criterion.dr01_pos_weight.item(), min_specificity)
    sev = torch.tensor(predictions.severity_logit.to_numpy(), device=criterion.severity_pos_weight.device)
    targets = torch.tensor(~early.to_numpy(), device=sev.device, dtype=torch.float32)
    return {
        **scores,
        "val_severity_unweighted_bce": F.binary_cross_entropy_with_logits(sev, targets).item(),
        "val_severity_weighted_bce": F.binary_cross_entropy_with_logits(
            sev, targets, pos_weight=criterion.severity_pos_weight,
        ).item(),
    }


def initialized_model(digest, probe_dir):
    kind = "mlp"
    probe = torch.load(probe_dir / f"severity_{kind}.pt", weights_only=True, map_location="cpu")
    if (probe["source_sha256"], probe["split_sha256"], probe["kind"]) != (LOCAL_SHA, digest, kind):
        raise ValueError("The frozen probe does not belong to this source checkpoint and split.")
    model = source_model(digest, kind=kind)
    model.severity.load_state_dict(probe["state_dict"], strict=True)
    model.unfreeze_for_finetune()
    return model


def run_detail_multitask(output, config, probe_dir=PROBES):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("The multitask preset requires CUDA BF16.")
    if not 1 <= config.num_epochs <= 40 or 32 % config.batch_size:
        raise ValueError("Use up to 40 epochs and a physical batch size that divides 32.")
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    set_seed(config.random_seed)
    device = torch.device("cuda")
    rosters, digest = cohorts()
    model = initialized_model(digest, probe_dir).to(device)
    archive = validation_archive(rosters["val"], digest)
    y = archive.grade.to_numpy()
    global_logits = archive[[f"z{i}" for i in range(5)]].to_numpy()
    routed = archive.global_label.to_numpy() < 2
    baseline = archive.hierarchy_1024.to_numpy()

    # Use one patient fold of train for patience, separate from validation-based checkpoint selection.
    train = rosters["train"]
    fit_ids, stop_ids = next(split(train.level.to_numpy(), train.patient_id.to_numpy(),
                                  np.arange(len(train)), 10, config.random_seed))
    fit, stop = train.iloc[fit_ids], train.iloc[stop_ids]
    loader_args = dict(batch_size=config.batch_size, workers=config.num_workers, seed=config.random_seed,
                       prefetch_factor=config.prefetch_factor, persistent_workers=config.persistent_workers)
    train_loader = image_loader(fit, **loader_args, augmentation=True, shuffle=True)
    stop_loader = image_loader(stop, **loader_args)
    val_loader = image_loader(rosters["val"], **loader_args)
    mean, std = train_loader.dataset.mean.to(device), train_loader.dataset.std.to(device)
    counts = grade_counts(fit)
    criterion = MultitaskLoss(counts).to(device)
    optimizer = multitask_optimizer(model, config)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda epoch: warmup_cosine(epoch, config.warmup_epochs, config.num_epochs),
    )
    output.mkdir(parents=True, exist_ok=False)
    models = output / "epochs"
    models.mkdir()
    metadata = {
        "experiment": config.model_name, "run_id": output.name,
        "method": training_method(task_checkpoint=True, hierarchy=True, frozen_source=True),
        "training": asdict(config), "augmentation": asdict(DETAIL_1024_AUGMENTATION), "amp_dtype": "bfloat16",
        "sources": {"local_sha256": LOCAL_SHA, "global_sha256": GLOBAL_SHA, "probe_dir": str(probe_dir)},
        "split_sha256": digest, "train_fit_counts": counts, "train_stop_counts": grade_counts(stop),
        "val_counts": grade_counts(rosters["val"]), "severity_kind": model.severity_kind,
        "dr01_pos_weight": criterion.dr01_pos_weight.item(), "severity_pos_weight": criterion.severity_pos_weight.item(),
        "severity_weight": criterion.severity_weight, "early_stopping_monitor": "train_holdout_dr01_roc_auc",
    }
    (output / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    stop[["image", "patient_id", "level"]].to_csv(output / "train_patience_holdout.csv", index=False)
    history, candidates, candidate_logits, best = [], {}, {}, {}
    patience = CheckpointSelection(DR01_AUC_MONITOR, config.min_delta_roc_auc,
                                   config.early_stopping_patience, config.warmup_epochs)
    accumulation = 32 // config.batch_size
    with SummaryWriter(str(output / "tensorboard")) as writer:
        for epoch in range(1, config.num_epochs + 1):
            report_epoch_start(epoch, config.num_epochs)
            model.train()
            train_bce = train_multitask_epoch(model, train_loader, criterion, optimizer, device, mean, std, accumulation)
            stop_scores = validation_heads(predict_heads(model, stop_loader, device), criterion, config.min_specificity)
            stop_auc = stop_scores[DR01_AUC_MONITOR]
            val = predict_heads(model, val_loader, device).loc[archive.index]
            heads = validation_heads(val, criterion, config.min_specificity)
            pair, severity = val.p_dr1.to_numpy(), val.p_severity.to_numpy()
            local_logits = (val.dr01_logit.to_numpy(), val.severity_logit.to_numpy())
            severity_scores = severity_metrics(y, severity, routed)
            hierarchy, fitted = {}, {}
            for name in ("macro_f1", "dr1_f1"):
                thresholds = fit_thresholds(y, global_logits, pair, severity, objective=name)
                result = hierarchy_metrics(y, global_logits, pair, severity, thresholds, baseline, head_logits=local_logits)[-1]
                hierarchy.update({f"{name}_fit_{k}": value for k, value in result.items()})
                fitted[name] = dict(zip(("dr01_threshold", "severity_threshold"), thresholds, strict=True))
            stats = {
                "epoch": epoch, **heads,
                **{k: float(value) for k, value in zip(
                    ("train_dr01_bce", "train_dr01_weighted_bce", "train_severity_bce", "train_severity_weighted_bce"),
                    train_bce, strict=True,
                )},
                "train_total_loss": float(train_bce[1] + criterion.severity_weight * train_bce[3]),
                "train_holdout_dr01_roc_auc": stop_auc,
                **{f"lr_{k}": group["lr"] for k, group in zip(
                    ("encoder_mil", "dr01", "severity"), optimizer.param_groups, strict=True,
                )},
                **{f"val_severity_{cohort}_{key}": values[key] for cohort, values in severity_scores.items()
                   for key in ("roc_auc", "pr_auc")},
                **{f"val_severity_{cohort}_{point}_{key}": values[point][key]
                   for cohort, values in severity_scores.items() for point in ("spec90", "spec95")
                   for key in ("threshold", "recall", "specificity", "fn", "fp")},
                **{f"hierarchy_{key}": value for key, value in hierarchy.items()},
                "hierarchy_macro_f1": hierarchy["macro_f1_fit_macro_f1"],
                "hierarchy_dr1_f1": hierarchy["dr1_f1_fit_dr1_f1"],
            }
            checkpoint = {
                "model_state_dict": model.state_dict(), "epoch": epoch, "image_size": 1024,
                "model_name": config.model_name, "split_sha256": digest, "source_sha256": LOCAL_SHA,
                "classifier_dropout": model.classifier[2].p, "severity_kind": model.severity_kind, "metrics": stats,
                "exploratory_full_validation_thresholds": fitted,
            }
            tag = f"epoch_{epoch:02d}"
            candidates[tag] = (pair, severity)
            candidate_logits[tag] = local_logits
            report_dr01_metrics({**stats, "train_weighted_bce": stats["train_dr01_weighted_bce"],
                                 "train_unweighted_bce": stats["train_dr01_bce"]})
            atomic_save(checkpoint, models / f"{tag}.pt")
            report_checkpoint(f"epochs/{tag}.pt", "hierarchy_macro_f1", stats["hierarchy_macro_f1"])
            for monitor, filename in CHECKPOINTS.items():
                if stats[monitor] > best.get(monitor, -np.inf):
                    atomic_save({**checkpoint, "checkpoint_monitor": monitor}, output / filename)
                    best[monitor] = stats[monitor]
                    report_checkpoint(filename, monitor, stats[monitor])
            val.to_csv(models / f"{tag}_validation.csv.gz")
            history.append(stats)
            pd.DataFrame(history).to_csv(output / "history.csv", index=False)
            for key, value in stats.items():
                writer.add_scalar(key, value, epoch)
            writer.flush()
            if patience.update(stop_auc, epoch)[1]:
                report_early_stopping("train holdout DR0/DR1 ROC-AUC")
                break
            schedule.step()

    selected, folds, oof = nested_selection(archive, candidates, candidate_logits=candidate_logits)
    selected["deployment"]["filename"] = f"epochs/{selected['deployment']['checkpoint']}.pt"
    (output / "selection.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    folds.to_csv(output / "fold_thresholds.csv", index=False)
    oof.to_csv(output / "validation_oof.csv.gz")
    references = pd.read_csv(ARCHIVE / "comparison_metrics.csv")
    mask = references.protocol.eq("reference") | (
        references.protocol.eq("fixed_checkpoint_threshold") & references.variant.isin(("local17_fixed_05", "ep15_fixed_05"))
    )
    specialist = selected["nested_heads_oof"]["dr01"]
    comparison = {"protocol": "oof", "variant": "multitask_nested_oof", **selected["nested_oof"],
                  "specialist_roc_auc": specialist["roc_auc"], "specialist_pr_auc": specialist["pr_auc"]}
    pd.concat((references.loc[mask], pd.DataFrame([comparison])), ignore_index=True).to_csv(
        output / "comparison_metrics.csv", index=False,
    )
    print(f"Results saved to {output}", flush=True)
