"""Plan or sequentially run patient-disjoint LensNet OOF inference."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torch import nn

from scripts.compare_lens_dr01_hierarchy import split
from src.classification.checkpoint_selection import BCE_MONITOR, CheckpointSelection
from src.classification.detail_multitask import DETAIL_MULTITASK_1024, LensDetailMultitask, MultitaskLoss, multitask_optimizer
from src.classification.detail_multitask_data import atomic_save, cohorts, image_loader
from src.classification.presets import EXPERIMENT_CONFIGS, LENS_TINY_CONFIG
from src.classification.probe_detail_severity import grade_counts
from src.classification.result_paths import resolve_result_path, result_run_directory, training_method
from src.classification.train_convnext_tiny_5class import create_grade_model, evaluate_grades, warmup_cosine
from src.classification.train_detail_multitask import predict_heads, train_multitask_epoch, validation_heads
from src.classification.training import count_parameters, create_dataloader, set_seed, train_one_epoch
from src.classification.training_progress import (
    report_checkpoint, report_dr01_metrics, report_early_stopping, report_epoch_start, report_five_class_metrics,
)


def plan_folds(train, folds):
    y = train.level.to_numpy()
    patients = train.patient_id.to_numpy()
    expected = np.bincount(y, minlength=5) / folds
    alternatives = []
    for seed in range(42, 58):
        cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
        parts = [hold for _, hold in cv.split(y, y, patients)]
        counts = np.stack([np.bincount(y[hold], minlength=5) for hold in parts])
        if (counts == 0).any():
            continue
        imbalance = float(np.mean(((counts - expected) / expected) ** 2))
        alternatives.append((imbalance, seed, parts))
    if not alternatives:
        raise ValueError("No patient fold candidate contains all five grades.")
    _, seed, parts = min(alternatives, key=lambda row: row[:2])
    mapping = np.zeros(len(train), dtype=int)
    for fold, held in enumerate(parts, 1):
        mapping[held] = fold
    if not np.all(mapping > 0) or train.assign(fold=mapping).groupby("patient_id").fold.nunique().max() != 1:
        raise ValueError("Invalid patient-level OOF plan.")
    return mapping, seed


def fold_rosters(train, mapping, fold, seed):
    rest = train.loc[mapping != fold].reset_index(drop=True)
    fit, monitor = next(split(rest.level.to_numpy(), rest.patient_id.to_numpy(), np.arange(len(rest)), 10, seed + fold))
    groups = (rest.iloc[fit], rest.iloc[monitor], train.loc[mapping == fold])
    if sum(part.patient_id.nunique() for part in groups) != train.patient_id.nunique():
        raise ValueError("Patients overlap across fit, patience and OOF prediction.")
    return groups


@torch.inference_mode()
def global_predictions(model, loader, device):
    model.eval()
    chunks = []
    for images, y, names in loader:
        with torch.autocast(device.type, dtype=torch.bfloat16):
            scores = model(images.to(device, non_blocking=True)).float()
        frame = pd.DataFrame(scores.cpu().numpy(), columns=[f"global_z{i}" for i in range(5)])
        frame["image"] = [Path(name).stem for name in names]
        frame["grade"] = y.numpy()
        chunks.append(frame)
    result = pd.concat(chunks).set_index("image")
    if not result.index.is_unique or not np.isfinite(result.to_numpy()).all():
        raise ValueError("Invalid OOF global scores.")
    return result


def loader(rows, config, branch, *, fit=False):
    if branch == "detail":
        return image_loader(rows, batch_size=config.batch_size, workers=config.num_workers, augmentation=fit,
                            shuffle=fit, seed=config.dataloader_seed, persistent_workers=False)
    # All rows originate in clean_dataset train; the local loader flag disables augmentation for inference.
    split_name = "train" if fit else "val"
    return create_dataloader(rows.assign(split=split_name), split_name, config, use_grade_labels=True, include_names=True)


def run_branch(directory, branch, rosters, settings, fold, *, device="cuda"):
    directory.mkdir(parents=True, exist_ok=True)
    fit, monitor, oof = rosters
    device = torch.device(device)
    epochs = settings[f"{branch}_epochs"]
    seed = settings["fold_seed"] + 1000 * fold + (100 if branch == "detail" else 0)
    set_seed(seed)
    detail = branch == "detail"
    if detail:
        config = replace(EXPERIMENT_CONFIGS[DETAIL_MULTITASK_1024], learning_rate=3e-4, classifier_learning_rate=3e-4,
                         backbone_last_stage_learning_rate=1e-4)
        model = LensDetailMultitask(config.classifier_dropout).to(device, memory_format=torch.channels_last)
        objective = MultitaskLoss(grade_counts(fit)).to(device)
        optimizer = multitask_optimizer(model, config)
        predict = predict_heads
    else:
        config = replace(LENS_TINY_CONFIG, preprocessed=True)
        model = create_grade_model(False, model_name=config.model_name, config=config).to(device, memory_format=torch.channels_last)
        weight = torch.tensor(grade_counts(fit), dtype=torch.float32, device=device).rsqrt()
        objective = nn.CrossEntropyLoss(weight=weight / weight.mean())
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
        predict = global_predictions
    config = replace(config, num_workers=settings["workers"], dataloader_seed=seed, persistent_workers=False)
    warmup = min(3, epochs - 1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: warmup_cosine(epoch, warmup, epochs))
    patience = CheckpointSelection(BCE_MONITOR, 1e-4, 8, warmup)
    path = directory / "state.pt"
    scaler = torch.amp.GradScaler(enabled=False)
    history, best_state, stopped = [], None, False
    identity = {"settings": settings, "branch": branch, "fold": fold, "fit_ids": fit.image.tolist(),
                "monitor_ids": monitor.image.tolist(), "oof_ids": oof.image.tolist()}
    if path.exists():
        saved = torch.load(path, weights_only=True, map_location="cpu")
        if saved["identity"] != identity:
            raise ValueError(f"Different fold or configuration for {path}")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history, best_state = saved["history"], saved["best_state"]
        for item in history:
            _, stopped = patience.update(item["val_loss"], item["epoch"])
        print(f"Resume fold {fold} {branch} from epoch {len(history)}", flush=True)
    monitor_loader = loader(monitor, config, branch)
    for epoch in range(len(history) + 1, epochs + 1) if not stopped else ():
        set_seed(seed + epoch)
        train_loader = loader(fit, replace(config, dataloader_seed=seed + epoch), branch, fit=True)
        report_epoch_start(epoch, epochs, count_parameters(model)[1])
        model.train()
        if detail:
            mean, std = train_loader.dataset.mean.to(device), train_loader.dataset.std.to(device)
            train_bce = train_multitask_epoch(
                model, train_loader, objective, optimizer, device, mean, std, config.effective_batch_size // config.batch_size,
            )
            train_loss = float(train_bce[1] + .5 * train_bce[3])
        else:
            train_loss = train_one_epoch(model, train_loader, objective, optimizer, scaler, device, amp_dtype=torch.bfloat16,
                                         accumulation_steps=config.effective_batch_size // config.batch_size)
        if detail:
            metrics = validation_heads(predict(model, monitor_loader, device), objective, config.min_specificity)
            val_loss = metrics["val_unweighted_bce"] + .5 * metrics["val_severity_unweighted_bce"]
            metrics.update(train_weighted_bce=float(train_bce[1]), train_unweighted_bce=float(train_bce[0]))
            report_dr01_metrics(train_loss, val_loss, metrics)
        else:
            metrics = evaluate_grades(model, monitor_loader, device, reporting_min_specificity=config.min_specificity)
            val_loss = metrics["val_5class_ce"]
            metrics["val_accuracy"] = metrics["val_5class_accuracy"]
            report_five_class_metrics({**metrics, "train_loss": train_loss})
        stats = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, **metrics}
        improved, stopped = patience.update(val_loss, epoch)
        if improved:
            best_state = {k: v.detach().to(device="cpu", copy=True) for k, v in model.state_dict().items()}
        history.append(stats)
        scheduler.step()
        atomic_save({"identity": identity, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "history": history, "best_state": best_state}, path)
        if improved:
            report_checkpoint(path, "inner_holdout_loss", val_loss)
        pd.DataFrame(history).to_csv(directory / "history.csv", index=False)
        if stopped:
            report_early_stopping("inner_holdout_loss", epoch=epoch, best=patience.best)
            break
    model.load_state_dict(best_state)
    frame = predict(model, loader(oof, config, branch), device)
    expected = oof.set_index("image")
    if set(frame.index) != set(expected.index) or not frame.grade.eq(expected.level.reindex(frame.index)).all():
        raise ValueError("OOF predictions differ from the held-out roster.")
    frame["patient_id"] = expected.patient_id.reindex(frame.index)
    frame["fold"] = fold
    return frame


def create_plan(train, digest, args):
    mapping, seed = plan_folds(train, args.folds)
    settings = {"split_sha256": digest, "folds": args.folds, "fold_seed": seed, "workers": args.workers,
                "global_epochs": args.global_epochs, "detail_epochs": args.detail_epochs,
                "initialization": "random; no EyePACS checkpoints or KD teacher", "version": 1}
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    setting_path = output / "plan.json"
    if setting_path.exists() and json.loads(setting_path.read_text(encoding="utf-8")) != settings:
        raise ValueError("Choose a separate output directory for a different OOF plan.")
    manifests = []
    for fold in range(1, args.folds + 1):
        rosters = fold_rosters(train, mapping, fold, seed)
        row = {"fold": fold}
        for name, cohort in zip(("fit", "monitor", "oof"), rosters, strict=True):
            row.update({name: len(cohort), f"{name}_patients": cohort.patient_id.nunique(),
                        **{f"{name}_dr{i}": n for i, n in enumerate(grade_counts(cohort))}})
        manifests.append(row)
    table = pd.DataFrame(manifests)
    table.to_csv(output / "fold_counts.csv", index=False)
    train[["image", "patient_id", "level"]].assign(fold=mapping).to_csv(output / "oof_folds.csv", index=False)
    setting_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(table.to_string(index=False), flush=True)
    hours = table.fit.sum() * (args.detail_epochs / 89.7 + args.global_epochs / 267.95) / 3600
    print(f"GPU floor {hours:.2f} h plus disk, augmentation, inner validation and OOF prediction", flush=True)
    return settings, mapping


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=int, choices=(3, 5), default=3)
    parser.add_argument("--global-epochs", type=int)
    parser.add_argument("--detail-epochs", type=int)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true", help="Train the planned folds and resume existing epoch checkpoints.")
    args = parser.parse_args()
    args.output = resolve_result_path(args.output) if args.output else result_run_directory(
        training_method(hierarchy=True), "lens_hem", f"oof_{args.folds}fold"
    )
    print(f"Output directory: {args.output}", flush=True)
    args.global_epochs = args.global_epochs if args.global_epochs is not None else (12 if args.folds == 3 else 30)
    args.detail_epochs = args.detail_epochs if args.detail_epochs is not None else (12 if args.folds == 3 else 25)
    if min(args.global_epochs, args.detail_epochs) < 1 or args.workers < 0:
        parser.error("Provide positive epoch counts and a nonnegative worker count.")
    torch.set_num_threads(2)
    rosters, digest = cohorts()
    train = rosters["train"]
    settings, mapping = create_plan(train, digest, args)
    if not args.execute:
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("The OOF queue requires native CUDA BF16.")
    torch.backends.cudnn.benchmark = False
    results = []
    for fold in range(1, args.folds + 1):
        directory = args.output / f"fold_{fold:02d}"
        rosters = fold_rosters(train, mapping, fold, settings["fold_seed"])
        expected = rosters[2].set_index("image")
        frames = []
        for branch in ("global", "detail"):
            path = directory / branch / "oof.csv.gz"
            if not path.is_file():
                frame = run_branch(directory / branch, branch, rosters, settings, fold)
                temporary = path.with_suffix(".tmp")
                frame.to_csv(temporary, compression="gzip")
                temporary.replace(path)
            frame = pd.read_csv(path, dtype={"image": str, "patient_id": str}).set_index("image")
            if (not frame.index.is_unique or set(frame.index) != set(expected.index) or not frame.fold.eq(fold).all()
                    or not frame.grade.eq(expected.level.reindex(frame.index)).all()
                    or not frame.patient_id.eq(expected.patient_id.reindex(frame.index)).all()):
                raise ValueError(f"OOF cache mismatch: {path}")
            frames.append(frame)
        results.append(frames[0].join(frames[1].drop(columns=["patient_id", "grade", "fold"]), validate="one_to_one"))
    combined = pd.concat(results)
    if not combined.index.is_unique or set(combined.index) != set(train.image):
        raise ValueError("OOF must cover each train image exactly once.")
    labels = combined[[f"global_z{i}" for i in range(5)]].to_numpy().argmax(axis=1)
    combined = combined.assign(global_label=labels, routed=labels < 2,
                               dr01_label=combined.p_dr1.ge(.5), severity_label=combined.p_severity.ge(.5))
    temporary = args.output / "train_oof.csv.gz.tmp"
    combined.reindex(train.image).to_csv(temporary, compression="gzip")
    temporary.replace(args.output / "train_oof.csv.gz")


if __name__ == "__main__":
    main()
