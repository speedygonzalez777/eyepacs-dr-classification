"""Train the two controlled Detail variants with matching EyePACS update budgets."""
from dataclasses import asdict
from itertools import islice
import math

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import torch

from src.classification import detail_joint as task
from src.classification.detail_joint import DEVICE, EXPERIMENTS, GRAD_KEYS, MONITOR
from src.classification.grade_metrics import dr01_metrics
from src.classification.grade_resume import (
    capture_rng, commit_epoch, initialize_run, load_run, repair_epoch, restore_rng,
    save_checkpoint, write_run_metadata,
)
from src.classification.train_detail_lesions import accumulate, localization_scores
from src.classification.train_detail_dr01 import detail_metrics
from src.classification.train_detail_repool import objective, scores
from src.classification.training_progress import (
    TrainingProgress, report_dr01_metrics, report_early_stopping, report_epoch_start,
    report_five_class_metrics,
)


BEST = "best_dr01_ap_model.pt"
EXPORT = "detail_classifier.pt"


def experiment(arm, cfg):
    if isinstance(cfg, task.DR01ScratchProtocol):
        return task.DR01_EXPERIMENTS[arm]
    return (task.SCRATCH_EXPERIMENTS if isinstance(cfg, task.ScratchProtocol) else EXPERIMENTS)[arm]


def run_directory(arm, pair, cfg):
    root = task.DR01_ROOT if isinstance(cfg, task.DR01ScratchProtocol) else task.ROOT
    return (task.WORK / "smoke" if cfg.smoke else root) / experiment(arm, cfg) / pair


def metadata(arm, pair, cfg, digest, initial):
    result = dict(detail_joint_version=1, experiment=experiment(arm, cfg), arm=arm, run_id=pair,
                training=asdict(cfg), initial_sha256=initial, resume_training=True,
                data=dict(split_sha256=digest, source_sha256=task.LOCAL_SHA, readout_sha256=task.POOL_SHA,
                          ddr_manifest=task.MANIFEST if arm == "multitask" else None,
                          ddr_head_sha256=task.DDR_SHA if arm == "multitask" else None),
                preprocessing="crop_clahe_resize_1024_with_support",
                augmentation=asdict(task.DETAIL_1024_AUGMENTATION),
                criterion="ce5 + .5 ce01 + .25 ce23", frozen_bn_stats=True, precision="cuda_bf16",
                monitor=MONITOR, selection="highest AP01, earliest tie", fixed_budget=True)
    if isinstance(cfg, task.ScratchProtocol):
        result.update(frozen_bn_stats=False, fixed_budget=False, initialization="random",
                      batch_norm="domain-specific running statistics, shared affine")
        for field in ("source_sha256", "readout_sha256", "ddr_head_sha256"):
            result["data"][field] = None
    if isinstance(cfg, task.DR01ScratchProtocol):
        result.update(eye_grades=[0, 1], criterion="unweighted BCE on logit(DR1) - logit(DR0)")
    return result


def stopping_epoch(history, cfg):
    if not isinstance(cfg, task.ScratchProtocol):
        return None
    best = -math.inf
    improved_at = 0
    for row in history:
        epoch = row["epoch"]
        if row[MONITOR] > best + cfg.min_delta:
            best, improved_at = row[MONITOR], epoch
        if epoch >= cfg.minimum_epochs and epoch - improved_at >= cfg.patience:
            return epoch
    return None


def train_epoch(model, aux, optimizer, eyes, external, cfg, epoch, norm):
    eyes.sampler.epoch = epoch
    if aux is not None:
        aux.train()
        external.sampler.epoch = epoch
    model.train()
    it = iter(eyes)
    loc = iter(external) if external is not None else None
    records = []
    running, seen = 0., 0
    with TrainingProgress(len(eyes)) as progress:
        def update_bar(count, value, window_size):
            nonlocal running, seen
            running += float(value) * window_size
            seen += count
            progress.update(running / seen)

        while window := list(islice(it, cfg.effective//cfg.batch)):
            batch = next(loc) if loc is not None else None
            records.append(task.update(model, aux, optimizer, window, batch, norm, cfg,
                                       cfg.seed+100000*epoch+len(records), update_bar))
    if (seen != len(eyes.dataset) or len(records) != math.ceil(seen/cfg.effective)
            or (external is not None and len(records) != len(external))):
        raise RuntimeError("Training budget mismatch")
    stats = pd.DataFrame(records)
    loss = float(np.average(stats.ce, weights=stats.images))
    result = dict(eye_images=seen, optimizer_steps=len(stats), train_loss=running/seen)
    if isinstance(cfg, task.DR01ScratchProtocol):
        dr0, dr1 = eyes.dataset.labels.bincount(minlength=2).tolist()
        result.update(train_weighted_bce=loss, train_unweighted_bce=loss, eye_dr0=dr0, eye_dr1=dr1)
    else:
        result["train_5class_ce"] = loss
    result["train_classification_loss"] = result["train_loss"]
    if aux is not None:
        if (stats.ratio.max() > cfg.target+1e-5 or stats.stage_max.max() > cfg.stage_cap+1e-5
                or stats.ratio.max() <= 0):
            raise RuntimeError("Invalid shared gradient budget")
        result["ddr_patches"] = len(stats)*cfg.ddr_batch
        result["train_localization_loss"] = float(stats.localization_loss.mean())
        result["train_weighted_localization"] = float((stats.localization_loss*stats.weight).mean())
        for key in GRAD_KEYS:
            result["grad_"+key] = float(stats[key].mean())
        result["max_grad_ratio"] = float(stats.ratio.max())
        result["max_stage_ratio"] = float(stats.stage_max.max())
        result["grad_weight_median"] = float(stats.weight.median())
    if not all(math.isfinite(x) for x in result.values()):
        raise FloatingPointError("Nonfinite training result")
    return result


def dr01_scores(labels, margins):
    result = dr01_metrics(labels, margins, "val")
    result["val_dr1_f1"] = float(f1_score(labels, margins > 0, zero_division=0))
    return result


@torch.inference_mode()
def validate_eye(model, loader, norm):
    model.eval()
    logits, labels, order = [], [], []
    for rgb, mask, target, indices in loader:
        x = task.specialist_normalize(rgb.to(DEVICE, non_blocking=True), *norm)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits.append(model(x, mask.to(DEVICE, non_blocking=True)).cpu())
        labels.append(target)
        order.extend(indices.tolist())
    z, y = torch.cat(logits), torch.cat(labels)
    if (order != list(range(len(loader.dataset))) or not torch.equal(y, loader.dataset.labels)
            or not torch.isfinite(z).all()):
        raise ValueError("Invalid validation logits or sequence")
    if model.dr01:
        margins = task.dr01_margin(z)
        predictions = pd.DataFrame(dict(grade=y.numpy(), dr01_logit=margins.numpy(),
                                        p_dr1=margins.double().sigmoid().numpy()))
        result = detail_metrics(predictions, pos_weight=1.)
        result.update(dr01_scores(y.numpy(), margins.numpy()))
        result["val_classification_loss"] = result["val_unweighted_bce"]
    else:
        result = scores(z, y)
        result["val_classification_loss"] = float(objective(z, y)[0])
    return result, z


@torch.inference_mode()
def validate_ddr(aux, loader):
    aux.eval()
    hist = np.zeros((4, 2, 65536), np.int64)
    loss = 0.
    with task.ddr_bn_context(aux, False):
        for batch in loader:
            value, logits, truth, valid = task.localization(aux, batch)
            loss += float(value)*len(logits)
            accumulate(hist, *(x[:, :, 4:-4, 4:-4] for x in (logits, truth, valid)))
    if not math.isfinite(loss):
        raise FloatingPointError("Invalid DDR loss")
    return dict(val_localization_loss=loss/len(loader.dataset), **localization_scores(hist, "ddr_val"))


def restore(state, run, meta, model, aux, opt):
    ck = state["checkpoint"]
    history = state["history"]
    if (ck["run_id"] != run.name or ck["experiment"] != meta["experiment"] or ck["data"] != meta["data"]
            or len(history) != ck["epoch"] or history[-1] != ck["metrics"]
            or (aux is not None) != ("localization_state" in state)):
        raise ValueError("Incompatible joint checkpoint")
    model.load_state_dict(ck["model_state_dict"], strict=True)
    if aux is not None:
        task.restore_head(aux, state["localization_state"])
        if hasattr(aux, "ddr_bn"):
            aux.ddr_bn.restore(state["ddr_bn"])
    opt.load_state_dict(state["optimizer_state_dict"])
    restore_rng(state["rng"], DEVICE)
    repair_epoch(run, state)
    return history


def load_classifier(path, device="cpu"):
    artifact = torch.load(path, map_location="cpu", weights_only=True)
    name = artifact["experiment"]
    scratch = {*task.SCRATCH_EXPERIMENTS.values(), *task.DR01_EXPERIMENTS.values()}
    expected_source = None if name in scratch else task.LOCAL_SHA
    if artifact["source_sha256"] != expected_source or name not in {*EXPERIMENTS.values(), *scratch}:
        raise ValueError("Invalid exported classifier")
    model = task.DetailGrades(dr01=name in task.DR01_EXPERIMENTS.values())
    model.load_state_dict(artifact["model_state_dict"], strict=True)
    return model.eval().to(device, memory_format=torch.channels_last), artifact


def export(run, meta, history, frame):
    best = torch.load(run/BEST, map_location="cpu", weights_only=True)
    expected = max(history, key=lambda row: row[MONITOR])
    if (best["metrics"] != expected or best["epoch"] != expected["epoch"] or
            best["checkpoint_monitor"] != MONITOR or best["run_id"] != run.name or
            best["data"] != meta["data"] or best["experiment"] != meta["experiment"]):
        raise ValueError("Selection does not match history")
    z = best["validation_logits"]
    dr01 = meta["experiment"] in task.DR01_EXPERIMENTS.values()
    if z.shape != (len(frame), 2 if dr01 else 5) or not z.isfinite().all():
        raise ValueError("Invalid prediction shape")
    artifact = dict(run_id=run.name, experiment=meta["experiment"], source_sha256=meta["data"]["source_sha256"],
                    split_sha256=meta["data"]["split_sha256"], epoch=best["epoch"], metrics=expected,
                    model_state_dict=best["model_state_dict"], smoke=meta["training"]["smoke"])
    save_checkpoint(run/EXPORT, artifact)
    pred = frame[["image", "patient_id", "level"]].copy()
    pred["grade"] = z.argmax(1).numpy()
    pred["margin01"] = task.dr01_margin(z).numpy()
    if not dr01:
        pred["margin23"] = (z[:, 3]-z[:, 2]).numpy()
    temp = run/"validation_predictions.tmp"
    pred.to_csv(temp, index=False)
    temp.replace(run/"validation_predictions.csv")


def train(arm, pair, cfg, *, until=None):
    if until is not None and (not cfg.smoke or not 1 <= until < cfg.epochs):
        raise ValueError("Partial runs reserved for smoke tests")
    joint = arm == "multitask"
    dr01 = isinstance(cfg, task.DR01ScratchProtocol)
    task.setup(cfg.seed)
    rows, folds, digest = task.inputs(cfg.smoke, verify=joint and not cfg.smoke, with_ddr=joint, dr01=dr01)
    model, aux, initial = task.initialize(digest, joint, cfg)
    opt = task.optimizer_for(model, aux, cfg)
    run = run_directory(arm, pair, cfg)
    meta = metadata(arm, pair, cfg, digest, initial)
    history = []
    if run.exists():
        saved, state, repair = load_run(run)
        if saved != meta:
            raise ValueError("Changed inputs or configuration for this run")
        if repair:
            write_run_metadata(run, saved)
        if state is not None:
            history = restore(state, run, saved, model, aux, opt)
            del state
    else:
        initialize_run(run, meta)
    print("Run directory:", run, flush=True)
    if history and (stopping_epoch(history, cfg) is not None or len(history) == cfg.epochs):
        export(run, meta, history, rows["val"])
        return run
    eyes, external = task.loaders(rows["train"], folds["train"], cfg, joint)
    val = task.eye_loader(rows["val"], cfg, False)
    masks = task.ddr.loader(folds["val"], cfg.ddr_batch, min(1, cfg.workers), cfg.seed) if joint else None
    norm = task.normalization(DEVICE)
    if dr01:
        monitors = ((BEST, MONITOR, 1), ("best_dr01_f1_model.pt", "val_dr01_tuned_f1", 1),
                    ("best_val_bce_model.pt", "val_unweighted_bce", -1))
    else:
        monitors = ((BEST, MONITOR, 1), ("best_macro_f1_model.pt", "val_5class_macro_f1", 1),
                    ("best_val_ce_model.pt", "val_5class_ce", -1))
    for epoch in range(len(history)+1, (until or cfg.epochs)+1):
        rates = task.schedule(opt, epoch, cfg)
        count = sum(p.numel() for group in opt.param_groups for p in group["params"])
        report_epoch_start(epoch, cfg.epochs, count)
        stats = train_epoch(model, aux, opt, eyes, external, cfg, epoch, norm)
        validation, z = validate_eye(model, val, norm)
        stats.update(validation)
        if joint:
            stats.update(validate_ddr(aux, masks))
        stats.update(epoch=epoch, trainable_parameters=count, learning_rate=rates["lr_head"], **rates)
        if dr01:
            report_dr01_metrics(stats["train_unweighted_bce"], stats["val_unweighted_bce"], stats)
        else:
            report_five_class_metrics(stats)
        selectors = {}
        for file, key, sign in monitors:
            if not history or sign*stats[key] > max(sign*s[key] for s in history):
                selectors[file] = key
        history.append(stats)
        ck = dict(experiment=meta["experiment"], run_id=pair, data=meta["data"], epoch=epoch, metrics=stats,
                  split_sha256=digest, model_state_dict=model.state_dict(), validation_logits=z)
        # Published weights remain classification-only. The resumable state also retains the training head.
        stop = stopping_epoch(history, cfg) is not None
        state = dict(metadata=meta, optimizer_state_dict=opt.state_dict(), rng=capture_rng(DEVICE),
                     early_stopping=None, stopped=stop)
        if joint:
            state["localization_state"] = task.head_state(aux)
            if hasattr(aux, "ddr_bn"):
                state["ddr_bn"] = aux.ddr_bn.buffers
        commit_epoch(run, ck, history, selectors, state)
        if stop:
            report_early_stopping(MONITOR, epoch=epoch, best=max(row[MONITOR] for row in history))
            break
    if until is None:
        export(run, meta, history, rows["val"])
    return run
