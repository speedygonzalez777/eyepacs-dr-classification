"""Train only on external annotations, with a single DDR validation selector."""
from dataclasses import asdict, dataclass
import json
import math
import random

import cv2
import numpy as np
import torch

from src.classification.detail_lesion_data import CACHE, LABELS, loader, read_manifest
from src.classification.detail_multitask_data import LOCAL_SHA, source_model
from src.classification.grade_resume import (
    capture_rng, commit_epoch, initialize_run, load_run, repair_epoch, restore_rng,
    save_checkpoint, write_run_metadata,
)
from src.classification.lens_detail_lesions import LesionPretext, forward_batch
from src.classification.lesion_cache import cohorts
from src.classification.result_paths import new_run_id
from src.classification.training_progress import (
    TrainingProgress, report_checkpoint, report_early_stopping, report_epoch_metrics,
    report_epoch_start, report_patience,
)
from src.eyepacs_paths import CLASSIFICATION_RESULTS


NAME = "lens_detail_lesions_ddr"
ROOT = CLASSIFICATION_RESULTS / "pretraining/lens_detail" / NAME
MONITOR = "val_localization_ap"
BEST = "best_localization_ap_model.pt"
EXPORT = "detail_encoder.pt"


@dataclass(frozen=True)
class Config:
    seed: int = 42
    epochs: int = 24
    samples: int = 12288
    batch: int = 96
    workers: int = 4
    encoder_lr: float = 3e-5
    head_lr: float = 5e-4
    decay: float = .02
    patience: int = 5
    delta: float = .001
    smoke: bool = False


def setup(cfg, verify=False):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 support required")
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    _, digest = cohorts()
    rows, manifest = read_manifest(digest, verify=verify)
    data = dict(split_sha256=digest, manifest_sha256=manifest, source_sha256=LOCAL_SHA,
                counts={k: len(v) for k, v in rows.items()}, labels=list(LABELS))
    if cfg.smoke:
        for name in ("val", "idrid"):
            rows[name] = [next(r for r in rows[name] if all(r["areas"]))]
    return device, rows, data


def initialize(cfg, data, device):
    encoder = source_model(data["split_sha256"]).encoder.requires_grad_(True)
    model = LesionPretext(encoder).to(device, memory_format=torch.channels_last).train()
    groups = []
    for branch, lr in (("encoder", cfg.encoder_lr), ("head", cfg.head_lr)):
        for decay in (True, False):
            params = [p for key, p in model.named_parameters()
                      if (branch == "encoder") == key.startswith("encoder.") and (p.ndim > 1) == decay]
            groups.append(dict(params=params, lr=lr, base_lr=lr, weight_decay=cfg.decay if decay else 0.))
    return model, torch.optim.AdamW(groups, fused=True)


def schedule(optimizer, epoch, cfg):
    scale = epoch / 2 if epoch <= 2 else .1 + .45 * (1 + math.cos(math.pi * (epoch-2) / (cfg.epochs-2)))
    for group in optimizer.param_groups:
        group["lr"] = scale * group["base_lr"]
    return dict(lr_encoder=cfg.encoder_lr*scale, lr_head=cfg.head_lr*scale)


def step(model, optimizer, batch, device, audit=False):
    optimizer.zero_grad(set_to_none=True)
    losses, _, _, _ = forward_batch(model, batch, device)
    losses[0].backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    if audit:
        for name, p in model.named_parameters():
            if p.grad is None or not torch.isfinite(p.grad).all():
                raise RuntimeError(f"Missing/invalid gradient: {name}")
        for branch in [model.encoder.stem, *model.encoder.stages, model.encoder.projection,
                       model.spatial, model.presence]:
            if not any(p.grad.count_nonzero() for p in branch.parameters()):
                raise RuntimeError(f"Zero gradient: {branch}")
    optimizer.step()
    return losses.detach()


def train_batches(model, optimizer, batches, device, audit):
    model.train()
    total = torch.zeros(3, device=device)
    count = 0
    with TrainingProgress(len(batches)) as progress:
        for i, batch in enumerate(batches):
            losses = step(model, optimizer, batch, device, audit and i == 0)
            total += losses * len(batch[0])
            count += len(batch[0])
            progress.update(float(total[0] / count))
    return dict(zip(("train_loss", "train_focal", "train_presence_bce"), (total / count).tolist(), strict=True))


def localization_scores(histogram, split):
    """AP on annotated cells, grouped by distinct BF16 logit including ties."""
    scores, aps = {}, []
    for label, (negative, positive) in zip(LABELS, histogram, strict=True):
        tp, fp = positive[::-1].cumsum(), negative[::-1].cumsum()
        if not tp[-1] or not fp[-1]:
            raise ValueError(f"{split} missing annotations or background for {label}")
        ap = float((positive[::-1] * tp / np.maximum(tp+fp, 1)).sum() / tp[-1])
        scores[f"{split}_{label}_ap"] = ap
        scores[f"{split}_{label}_positive_cells"] = int(tp[-1])
        scores[f"{split}_{label}_valid_cells"] = int(tp[-1]+fp[-1])
        aps.append(ap)
    scores[f"{split}_macro_ap"] = float(np.mean(aps))
    scores[f"{split}_localization_ap"] = .5 * aps[0] + .5 * float(np.mean(aps[1:]))
    return scores


def accumulate(histogram, logits, targets, valid):
    # BF16 sign-magnitude -> monotone sortable integers. Merge signed zero.
    bits = logits.to(torch.bfloat16).view(torch.int16).cpu().numpy().astype(np.int32)
    bins = np.where(bits < 0, -32768-bits, bits) + 32768
    mask, truth = valid.cpu().numpy(), targets.cpu().numpy().astype(np.int32)
    for i in range(len(LABELS)):
        keys = (bins[:, i] + truth[:, i]*65536)[mask[:, i]]
        histogram[i] += np.bincount(keys, minlength=131072).reshape(2, 65536)


@torch.no_grad()
def validate(model, batches, device, split):
    model.eval()
    histogram = np.zeros((4, 2, 65536), np.int64)
    loss = torch.zeros((), device=device)
    for batch in batches:
        losses, logits, truth, valid = forward_batch(model, batch, device)
        loss += losses[0] * len(logits)
        # Exclude duplicate context from the selector and count each stride-four cell once.
        accumulate(histogram, *(x[:, :, 4:-4, 4:-4] for x in (logits, truth, valid)))
    value = float(loss / len(batches.dataset))
    if not math.isfinite(value):
        raise FloatingPointError(f"Nonfinite {split} loss")
    return {f"{split}_loss": value, **localization_scores(histogram, split)}


def metadata_for(run, cfg, data):
    return dict(experiment=NAME, run_id=run.name, protocol=1, training=asdict(cfg), data=data,
                resume_training=True, monitor=MONITOR, precision="cuda_bf16",
                objective="masked_focal_gamma2+0.15_presence_bce", bn="fixed_running_stats",
                scale=["native", "1024"], patch=288, grid=4,
                sample_probabilities=[.30, .12, .12, .12, .34])


def finalize(run, model, cfg, data, rows, device, history):
    best = torch.load(run / BEST, weights_only=True, map_location="cpu")
    selected = max(history, key=lambda x: x[MONITOR])
    if (best["data"] != data or best["run_id"] != run.name or best["metrics"] != selected
            or best["epoch"] != selected["epoch"] or best["checkpoint_monitor"] != MONITOR):
        raise ValueError("Selected checkpoint does not match history")
    model.load_state_dict(best["model_state_dict"], strict=True)
    # Independent domain audit only after the DDR selector is final.
    holdout = loader(rows["idrid"], cfg.batch, 0, cfg.seed)
    scores = validate(model, holdout, device, "idrid")
    out = dict(epoch=best["epoch"], experiment=NAME, data=data, run_id=run.name,
               smoke=cfg.smoke, metrics={**selected, **scores})
    tmp = run / "external.json.tmp"
    tmp.write_text(json.dumps(out, indent=2))
    tmp.replace(run / "external.json")
    save_checkpoint(run / EXPORT, {**out, "encoder_state_dict": model.encoder.state_dict()})
    report_checkpoint(EXPORT)


def train(cfg=None, *, run=None, until=None):
    state, repair = None, False
    if run is not None:
        run = run.resolve()
        metadata, state, repair = load_run(run)
        if metadata["experiment"] != NAME:
            raise ValueError("Not a Detail lesion pretraining run")
        cfg = Config(**metadata["training"])
    if until is not None and (not cfg.smoke or not 1 <= until < cfg.epochs):
        raise ValueError("Partial runs are reserved for smoke tests")
    device, rows, data = setup(cfg, verify=not cfg.smoke)
    model, optimizer = initialize(cfg, data, device)
    if run is None:
        run = (CACHE / "smoke" if cfg.smoke else ROOT) / new_run_id()
        metadata = metadata_for(run, cfg, data)
        initialize_run(run, metadata)
    elif metadata != metadata_for(run, cfg, data):
        raise ValueError("Pretraining data, configuration or run differs from saved protocol")
    if repair:
        write_run_metadata(run, metadata)
    history, best, reference, stale = [], -1., -1., 0
    if state is not None:
        saved = state["checkpoint"]
        history = state["history"]
        if (saved["data"] != data or saved["run_id"] != run.name or saved["epoch"] != len(history)
                or saved["metrics"] != history[-1] or saved["experiment"] != NAME):
            raise ValueError("Invalid checkpoint")
        model.load_state_dict(saved["model_state_dict"], strict=True)
        optimizer.load_state_dict(saved["optimizer_state_dict"])
        restore_rng(state["rng"], device)
        best = max(item[MONITOR] for item in history)
        reference, stale = state["early_stopping"]["reference"], state["early_stopping"]["stale"]
        repair_epoch(run, state)
        del saved, state
    print(f"Run directory: {run}", flush=True)
    training = loader(rows["train"], cfg.batch, cfg.workers, cfg.seed, cfg.samples)
    val = loader(rows["val"], cfg.batch, min(cfg.workers, 2), cfg.seed)
    for epoch in range(len(history)+1, (until or cfg.epochs)+1):
        if stale >= cfg.patience:
            break
        training.sampler.epoch = epoch
        rates = schedule(optimizer, epoch, cfg)
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        report_epoch_start(epoch, cfg.epochs, count)
        scores = train_batches(model, optimizer, training, device, cfg.smoke)
        scores.update(validate(model, val, device, "val"))
        scores.update(epoch=epoch, trainable_parameters=count, learning_rate=rates["lr_head"], **rates)
        history.append(scores)
        report_epoch_metrics(scores, "Train loss: {train_loss:.4f}", "Val loss: {val_loss:.4f}")
        current = scores[MONITOR]
        selectors = {BEST: MONITOR} if current > best else {}
        best = max(best, current)
        if current > reference + cfg.delta:
            stale, reference = 0, current
        else:
            stale += 1
        stop = stale >= cfg.patience
        saved = dict(epoch=epoch, experiment=NAME, run_id=run.name, metrics=scores, data=data,
                     split_sha256=data["split_sha256"], model_state_dict=model.state_dict(),
                     optimizer_state_dict=optimizer.state_dict())
        commit_epoch(run, saved, history, selectors,
                     dict(metadata=metadata, early_stopping=dict(reference=reference, stale=stale),
                          stopped=stop, rng=capture_rng(device)))
        report_patience(stale, cfg.delta, cfg.patience)
        if stop:
            report_early_stopping(MONITOR, epoch=epoch, best=best)
            break
    if until is None:
        del training, val
        finalize(run, model, cfg, data, rows, device, history)
    return run
