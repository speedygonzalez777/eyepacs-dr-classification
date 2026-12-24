"""Image-space optimization for LensNet V4. Only the two non-KD arms are admitted."""
from dataclasses import asdict, dataclass
import math
import random

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from src.classification.checkpoint_selection import (
    CheckpointSelection, F2_MONITOR, GRADE_CE_MONITOR, MACRO_F1_MONITOR,
)
from src.classification.evaluation import sha256_file
from src.classification.grade_resume import (
    capture_rng, commit_epoch, initialize_run, load_run, repair_epoch, restore_rng, write_run_metadata,
)
from src.classification.lens_v4 import BoundaryHead, DETAIL_DIM, EXPERIMENTS, GLOBAL_DIM
from src.classification.lens_v4_data import (
    FULL_SOURCE, ROOT, check_patients, cohorts, full_split_model, image_model, load_head, read_vectors, subset,
)
from src.classification.lens_v4_images import make_loader, normalization, transfer
from src.classification.result_paths import new_run_id
from src.classification.train_convnext_tiny_5class import _score_grades
from src.classification.train_lens_v4 import RESULTS, ranking
from src.classification.training_progress import (
    TrainingProgress, report_early_stopping, report_epoch_start, report_five_class_metrics,
)

# Fixed epoch, matched seed and series. Never select one of the nine heads by validation score.
SOURCES = {
    "flat_both": ("20261212T211556Z-3d664c3a", "14582784eaa877a6fbee9a3f0b0d0f035e28c663aa916882509f53a80e0d3f1d"),
    "split": ("20261212T211602Z-de2114cc", "f607476cd213031a3be3ecbe4416c0b4d36e8ef32b34a6d067d65a9fad6b2f39"),
}
IMAGE_EXPERIMENTS = {v: f"lens_v4_tiny_5class_image_{v}" for v in SOURCES}
OPEN = (1, 3, 6, 10)
# (block, first trainable phase, peak LR)
PLAN = (("head", 0, 6e-5), ("global_readout", 0, 1.2e-5), ("detail_readout", 0, 8e-6),
        ("global_last", 1, 6e-6), ("detail_last", 1, 4e-6),
        ("global_middle", 2, 3e-6), ("detail_middle", 2, 2e-6),
        ("global_early", 3, 1.5e-6), ("detail_early", 3, 1e-6))
ANCHOR = (.10, .20)
FULL_EXPERIMENT = IMAGE_EXPERIMENTS["split"] + "_full"
FULL_OPEN = (1, 6, 11)
HEAD_MULTIPLIERS = (1., .2, .1)
ENCODER_MULTIPLIER = .5
# First active phase and peak LR. Lower the rates again at each subsequent release.
FULL_PLAN = (("head", 0, 3e-4), ("global_readout", 1, 8e-6), ("detail_readout", 1, 6e-6),
             ("global_last", 1, 4e-6), ("detail_last", 1, 3e-6),
             ("global_middle", 2, 1e-6), ("detail_middle", 2, 7.5e-7),
             ("global_early", 2, 5e-7), ("detail_early", 2, 3.75e-7))
FULL_EXTRA = (("best_dr01_ap_model.pt", "val_pair_01_ap", 1),
              ("best_roc_auc_model.pt", "val_binary_roc_auc", 1))


@dataclass(frozen=True)
class ImageConfig:
    variant: str
    seed: int = 42
    epochs: int = 60
    batch_size: int = 8
    accumulation: int = 4
    workers: int = 4
    sample: int | None = None
    full_split: bool = False

    def __post_init__(self):
        if self.variant not in SOURCES or not 0 <= self.seed < 2**32 or (self.full_split and self.variant != "split"):
            raise ValueError("Invalid image experiment or seed")
        if min(self.batch_size, self.accumulation) < 1 or self.workers < 0:
            raise ValueError("Invalid image batching")
        if self.sample is None:
            if not self.openings[-1] <= self.epochs <= 80:
                raise ValueError("Training must reach the final phase and stop by epoch 80")
        elif not (1 <= self.sample <= 64 and self.epochs == 4):
            raise ValueError("Smoke uses four epochs with 1 to 64 images per grade")

    @property
    def openings(self):
        if self.full_split:
            return FULL_OPEN if self.sample is None else (1, 2, 3)
        return OPEN if self.sample is None else (1, 2, 3, 4)

    @property
    def experiment(self):
        return FULL_EXPERIMENT if self.full_split else IMAGE_EXPERIMENTS[self.variant]

    @property
    def plan(self):
        return FULL_PLAN if self.full_split else PLAN


def setup(seed):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The V4 image protocol requires a BF16-capable CUDA device")
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    return torch.device("cuda")


def initialize(cfg, device):
    if cfg.full_split:
        rows, data = full_roster(cfg)
        dim = GLOBAL_DIM + DETAIL_DIM
        head = BoundaryHead("split", torch.zeros(dim), torch.ones(dim))
        model = full_split_model(head, data["manifest_sha256"], device)
        return model, rows, None, data, FULL_SOURCE
    rows, vectors, data = read_vectors()
    run_id, digest = SOURCES[cfg.variant]
    source = RESULTS / EXPERIMENTS[cfg.variant] / run_id
    if sha256_file(source / "last_checkpoint.pt") != digest:
        raise ValueError(f"Changed initial checkpoint in {source}")
    head, meta, epoch = load_head(source, last=True)
    if (meta["data"] != data or meta["variant"] != cfg.variant or epoch != 12
            or meta["training"]["seed"] != 42 or meta["teacher"] is not None):
        raise ValueError("Initial head does not match the fixed V4 protocol")
    selected = subset(rows, cfg.sample)
    ids = rows["train"].index.get_indexer(selected["train"].index)
    if (ids < 0).any():
        raise ValueError("Missing training anchor")
    # Row order was verified against IDs and grades in both original embedding caches.
    anchors = vectors["train"][ids].contiguous()
    model = image_model(head, data["manifest_sha256"], device)
    source_info = {"run_id": run_id, "sha256": digest, "epoch": epoch}
    return model, selected, anchors, data, source_info


def full_roster(cfg):
    rows, digest = cohorts()
    check_patients(rows)
    return subset(rows, cfg.sample), dict(manifest_sha256=digest, sample=cfg.sample)


@torch.no_grad()
def fit_normalization(model, frame, cfg, device):
    """Fit the same per-feature normalization as frozen V4 on the new encoder pair."""
    loader = make_loader(frame, "train", cfg.batch_size, cfg.workers, cfg.seed, augment=False)
    norm = normalization(device)
    model.eval()
    features = torch.cat([model.features(*transfer(batch, device, norm)[0]).cpu() for batch in loader])
    if not torch.isfinite(features).all():
        raise FloatingPointError("Non-finite training features")
    model.head.center.copy_(features.mean(0))
    model.head.scale.copy_(features.std(0, unbiased=False).clamp_min(1e-6))


def build_optimizer(model, plan=PLAN):
    g, local = model.global_encoder, model.local_encoder
    modules = {
        "head": [model.head],
        "global_readout": [g.fusion, g.classifier],
        "detail_readout": [local.projection, model.local_pool],
        "global_last": [g.downsamples[3], g.stages[3]],
        "detail_last": [local.stages[4]],
        "global_middle": [g.downsamples[2], g.stages[2]],
        "detail_middle": [local.stages[3]],
        "global_early": [g.stem, *g.downsamples[:2], *g.stages[:2]],
        "detail_early": [local.stem, *local.stages[:3]],
    }
    groups = []
    for name, phase, lr in plan:
        params = [p for module in modules[name] for p in module.parameters()]
        groups.append(dict(name=name, phase=phase, peak=lr, lr=0., params=params))
    ids = [id(p) for group in groups for p in group["params"]]
    if len(set(ids)) != len(ids) or set(ids) != {id(p) for p in model.parameters()}:
        raise RuntimeError("Incomplete or overlapping V4 parameter groups")
    return torch.optim.AdamW(groups, weight_decay=.01)


def configure_epoch(optimizer, cfg, epoch):
    """Fixed parameter groups preserve Adam moments during unfreezing and resume."""
    if not 1 <= epoch <= cfg.epochs:
        raise ValueError("Epoch outside schedule")
    rates = {}
    phase = max(i for i, first in enumerate(cfg.openings) if epoch >= first)
    for group in optimizer.param_groups:
        first = cfg.openings[group["phase"]]
        active = epoch >= first
        for p in group["params"]:
            p.requires_grad_(active)
            p.grad = None
        peak = group["peak"]
        if cfg.full_split:
            if group["name"] == "head":
                peak *= HEAD_MULTIPLIERS[phase]
            elif phase > group["phase"]:
                peak *= ENCODER_MULTIPLIER
            first = cfg.openings[phase]
        # Full Split warms up each phase and decays only during end-to-end tuning.
        decay = not cfg.full_split or phase == len(cfg.openings) - 1
        progress = max(0, epoch-first-1) / max(1, cfg.epochs-first-1) if decay else 0.
        ramp = min(1., (epoch-first+1)/2) if active else 0.
        lr = peak * ramp * (.05 + .95 * (1 + math.cos(math.pi * progress)) / 2)
        group["lr"] = rates["lr_" + group["name"]] = lr
    return rates


def loss_components(logits, labels, features, anchors):
    ce = F.cross_entropy(logits, labels)
    # The original unaugmented, same-eye features constrain drift in both paths.
    gd = (1 - F.cosine_similarity(features[:, :GLOBAL_DIM], anchors[:, :GLOBAL_DIM])).mean()
    ld = (1 - F.cosine_similarity(features[:, GLOBAL_DIM:], anchors[:, GLOBAL_DIM:])).mean()
    return ce + ANCHOR[0]*gd + ANCHOR[1]*ld, ce, gd, ld


def train_batches(model, loader, anchors, optimizer, device, accumulation, *, audit=None):
    """One epoch. Divide by the actual number of examples in each accumulation window."""
    model.train()
    norm = normalization(device)
    total = np.zeros(4)
    seen, window, steps = 0, 0, 0
    optimizer.zero_grad(set_to_none=True)
    with TrainingProgress(len(loader)) as progress:
        for i, batch in enumerate(loader, 1):
            images, labels, ids = transfer(batch, device, norm)
            if anchors is None:
                ce = F.cross_entropy(model(*images), labels)
                parts = (ce, ce)
            else:
                target = anchors[ids].to(device, non_blocking=True)
                z = model.features(*images)
                parts = loss_components(model.head(z), labels, z, target)
            values = torch.stack(parts).detach().cpu().numpy()
            if not np.isfinite(values).all():
                raise FloatingPointError("Non-finite image loss")
            n = len(labels)
            (parts[0] * n).backward()
            window += n
            seen += n
            total[:len(values)] += values * n
            if i % accumulation == 0 or i == len(loader):
                active = [p for p in model.parameters() if p.grad is not None]
                torch._foreach_mul_([p.grad for p in active], 1. / window)
                torch.nn.utils.clip_grad_norm_(active, 1., error_if_nonfinite=True)
                if audit is not None:
                    audit(optimizer)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                steps += 1
                window = 0
            progress.update(total[0] / seen)
    if not seen or window:
        raise RuntimeError("Empty or incomplete epoch")
    names = ("train_loss", "train_5class_ce")
    if anchors is not None:
        names += ("train_global_drift", "train_detail_drift")
    scores = dict(zip(names, (total[:len(names)] / seen).tolist(), strict=True))
    return dict(scores, physical_batches=len(loader), optimizer_steps=steps, train_images=seen)


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    norm = normalization(device)
    outputs, targets = [], []
    for batch in loader:
        images, y, _ = transfer(batch, device, norm)
        outputs.append(model(*images).float().cpu())
        targets.append(y.cpu())
    z = torch.cat(outputs)
    y = torch.cat(targets)
    if not torch.isfinite(z).all():
        raise FloatingPointError("Non-finite validation logits")
    log_odds = torch.logsumexp(z[:, 1:] - z[:, :1], dim=1)
    batch = (F.cross_entropy(z, y, reduction="sum").item(),
             F.binary_cross_entropy_with_logits(log_odds, (y > 0).float(), reduction="sum").item(),
             z.argmax(1).numpy(), z.softmax(1)[:, 1:].sum(1).numpy(), (z[:, 1]-z[:, 0]).numpy())
    metrics = _score_grades([batch], y.numpy(), "val", None, .90, None)
    metrics.update(ranking(z, y.numpy()))
    return metrics


def new_selection(cfg):
    # Keep the global maximum for checkpointing. Start a fresh patience reference after release.
    return CheckpointSelection(MACRO_F1_MONITOR, .001, 12, cfg.openings[-1]+2)


def load_image_checkpoint(path, device="cpu"):
    """Load a published or resumable image checkpoint, without any feature/teacher cache."""
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    saved = state.get("checkpoint", state)
    return model_from_checkpoint(saved, device)


def model_from_checkpoint(saved, device):
    from src.classification.lens_dual import DetailEncoder, DetailPooling
    from src.classification.lens_net_v2 import LENSGenerationNet, LENS_V2
    from src.classification.lens_v4 import LensV4

    variants = [name for name, experiment in IMAGE_EXPERIMENTS.items() if saved["experiment"] == experiment]
    full = saved["experiment"] == FULL_EXPERIMENT
    if full:
        variants = ["split"]
    if not variants or saved["split_sha256"] != saved["data"]["manifest_sha256"]:
        raise ValueError("Invalid V4 image checkpoint")
    variant = variants[0]
    if full and saved["source"] != FULL_SOURCE:
        raise ValueError("Mismatched full Split sources")
    if not full and (saved["source"]["run_id"], saved["source"]["sha256"]) != SOURCES[variant]:
        raise ValueError("Mismatched V4 source")
    weights = saved["model_state_dict"]
    head = BoundaryHead(variant, weights["head.center"], weights["head.scale"])
    global_encoder = LENSGenerationNet(LENS_V2)
    global_encoder.classifier[-1] = torch.nn.Identity()
    model = LensV4(global_encoder, DetailEncoder(), DetailPooling(), head)
    model.load_state_dict(weights, strict=True)
    return model.to(device=device, memory_format=torch.channels_last).eval()


def select_epoch(cfg, selection, best, scores, epoch):
    if epoch == cfg.openings[-1]:
        selection.reset_patience()
    improved, stop = selection.update(scores[MACRO_F1_MONITOR], epoch)
    selectors = {"best_model.pt": MACRO_F1_MONITOR, "best_macro_f1_model.pt": MACRO_F1_MONITOR} if improved else {}
    secondary = (("best_val_ce_model.pt", GRADE_CE_MONITOR, -1),
                 ("best_tuned_f2_model.pt", F2_MONITOR, 1))
    if cfg.full_split:
        secondary += FULL_EXTRA
    for filename, monitor, direction in secondary:
        if direction * scores[monitor] > best.get(monitor, -math.inf):
            selectors[filename] = monitor
            best[monitor] = direction * scores[monitor]
    if epoch >= cfg.openings[-1] and scores[MACRO_F1_MONITOR] > best.get("open_macro", -math.inf):
        best["open_macro"] = scores[MACRO_F1_MONITOR]
        selectors["best_unfrozen_macro_f1_model.pt"] = MACRO_F1_MONITOR
    return selectors, stop


def protocol(cfg, run, source, data):
    training = asdict(cfg)
    if not cfg.full_split:
        del training["full_split"]  # Keep the original paired run format resumable.
    schedule = dict(openings=list(cfg.openings), plan=[list(p) for p in cfg.plan],
                    optimizer="AdamW", weight_decay=.01, clip=1., patience=12, min_delta=.001,
                    warmup_epochs=cfg.openings[-1]+2, precision="cuda_bf16",
                    augmentation="paired_clahe_512_1024_v1", encoder_statistics="frozen")
    if cfg.full_split:
        schedule.update(loss="ce5", normalization="unaugmented_train", head="fresh_split",
                        head_multipliers=list(HEAD_MULTIPLIERS), released_encoder_multiplier=ENCODER_MULTIPLIER,
                        lr_schedule="half_then_peak_per_phase_final_cosine_to_5pct",
                        extra_selectors=[list(item) for item in FULL_EXTRA])
    else:
        schedule["anchor"] = list(ANCHOR)
    return dict(image_v4_format=1, experiment=cfg.experiment, run_id=run.name,
                classes=list(range(5)), target="level", source=source, data=data, training=training,
                schedule=schedule,
                checkpoint_monitor=MACRO_F1_MONITOR, resume_training=True)


def restore(state, metadata, model, optimizer, selection, device):
    saved = state["checkpoint"]
    if (state["metadata"] != metadata or saved["experiment"] != metadata["experiment"]
            or saved["run_id"] != metadata["run_id"] or saved["data"] != metadata["data"]
            or saved["source"] != metadata["source"] or saved["epoch"] != len(state["history"])
            or saved["split_sha256"] != metadata["data"]["manifest_sha256"]
            or saved["epoch"] != state["history"][-1]["epoch"]):
        raise ValueError("Inconsistent V4 image checkpoint")
    model.load_state_dict(saved["model_state_dict"], strict=True)
    optimizer.load_state_dict(saved["optimizer_state_dict"])
    if [[g["name"], g["phase"], g["peak"]] for g in optimizer.param_groups] != metadata["schedule"]["plan"]:
        raise ValueError("Inconsistent optimizer groups")
    selection.load_state_dict(state["early_stopping"])
    restore_rng(state["rng"], device)
    return state["history"], state["best"], saved["epoch"] + 1


def check_gradients(optimizer):
    """Expensive assertions confined to smoke runs."""
    for group in optimizer.param_groups:
        grads = [p.grad for p in group["params"]]
        if group["lr"] == 0:
            if any(g is not None for g in grads):
                raise AssertionError(f"Frozen block received gradient: {group['name']}")
        elif any(g is None for g in grads) or not any(g.abs().max().item() > 0 for g in grads):
            raise AssertionError(f"Missing gradient: {group['name']}")


def train(cfg=None, *, run=None, run_id=None, until=None):
    """Resume always replays the epoch schedule from metadata, including shuffling."""
    state, repair = None, False
    if run is not None:
        run = run.resolve()
        metadata, state, repair = load_run(run)
        if metadata.get("image_v4_format") != 1:
            raise ValueError("Not a LensNet V4 image run")
        cfg = ImageConfig(**metadata["training"])
    elif cfg is None:
        raise ValueError("Training configuration required")
    if until is not None and (cfg.sample is None or not 1 <= until <= cfg.epochs):
        raise ValueError("Partial runs are reserved for smoke tests")
    device = setup(cfg.seed)
    if cfg.full_split and state is not None:
        rows, data = full_roster(cfg)
        anchors, source = None, FULL_SOURCE
        model = model_from_checkpoint(state["checkpoint"], device)
    else:
        model, rows, anchors, data, source = initialize(cfg, device)
    optimizer = build_optimizer(model, cfg.plan)
    selection = new_selection(cfg)
    history, best, start = [], {}, 1
    if run is None:
        root = RESULTS if cfg.sample is None else ROOT / "image-smoke"
        run = root / cfg.experiment / (run_id or new_run_id())
        metadata = protocol(cfg, run, source, data)
        initialize_run(run, metadata)
    elif metadata != protocol(cfg, run, source, data):
        raise ValueError("Training protocol, source weights or data differ from the saved run")
    if repair:
        write_run_metadata(run, metadata)
    if state is not None:
        history, best, start = restore(state, metadata, model, optimizer, selection, device)
        repair_epoch(run, state)
        if state["stopped"] or start > cfg.epochs:
            return run
        del state
    print(f"Run directory: {run}", flush=True)
    training = make_loader(rows["train"], "train", cfg.batch_size, cfg.workers, cfg.seed, preflight=True)
    val = make_loader(rows["val"], "val", cfg.batch_size, min(cfg.workers, 2), cfg.seed, preflight=True)
    if cfg.full_split and start == 1:
        fit_normalization(model, rows["train"], cfg, device)
    for epoch in range(start, (until or cfg.epochs)+1):
        training.sampler.epoch = epoch
        rates = configure_epoch(optimizer, cfg, epoch)
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        report_epoch_start(epoch, cfg.epochs, count)
        scores = train_batches(model, training, anchors, optimizer, device, cfg.accumulation,
                               audit=check_gradients if cfg.sample is not None else None)
        scores.update(validate(model, val, device))
        scores.update(epoch=epoch, learning_rate=rates["lr_head"], trainable_parameters=count,
                      phase=sum(epoch >= start_epoch for start_epoch in cfg.openings), **rates)
        history.append(scores)
        report_five_class_metrics(scores)
        selectors, stop = select_epoch(cfg, selection, best, scores, epoch)
        saved = dict(epoch=epoch, experiment=metadata["experiment"], run_id=run.name, metrics=scores,
                     split_sha256=data["manifest_sha256"], data=data, source=source,
                     model_state_dict=model.state_dict(), optimizer_state_dict=optimizer.state_dict())
        commit_epoch(run, saved, history, selectors,
                     dict(metadata=metadata, early_stopping=selection.state_dict(), best=best,
                          stopped=stop, rng=capture_rng(device)))
        if stop:
            report_early_stopping(MACRO_F1_MONITOR, epoch=epoch, best=selection.best)
            break
    return run

