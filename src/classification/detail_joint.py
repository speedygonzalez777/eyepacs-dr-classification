"""Matched EyePACS training with an optional, training-only DDR localization task."""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from hashlib import sha256
import math
import random

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.classification import detail_lesion_data as ddr
from src.classification.detail_data import DETAIL_1024_AUGMENTATION, augment_detail
from src.classification.detail_multitask_data import LOCAL_SHA, source_model
from src.classification.dual_data import detail_cache, read_detail, specialist_normalize
from src.classification.evaluation import sha256_file
from src.classification.lens_detail_lesions import LesionPretext, masked_focal
from src.classification.lens_dual import DetailEncoder, encode_detail
from src.classification.lens_v4_images import EpochOrder, normalization
from src.classification.lesion_cache import cohorts
from src.classification.train_detail_repool import PoolClassifier, ROOT
from src.eyepacs_paths import CLASSIFICATION_RESULTS, PROJECT_ROOT


ARMS = ("classification", "multitask")
EXPERIMENTS = {arm: f"lens_detail_5class_{arm}_1024" for arm in ARMS}
SCRATCH_EXPERIMENTS = {arm: f"{name}_scratch" for arm, name in EXPERIMENTS.items()}
DR01_EXPERIMENTS = {arm: f"lens_detail_dr01_{arm}_1024_scratch" for arm in ARMS}
DR01_ROOT = CLASSIFICATION_RESULTS / "from_scratch/lens_detail"
WORK = PROJECT_ROOT / "runs/lens_detail_joint"
POOL_FILE = ROOT / "lens_detail_5class_repool_detail/20261213T011633Z-511d2c40/last_checkpoint.pt"
POOL_SHA = "e8cca93404d4af87688ffcf25fe6f8fffe5236df7d566a2e9ac91ac8a32239b3"
DDR_DIR = (CLASSIFICATION_RESULTS / "pretraining/lens_detail/lens_detail_lesions_ddr"
           / "20261213T003248Z-fe652c46")
DDR_SHA = "d9e67931aed2525164a55594993c70b08e8c79f0df2137bd28eeed1590d1dec8"
MANIFEST = "b52e48eb27659131a03869c18893184752e602177072f7ae986cafc7735a68f9"
MONITOR = "val_dr01_pr_auc"
DEVICE = torch.device("cuda")


@dataclass(frozen=True)
class Protocol:
    batch: int = 8
    effective: int = 32
    ddr_batch: int = 32
    workers: int = 4
    epochs: int = 8
    seed: int = 42
    early_lr: float = 1.5e-6
    late_lr: float = 4e-6
    projection_lr: float = 7e-6
    pool_lr: float = 1.2e-5
    head_lr: float = 3e-5
    localization_lr: float = 1e-4
    decay: float = .02
    target: float = .20
    stage_cap: float = .30
    smoke: bool = False

    def __post_init__(self):
        if (self.batch < 1 or self.effective < 1 or self.effective % self.batch or self.epochs < 2
                or self.workers < 0 or self.ddr_batch < 1 or not 0 < self.target <= self.stage_cap < 1):
            raise ValueError("Invalid training protocol")


@dataclass(frozen=True)
class ScratchProtocol(Protocol):
    epochs: int = 80
    early_lr: float = 2e-4
    late_lr: float = 2e-4
    projection_lr: float = 2e-4
    pool_lr: float = 2e-4
    head_lr: float = 2e-4
    localization_lr: float = 2e-4
    target: float = .65
    stage_cap: float = .90
    warmup: int = 5
    minimum_epochs: int = 25
    patience: int = 14
    min_delta: float = .001


@dataclass(frozen=True)
class DR01ScratchProtocol(ScratchProtocol):
    """Keep the Scratch optimization protocol and restrict EyePACS to DR0/DR1."""


def setup(seed):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA with BF16 is required")
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False


def inputs(smoke=False, verify=False, *, with_ddr=True, dr01=False):
    rows, digest = cohorts(8 if smoke else None)
    if (set(rows["train"].patient_id) & set(rows["val"].patient_id) or any(
            not frame.split.eq(split).all() or not frame.image.is_unique or set(frame.level) != set(range(5))
            for split, frame in rows.items())):
        raise ValueError("Invalid development roster")
    if dr01:
        rows = {split: frame.loc[frame.level.isin((0, 1))] for split, frame in rows.items()}
        expected = {"train": {0: 15477, 1: 1535}, "val": {0: 3381, 1: 320}}
        if not smoke and any(frame.level.value_counts().to_dict() != expected[split]
                             for split, frame in rows.items()):
            raise ValueError("Unexpected clean_dataset DR0/DR1 roster")
    if not with_ddr:
        return rows, {"train": [], "val": []}, digest
    # Use only the DDR folds, never the IDRiD transfer set.
    folds, manifest = ddr.read_manifest(digest, verify=verify, splits=("train", "val"))
    if manifest != MANIFEST:
        raise ValueError("Incompatible screened lesion cache")
    if smoke:
        folds["val"] = [next(row for row in folds["val"] if all(row["areas"]))]
    return rows, folds, digest


class Fundus:
    """Epoch-indexed augmentation independent of process scheduling and of the DDR task."""
    def __init__(self, frame, seed):
        self.names = frame.image.tolist()
        self.labels = torch.tensor(frame.level.tolist(), dtype=torch.long)
        self.seed = seed
        self.root = detail_cache(1024)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, key):
        epoch, index = key if isinstance(key, tuple) else (0, key)
        rgb, support = read_detail(self.root / f"{self.names[index]}.png", 1024)
        if epoch:
            rng = np.random.RandomState([self.seed, epoch, index])
            rgb, support = augment_detail(rgb, support, DETAIL_1024_AUGMENTATION, rng=rng)
        return torch.from_numpy(rgb), torch.from_numpy(support[None]), self.labels[index], index


def eye_loader(frame, cfg, train):
    dataset = Fundus(frame, cfg.seed)
    n = cfg.workers if train else min(cfg.workers, 2)
    return DataLoader(dataset, sampler=EpochOrder(dataset) if train else None, batch_size=cfg.batch,
                      num_workers=n, persistent_workers=bool(n), worker_init_fn=ddr.worker_init,
                      prefetch_factor=2 if n else None, pin_memory=True,
                      generator=torch.Generator().manual_seed(cfg.seed))


def loaders(frame, external, cfg, joint):
    eye = eye_loader(frame, cfg, True)
    steps = math.ceil(len(frame)/cfg.effective)
    aux = ddr.loader(external, cfg.ddr_batch, min(2, cfg.workers), cfg.seed,
                     steps*cfg.ddr_batch) if joint else None
    return eye, aux


class DetailGrades(nn.Module):
    """The exported architecture contains no localization layers."""
    def __init__(self, encoder=None, *, update_bn=False, dr01=False):
        super().__init__()
        self.encoder = DetailEncoder() if encoder is None else encoder
        self.readout = PoolClassifier()
        self.update_bn = update_bn
        self.dr01 = dr01

    def train(self, mode=True):
        super().train(mode)
        if not self.update_bn:
            for layer in self.encoder.modules():
                if isinstance(layer, nn.BatchNorm2d):
                    layer.eval()
        return self

    def forward(self, image, support):
        embedding = encode_detail(self.encoder, self.readout.pool, image, support)[0]
        with torch.autocast(image.device.type, enabled=False):
            logits = self.readout.head(embedding.float())
        return logits[:, :2] if self.dr01 else logits


def fingerprint(model):
    h = sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def head_state(aux):
    return {name: layer.state_dict() for name, layer in (("lateral", aux.lateral), ("spatial", aux.spatial))}


def restore_head(aux, weights):
    if set(weights) != {"lateral", "spatial"}:
        raise ValueError("Invalid localization head state")
    for name in weights:
        getattr(aux, name).load_state_dict(weights[name], strict=True)


class DomainBatchNorm:
    """Keep distinct DDR running buffers with the same affine parameters as EyePACS."""

    fields = ("running_mean", "running_var", "num_batches_tracked")

    def __init__(self, encoder):
        self.layers = {name: layer for name, layer in encoder.named_modules()
                       if isinstance(layer, nn.BatchNorm2d)}
        self.buffers = {name: {field: getattr(layer, field).detach().clone() for field in self.fields}
                        for name, layer in self.layers.items()}

    @contextmanager
    def use(self, training):
        original = {name: (layer.training, {field: getattr(layer, field) for field in self.fields})
                    for name, layer in self.layers.items()}
        try:
            for name, layer in self.layers.items():
                layer.train(training)
                for field in self.fields:
                    setattr(layer, field, self.buffers[name][field])
            yield
        finally:
            for name, layer in self.layers.items():
                was_training, buffers = original[name]
                layer.train(was_training)
                for field, value in buffers.items():
                    setattr(layer, field, value)

    def restore(self, saved):
        if saved.keys() != self.buffers.keys():
            raise ValueError("Invalid DDR BatchNorm layers in checkpoint")
        for name, buffers in self.buffers.items():
            if saved[name].keys() != buffers.keys():
                raise ValueError("Invalid DDR BatchNorm buffers in checkpoint")
            for field, buffer in buffers.items():
                buffer.copy_(saved[name][field])


def initialize(digest, joint, cfg=None):
    if isinstance(cfg, ScratchProtocol):
        model = DetailGrades(update_bn=True, dr01=isinstance(cfg, DR01ScratchProtocol))
        model.to(DEVICE, memory_format=torch.channels_last).train()
        initial = fingerprint(model)
        aux = None
        if joint:
            with torch.random.fork_rng(devices=[]):
                aux = LesionPretext(model.encoder)
                aux.presence = nn.Identity()
            aux.to(DEVICE, memory_format=torch.channels_last)
            aux.ddr_bn = DomainBatchNorm(model.encoder)
        return model, aux, initial
    if sha256_file(POOL_FILE) != POOL_SHA:
        raise ValueError("Unexpected five-class readout checkpoint")
    base = source_model(digest)
    model = DetailGrades(base.encoder.requires_grad_(True))
    ck = torch.load(POOL_FILE, map_location="cpu", weights_only=True)["checkpoint"]
    if (ck["epoch"] != 20 or ck["split_sha256"] != digest or ck["data"]["source_sha256"] != LOCAL_SHA
            or ck["experiment"] != POOL_FILE.parent.parent.name):
        raise ValueError("Pooling source mismatch")
    model.readout.load_state_dict(ck["model_state_dict"], strict=True)
    initial = fingerprint(model)
    aux = None
    if joint:
        # Keep weight initialization and all EyePACS dropout draws identical between arms.
        with torch.random.fork_rng(devices=[]):
            path = DDR_DIR / "best_localization_ap_model.pt"
            if sha256_file(path) != DDR_SHA:
                raise ValueError("Unexpected localization checkpoint")
            saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            if (saved["epoch"] != 24 or saved["data"]["manifest_sha256"] != MANIFEST
                    or saved["data"]["source_sha256"] != LOCAL_SHA or saved["split_sha256"] != digest):
                raise ValueError("DDR source mismatch")
            aux = LesionPretext(model.encoder)
            aux.presence = nn.Identity()
            state = saved["model_state_dict"]
            restore_head(aux, {part: {k[len(part)+1:]: v for k, v in state.items() if k.startswith(part+".")}
                               for part in ("lateral", "spatial")})
        if initial != fingerprint(model):
            raise RuntimeError("DDR initialization changed the classifier")
        aux.to(DEVICE, memory_format=torch.channels_last).train()
    model.to(DEVICE, memory_format=torch.channels_last).train()
    return model, aux, initial


def groups_of(encoder):
    return [list(layer.parameters()) for layer in (encoder.stem, *encoder.stages)]


def optimizer_for(model, aux, cfg):
    trunk = groups_of(model.encoder)
    spec = [("early", sum(trunk[:3], [])), ("late", sum(trunk[3:], [])),
            ("projection", list(model.encoder.projection.parameters())),
            ("pool", list(model.readout.pool.parameters())), ("head", list(model.readout.head.parameters()))]
    if aux is not None:
        if aux.encoder is not model.encoder:
            raise ValueError("Missing shared encoder")
        spec.append(("localization", list(aux.lateral.parameters()) + list(aux.spatial.parameters())))
    groups = []
    for name, params in spec:
        for decay in (True, False):
            part = [p for p in params if (p.ndim > 1) == decay]
            groups.append(dict(name=name, params=part, lr=getattr(cfg, name+"_lr"),
                               base_lr=getattr(cfg, name+"_lr"), weight_decay=cfg.decay if decay else 0.))
    return torch.optim.AdamW(groups, fused=True)


def schedule(opt, epoch, cfg):
    # A gentle first epoch, then cosine decay to 10% of each peak.
    factor = .4 if epoch == 1 else .55 + .45 * math.cos(math.pi * (epoch-2) / max(cfg.epochs-2, 1))
    if isinstance(cfg, ScratchProtocol):
        warmup = min(cfg.warmup, cfg.epochs - 1)
        if epoch <= warmup:
            factor = .2 + .8 * (epoch-1) / max(warmup-1, 1)
        else:
            factor = .55 + .45 * math.cos(math.pi * (epoch-warmup) / (cfg.epochs-warmup))
    rates = {}
    for group in opt.param_groups:
        group["lr"] = group["base_lr"] * factor
        rates["lr_"+group["name"]] = group["lr"]
    return rates


def localization(aux, batch):
    packed, known = (a.to(DEVICE, non_blocking=True) for a in batch)
    truth, valid = aux.labels(packed[:, :, :, 3], known)
    image = specialist_normalize(packed[:, :, :, :3].contiguous(), aux.mean, aux.std)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = aux.localize(list(aux.encoder.spatial_features(image)))
    return masked_focal(logits, truth, valid), logits, truth, valid


def ddr_bn_context(aux, training):
    return aux.ddr_bn.use(training) if hasattr(aux, "ddr_bn") else nullcontext()


def dr01_margin(logits):
    return logits[:, 1] - logits[:, 0]


def conditional_loss(z, y, denominators):
    """Scale each microbatch loss by the full accumulation window."""
    if z.shape[1] == 2:
        bce = F.binary_cross_entropy_with_logits(dr01_margin(z), y.to(z.dtype), reduction="sum") / denominators[0]
        return bce, bce
    ce = F.cross_entropy(z, y, reduction="sum") / denominators[0]
    total = ce
    for i, (low, weight) in enumerate(((0, .5), (2, .25)), 1):
        inside = (y == low) | (y == low+1)
        pair = F.cross_entropy(z[:, low:low+2], (y-low).clamp(0, 1), reduction="none")
        total = total + weight * (pair * inside).sum() / denominators[i]
    return total, ce


def blend(groups, classification, target, stage_cap):
    """Scale only localization gradients entering the shared trunk, before clipping and AdamW."""
    cls = [torch.cat([v.flatten() for v in group]) for group in classification]
    loc = [torch.cat([p.grad.flatten() for p in group]) for group in groups]
    cn = torch.stack([x.norm() for x in cls])
    dn = torch.stack([x.norm() for x in loc])
    c, d = cn.norm(), dn.norm()
    eps = 1e-12
    weight = torch.minimum(target*c/d.clamp_min(eps), (stage_cap*cn/dn.clamp_min(eps)).amin())
    weight = torch.where(d > eps, weight, 0.)
    cosine = sum(torch.dot(a, b) for a, b in zip(cls, loc, strict=True)) / (c*d).clamp_min(eps)
    for group, original in zip(groups, classification, strict=True):
        for p, grad in zip(group, original, strict=True):
            p.grad.mul_(weight).add_(grad)
    return torch.stack((c, d, weight, weight*d/c.clamp_min(eps), (weight*dn/cn.clamp_min(eps)).amax(), cosine))


GRAD_KEYS = ("classification_norm", "localization_norm", "weight", "ratio", "stage_max", "cosine")


def update(model, aux, optimizer, window, external, norm, cfg, task_seed, progress=None):
    """One optimizer step. Consume EyePACS first, then DDR to avoid retaining two graphs."""
    optimizer.zero_grad(set_to_none=True)
    labels = torch.cat([b[2] for b in window])
    counts = (len(labels),)
    if not isinstance(cfg, DR01ScratchProtocol):
        counts += (max(1, int((labels < 2).sum())), max(1, int(((labels >= 2) & (labels <= 3)).sum())))
    totals = torch.zeros(2, device=DEVICE)
    for rgb, support, y, _ in window:
        image = specialist_normalize(rgb.to(DEVICE, non_blocking=True), *norm)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model(image, support.to(DEVICE, non_blocking=True))
        pieces = torch.stack(conditional_loss(z, y.to(DEVICE, non_blocking=True), counts))
        pieces[0].backward()
        totals.add_(pieces.detach())
        if progress is not None:
            progress(len(y), pieces[0].detach(), len(labels))
    info = {}
    if aux is not None:
        groups = groups_of(model.encoder)
        original = [[p.grad for p in group] for group in groups]
        for group in groups:
            for p in group:
                p.grad = None
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]), ddr_bn_context(aux, True):
            torch.cuda.manual_seed(task_seed)
            loss = localization(aux, external)[0]
            loss.backward()
        stats = blend(groups, original, cfg.target, cfg.stage_cap)
        info = dict(zip(GRAD_KEYS, stats.tolist(), strict=True))
        info["localization_loss"] = float(loss.detach())
        torch.nn.utils.clip_grad_norm_([*aux.lateral.parameters(), *aux.spatial.parameters()],
                                      1., error_if_nonfinite=True)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    info.update(classification_loss=float(totals[0]), ce=float(totals[1]), images=len(labels))
    return info
