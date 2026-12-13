"""Small MA probes on frozen Detail. DDR training is separate from EyePACS evaluation."""
from time import perf_counter

from sklearn.metrics import average_precision_score
import torch
from torch import nn
import torch.nn.functional as F

from src.classification.detail_lesion_data import loader, read_manifest
from src.classification.detail_patch_cache import ARMS, CACHE, encoders, roster
from src.classification.dual_data import specialist_normalize
from src.classification.grade_resume import (
    capture_rng, commit_epoch, initialize_run, load_run, repair_epoch, restore_rng, write_run_metadata,
)
from src.classification.lens_detail_lesions import masked_loss
from src.classification.lens_dual import DetailEncoder
from src.classification.result_paths import new_run_id
from src.classification.training_progress import TrainingProgress, report_epoch_start, report_epoch_metrics
from src.eyepacs_paths import CLASSIFICATION_RESULTS


ROOT = CLASSIFICATION_RESULTS / "pretraining/lens_detail"
STORE = CACHE / "spatial"
DEVICE = torch.device("cuda")
CFG = dict(seed=42, epochs=6, samples=4096, batch=128, lr=.002, weight_decay=.01,
           channels=16, selection="final", task="MA_only", version=1)


def mlp(width):
    return nn.Sequential(nn.LayerNorm(width, elementwise_affine=False), nn.Linear(width, 64),
                         nn.GELU(), nn.Dropout(.1), nn.Linear(64, 1))


class SpatialProbe(nn.Module):
    """Three disjoint readouts, with no gradients shared through the frozen features."""
    def __init__(self):
        super().__init__()
        dim = CFG["channels"]
        self.lateral = nn.ModuleList(nn.Sequential(nn.Conv2d(c, dim, 1, bias=False), nn.GroupNorm(4, dim))
                                     for c in DetailEncoder.widths)
        self.local = nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1, bias=False), nn.GroupNorm(4, dim),
                                   nn.GELU(), nn.Dropout2d(.1))
        self.output = nn.Conv2d(dim, 1, 1)
        nn.init.constant_(self.output.bias, -2.)
        self.before = mlp(2 * sum(DetailEncoder.widths))
        self.after = mlp(256)

    def localize(self, maps):
        field = self.lateral[0](F.max_pool2d(maps[0], 2))
        for layer, feature in zip(self.lateral[1:], maps[1:], strict=True):
            field = field + F.interpolate(layer(feature), size=field.shape[-2:], mode="bilinear",
                                          align_corners=False)
        hidden = self.local(field)
        return self.output(hidden).float(), hidden

    def forward(self, maps, raw, projected):
        return *self.localize(maps), self.before(raw).float(), self.after(projected).float()


@torch.no_grad()
def encode(encoder, x):
    maps = list(encoder.spatial_features(x))
    raw = torch.cat([z for f in maps for z in (f.mean((2, 3)), f.amax((2, 3)))], dim=1)
    return maps, raw, encoder.projection(raw)


def prepare_inputs(batch, mean, std):
    pixels, known = (part.to(DEVICE, non_blocking=True) for part in batch)
    x = specialist_normalize(pixels[..., :3].contiguous(), mean, std)
    packed = pixels[..., 3]
    target = F.max_pool2d((packed & 1).float()[:, None], 4)
    support = F.max_pool2d((packed & 16).float()[:, None], 4)
    valid = known[:, :1, None, None] & ((support > 0) | (target > 0))
    return x, target, valid


def losses(out, target, valid):
    field, _, raw, projected = out
    _, focal, after = masked_loss(field, projected, target, valid)
    patch = F.binary_cross_entropy_with_logits(raw, (target*valid).amax((2, 3)), reduction="none")
    keep = valid.any((2, 3))
    before = (patch * keep).sum() / keep.sum().clamp_min(1)
    return torch.stack((focal, before, after))


@torch.no_grad()
def evaluate(encoder, probe, batches, norm):
    probe.eval()
    totals, cells, patch = [], [], []
    for batch in batches:
        x, target, valid = prepare_inputs(batch, *norm)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = probe(*encode(encoder, x))
        totals.append(losses(out, target, valid).cpu() * len(x))
        logits, _, raw, projected = out
        # Each cell belongs to one interior. Patch labels include the full visible halo.
        center = (slice(None), slice(None), slice(4, -4), slice(4, -4))
        cells.append(torch.stack([a[center][valid[center]] for a in (target, logits)]).cpu())
        positive = (target*valid).flatten(1).amax(1)
        peak = logits.masked_fill(~valid, -torch.inf).flatten(1).amax(1)
        patch.append(torch.stack((positive, peak, raw.flatten(), projected.flatten()))[:, valid.flatten(1).any(1)].cpu())
    y, z = torch.cat(cells, dim=1).numpy()
    p, *scores = torch.cat(patch, dim=1).numpy()
    result = dict(val_loss=float(torch.stack(totals).sum()/len(batches.dataset)),
                  val_ma_cell_ap=float(average_precision_score(y, z)), val_positive_cells=int(y.sum()),
                  val_patches=len(p), val_positive_patches=int(p.sum()))
    for key, score in zip(("map", "raw", "projected"), scores, strict=True):
        result[f"val_ma_patch_ap_{key}"] = float(average_precision_score(p, score))
    return result


def probe_dir(arm, run_id):
    return ROOT / f"lens_detail_ma_probe_{arm}" / run_id


def train_probe(arm, encoder, run_id, data, batches, val):
    seed = CFG["seed"]
    torch.manual_seed(seed)
    norm = [torch.tensor(values, device=DEVICE).view(3, 1, 1)
            for values in ((.485, .456, .406), (.229, .224, .225))]
    probe = SpatialProbe().to(DEVICE, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(probe.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"], fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, CFG["epochs"], eta_min=.0002)
    run = probe_dir(arm, run_id)
    meta = dict(experiment=run.parent.name, arm=arm, run_id=run_id, data=data, training=CFG, resume_training=True)
    history = []
    if run.exists():
        saved, state, repair = load_run(run)
        if saved != meta:
            raise ValueError("Incompatible spatial probe protocol")
        if repair:
            write_run_metadata(run, saved)
        if state is not None:
            ck, history = state["checkpoint"], state["history"]
            if ck["epoch"] != len(history) or ck["run_id"] != run_id or ck["experiment"] != run.parent.name:
                raise ValueError("Checkpoint mismatch")
            probe.load_state_dict(ck["model_state_dict"], strict=True)
            opt.load_state_dict(ck["optimizer_state_dict"])
            scheduler.load_state_dict(ck["scheduler_state_dict"])
            restore_rng(state["rng"], DEVICE)
            repair_epoch(run, state)
    else:
        initialize_run(run, meta)
    print("Run directory:", run, flush=True)
    if encoder.training or any(p.requires_grad for p in encoder.parameters()):
        raise ValueError("Encoder must be frozen")
    start = perf_counter()
    for epoch in range(len(history)+1, CFG["epochs"]+1):
        batches.sampler.epoch = epoch
        probe.train()
        report_epoch_start(epoch, CFG["epochs"], sum(p.numel() for p in probe.parameters()))
        total = torch.zeros(3, device=DEVICE)
        with TrainingProgress(len(batches)) as progress:
            for i, batch in enumerate(batches):
                x, target, valid = prepare_inputs(batch, *norm)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = probe(*encode(encoder, x))
                parts = losses(out, target, valid)
                parts.sum().backward()
                for branch in (probe.lateral, probe.local, probe.output, probe.before, probe.after):
                    torch.nn.utils.clip_grad_norm_(branch.parameters(), 1., error_if_nonfinite=True)
                if i == 0 and (any(p.grad is None for p in probe.parameters()) or
                               any(p.grad is not None for p in encoder.parameters())):
                    raise RuntimeError("Unexpected gradient flow")
                opt.step()
                total += parts.detach()
                progress.update(float(total.sum()/(i+1)))
        scores = evaluate(encoder, probe, val, norm)
        scores.update(epoch=epoch, learning_rate=opt.param_groups[0]["lr"], train_loss=float(total.sum()/len(batches)))
        scores.update(zip(("train_focal", "train_raw_bce", "train_projected_bce"), (total/len(batches)).tolist()))
        history.append(scores)
        scheduler.step()
        report_epoch_metrics(scores, "Train loss: {train_loss:.4f}", "Val loss: {val_loss:.4f}")
        ck = dict(experiment=run.parent.name, epoch=epoch, run_id=run_id, data=data, metrics=scores,
                  model_state_dict=probe.state_dict(), optimizer_state_dict=opt.state_dict(),
                  scheduler_state_dict=scheduler.state_dict())
        selectors = {"final_model.pt": "val_ma_cell_ap"} if epoch == CFG["epochs"] else {}
        commit_epoch(run, ck, history, selectors,
                     dict(metadata=meta, early_stopping=None, stopped=False, rng=capture_rng(DEVICE)))
    print(arm, history[-1], "seconds", round(perf_counter()-start, 1), flush=True)


def fit(run_id=None):
    torch.set_num_threads(3)
    _, info = roster()
    rows, digest = read_manifest(info["split_sha256"])
    source = encoders(info)
    run_id = run_id or new_run_id()
    data = dict(**info, external_sha256=digest)
    # Both arms see exactly the same crops, all on images with a positive MA mask.
    parts = {s: [r for r in rows[s] if r["areas"][0]] for s in ("train", "val")}
    training = loader(parts["train"], CFG["batch"], 4, CFG["seed"], CFG["samples"])
    val = loader(parts["val"], CFG["batch"], 2, CFG["seed"])
    for arm, encoder in zip(ARMS, source, strict=True):
        train_probe(arm, encoder, run_id, data, training, val)
    return run_id


if __name__ == "__main__":
    import argparse
    import re

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-id")
    args = parser.parse_args()
    if args.resume_id and not re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{8}", args.resume_id):
        parser.error("Expected a standard project run ID")
    fit(args.resume_id)
