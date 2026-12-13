"""Frozen MA evidence per tile; full spatial fields never leave the GPU."""
import argparse
from time import perf_counter

import torch
from torch.nn import functional as F

from src.classification.detail_data import transfer_detail_inputs
from src.classification.detail_lesion_data import read_manifest
from src.classification.detail_multitask_data import atomic_save, image_loader
from src.classification.detail_patch_cache import ARMS, BOXES, EXPORT, blocks, encoders, roster
from src.classification.detail_spatial import CFG, DEVICE, STORE, SpatialProbe, encode, probe_dir
from src.classification.evaluation import sha256_file
from src.classification.lens_detail_lesions import LesionPretext
from src.classification.lens_dual import DetailEncoder


DECODER = EXPORT.with_name("best_localization_ap_model.pt")
DECODER_SHA = "d9e67931aed2525164a55594993c70b08e8c79f0df2137bd28eeed1590d1dec8"
CHANNELS = {"detail": 16, "pretrained": 16, "decoder": 32}


def sources(run_id):
    rows, info = roster()
    _, digest = read_manifest(info["split_sha256"])
    sha = {arm: sha256_file(probe_dir(arm, run_id) / "final_model.pt") for arm in ARMS}
    if sha256_file(DECODER) != DECODER_SHA:
        raise ValueError("Unexpected localization checkpoint")
    return rows, dict(**info, external_sha256=digest, spatial_format=1, probe_sha256=sha, decoder_sha256=DECODER_SHA)


def models(run_id, info):
    encs = encoders(info)
    probes = []
    for arm in ARMS:
        ck = torch.load(probe_dir(arm, run_id) / "final_model.pt", map_location="cpu", weights_only=True)
        if (ck["epoch"] != CFG["epochs"] or ck["run_id"] != run_id or ck["experiment"] != probe_dir(arm, run_id).parent.name
                or any(info[k] != v for k, v in ck["data"].items())):
            raise ValueError("Wrong spatial readout")
        probe = SpatialProbe()
        probe.load_state_dict(ck["model_state_dict"], strict=True)
        probes.append(probe.eval().requires_grad_(False).to(DEVICE, memory_format=torch.channels_last))
    head = LesionPretext(DetailEncoder())
    saved = torch.load(DECODER, weights_only=True, map_location="cpu")
    if saved["epoch"] != 24 or saved["data"]["manifest_sha256"] != info["external_sha256"]:
        raise ValueError("Incompatible decoder")
    head.load_state_dict(saved["model_state_dict"], strict=True)
    for k, v in encs[1].state_dict().items():
        if not torch.equal(v.cpu(), head.encoder.state_dict()[k]):
            raise ValueError("Head and encoder mismatch")
    return encs, probes, head.eval().requires_grad_(False).to(DEVICE, memory_format=torch.channels_last)


def decode_ma(head, maps):
    field = head.lateral[0](F.max_pool2d(maps[0], 2))
    for layer, feature in zip(head.lateral[1:], maps[1:], strict=True):
        field = field + F.interpolate(layer(feature), size=field.shape[-2:], mode="bilinear", align_corners=False)
    hidden = head.spatial[:-1](field)
    return head.spatial[-1](hidden)[:, :1].float(), hidden


def decoder_output(head, maps, projected):
    return *decode_ma(head, maps), head.presence(projected)[:, :1].float()


def ownership(device):
    # Assign cell centres in overlapping tiles to their closest tile centre.
    centers = sorted({y+144 for y, _, _, _ in BOXES})
    limits = [0] + [(a+b)/2 for a, b in zip(centers, centers[1:])] + [1024]
    def keep(start):
        i = centers.index(start+144)
        coords = torch.arange(72, device=device)*4 + start + 2
        return (coords >= limits[i]) & (coords < limits[i+1])
    return torch.stack([keep(y)[:, None] & keep(x)[None, :] for y, x, _, _ in BOXES])


def summarize(logits, hidden, valid, projected, raw=None):
    """One local candidate per tile, plus the same head's ordinary spatial mean as control."""
    s = logits.flatten(1)
    v = valid.flatten(1)
    x = hidden.flatten(2)
    peak, pos = s.masked_fill(~v, -torch.inf).max(dim=1)
    at_peak = x.gather(2, pos[:, None, None].expand(-1, x.shape[1], 1)).squeeze(2)
    avg = (x*v[:, None]).sum(2, dtype=torch.float32)/v.sum(1, keepdim=True).clamp_min(1)
    mean = (s*v).sum(1)/v.sum(1).clamp_min(1)
    values = [peak[:, None], mean[:, None], projected]
    if raw is not None:
        values.append(raw)
    out = torch.cat([*values, at_peak, avg], dim=1)
    return out.masked_fill(~v.any(dim=1, keepdim=True), 0).view(-1, len(BOXES), out.shape[1])


@torch.inference_mode()
def extract(inputs, fitted, owned):
    image, support = inputs
    encs, probes, decoder = fitted
    patches = torch.stack([image[:, :, y:h, x:w] for y, x, h, w in BOXES], 1)
    retina = torch.stack([support[:, :, y:h, x:w] for y, x, h, w in BOXES], 1)
    patches = patches.flatten(0, 1).contiguous(memory_format=torch.channels_last)
    valid = F.avg_pool2d(retina.flatten(0, 1).float(), 4).view(len(image), len(BOXES), 72, 72) >= .5
    valid = (valid & owned).flatten(0, 1)
    out = {"valid": valid.flatten(1).any(1).view(len(image), -1)}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for arm, encoder, probe in zip(ARMS, encs, probes, strict=True):
            maps, raw, projected = encode(encoder, patches)
            field, h, before, after = probe(maps, raw, projected)
            out[arm] = summarize(field, h, valid, after, before)
            if arm == "pretrained":
                field, h, after = decoder_output(decoder, maps, projected)
                out["decoder"] = summarize(field, h, valid, after)
    return out


def shards(frame, info, run_id):
    for path, key in blocks(frame, info):
        yield STORE / run_id / path.name, key


def check(block, key):
    valid = block["valid"]
    if (key != block["key"] or valid.shape != (len(key["ids"]), len(BOXES)) or valid.dtype != torch.bool
            or not valid.any(dim=1).all()):
        raise ValueError("Spatial cache roster or support mismatch")
    for name, channels in CHANNELS.items():
        x = block[name]
        count = (3 if name == "decoder" else 4) + 2*channels
        if x.shape != (*valid.shape, count) or not x.isfinite().all() or x[~valid].count_nonzero():
            raise ValueError(f"Bad cache for {name}")


def load(frame, info, run_id):
    values = []
    for path, key in shards(frame, info, run_id):
        block = torch.load(path, weights_only=True, map_location="cpu")
        check(block, key)
        values.append(block)
    return {name: torch.cat([v[name] for v in values]) for name in (*CHANNELS, "valid")}


def prepare(run_id):
    torch.set_num_threads(3)
    rows, info = sources(run_id)
    fitted, owned = models(run_id, info), ownership(DEVICE)
    (STORE / run_id).mkdir(exist_ok=True, parents=True)
    for split, frame in rows.items():
        pending = []
        for path, key in shards(frame, info, run_id):
            if path.exists() and not pending:
                check(torch.load(path, weights_only=True, map_location="cpu"), key)
            else:
                pending.append((path, key))
        if not pending:
            continue
        count = sum(len(key["ids"]) for _, key in pending)
        batches = image_loader(frame.iloc[-count:], batch_size=8, workers=5, prefetch_factor=2)
        mean, std = batches.dataset.mean.cuda(), batches.dataset.std.cuda()
        iterator = iter(batches)
        start = perf_counter()
        done = 0
        for path, key in pending:
            names, chunks = [], []
            while len(names) < len(key["ids"]):
                batch, _, ids = next(iterator)
                chunks.append(extract(transfer_detail_inputs(batch, DEVICE, mean, std), fitted, owned))
                names.extend(ids)
                done += len(ids)
                if done == 128:
                    torch.cuda.synchronize()
                    start = perf_counter()
                if done == 512:
                    torch.cuda.synchronize()
                    print(f"{split} {384/(perf_counter()-start):.1f} paired images/s", flush=True)
            if names != key["ids"]:
                raise ValueError("Patch order changed")
            block = {name: torch.cat([chunk[name] for chunk in chunks]).cpu() for name in chunks[0]}
            block["key"] = key
            check(block, key)
            atomic_save(block, path)
            print(f"{split} {done}/{count}, {perf_counter()-start:.1f}s after warmup, "
                  f"{torch.cuda.max_memory_reserved()/2**30:.2f} GiB reserved", flush=True)
        del iterator, batches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    prepare(parser.parse_args().run_id)
