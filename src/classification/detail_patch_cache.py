"""Matched frozen 1024 Detail patch tables for the DDR transfer control."""
from copy import deepcopy
from time import perf_counter

import torch

from src.classification.detail_data import transfer_detail_inputs
from src.classification.detail_multitask_data import LOCAL_SHA, atomic_save, image_loader, source_model
from src.classification.evaluation import sha256_file
from src.classification.lens_dual import encode_detail, patch_boxes
from src.classification.lesion_cache import cohorts
from src.eyepacs_paths import CLASSIFICATION_RESULTS, PROJECT_ROOT


PRETRAIN = "20261213T003248Z-fe652c46"
EXPORT = CLASSIFICATION_RESULTS / "pretraining/lens_detail/lens_detail_lesions_ddr" / PRETRAIN / "detail_encoder.pt"
DDR_SHA = "8472b9b99f101fe772306535b95f0a901fe9c38363e5f0caf3a6eb20178acd2a"
CACHE = PROJECT_ROOT / "runs/lens_detail_patches" / PRETRAIN
ARMS = ("detail", "pretrained")
BLOCK = 2048
BOXES = patch_boxes(1024, 1024)


def roster():
    rows, digest = cohorts()
    if (set(rows["train"].patient_id) & set(rows["val"].patient_id)
            or any(not r.split.eq(s).all() or not r.image.is_unique for s, r in rows.items())):
        raise ValueError("Invalid development roster")
    if sha256_file(EXPORT) != DDR_SHA:
        raise ValueError("Unexpected DDR encoder")
    info = dict(schema=1, split_sha256=digest, source_sha256=LOCAL_SHA, encoder_sha256=DDR_SHA,
                preprocessing="crop_clahe_resize_1024_with_support", precision="cuda_bf16",
                boxes=[list(box) for box in BOXES])
    return rows, info


def encoders(info, device="cuda"):
    item = torch.load(EXPORT, map_location="cpu", weights_only=True)
    if (item["smoke"] or item["run_id"] != PRETRAIN or item["epoch"] != 24
            or any(item["data"][k] != info[k] for k in ("split_sha256", "source_sha256"))):
        raise ValueError("Incompatible pretraining protocol")
    old = source_model(info["split_sha256"]).encoder
    new = deepcopy(old)
    new.load_state_dict(item["encoder_state_dict"], strict=True)
    return [encoder.requires_grad_(False).eval().to(device) for encoder in (old, new)]


def blocks(frame, info):
    split = frame.split.iloc[0]
    for offset in range(0, len(frame), BLOCK):
        rows = frame.iloc[offset:offset+BLOCK]
        key = dict(**info, split=split, ids=rows.image.tolist(), grades=rows.level.tolist(),
                   patients=rows.patient_id.astype(str).tolist())
        yield CACHE / f"{split}-{offset:05d}.pt", key


def verify(block, key):
    valid = block["valid"]
    if (block["key"] != key or valid.dtype != torch.bool or not valid.any(dim=1).all()
            or valid.shape != (len(key["ids"]), len(BOXES))):
        raise ValueError("Incorrect patch roster or support")
    for arm in ARMS:
        x = block[arm]
        if x.shape != (*valid.shape, 256) or x.dtype != torch.float32 or not x.isfinite().all():
            raise ValueError(f"Bad {arm} embeddings")
    if torch.equal(block[ARMS[0]], block[ARMS[1]]):
        raise ValueError("Identical encoder outputs")


def load_patches(frame, info):
    values = []
    for path, key in blocks(frame, info):
        block = torch.load(path, weights_only=True, map_location="cpu")
        verify(block, key)
        values.append(block)
    return {name: torch.cat([v[name] for v in values]) for name in (*ARMS, "valid")}


def before_pool(patches, valid):
    return patches, valid


@torch.inference_mode()
def prepare():
    torch.set_num_threads(3)
    rows, info = roster()
    models = encoders(info)
    CACHE.mkdir(parents=True, exist_ok=True)
    print(torch.cuda.get_device_name(), "patches/image", len(BOXES), flush=True)
    for split, frame in rows.items():
        pending = []
        for path, key in blocks(frame, info):
            if path.exists() and not pending:
                verify(torch.load(path, weights_only=True, map_location="cpu"), key)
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
            chunks = {arm: [] for arm in (*ARMS, "valid")}
            names = []
            while len(names) < len(key["ids"]):
                batch, _, ids = next(iterator)
                inputs = transfer_detail_inputs(batch, torch.device("cuda"), mean, std)
                names.extend(ids)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    for arm, encoder in zip(ARMS, models, strict=True):
                        x, mask = encode_detail(encoder, before_pool, *inputs)
                        chunks[arm].append(x.float())
                    chunks["valid"].append(mask)
                done += len(ids)
                if done == 128:
                    torch.cuda.synchronize()
                    start = perf_counter()
                if done == 512:
                    torch.cuda.synchronize()
                    print(f"{split} paired images/s {384/(perf_counter()-start):.1f}", flush=True)
            if names != key["ids"]:
                raise ValueError("Image order changed during patch extraction")
            block = {arm: torch.cat(parts).cpu() for arm, parts in chunks.items()}
            block["key"] = key
            verify(block, key)
            atomic_save(block, path)
            print(f"{split} {done}/{count}, {perf_counter()-start:.1f}s after warmup, "
                  f"{torch.cuda.max_memory_reserved()/2**30:.2f} GiB reserved", flush=True)
        del iterator, batches


if __name__ == "__main__":
    prepare()
