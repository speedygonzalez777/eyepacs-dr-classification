"""Development-only access to the two frozen LensNet representations and optional KD targets."""
from pathlib import Path
import json

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.classification.dataset import EyePACSDataset
from src.classification.detail_embedding_cache import cache_key, check_cache
from src.classification.detail_multitask_data import LOCAL_SHA, PROBES, source_model
from src.classification.evaluation import sha256_file
from src.classification.grade_resume import save_checkpoint
from src.classification.lens_v4 import BoundaryHead, EXPERIMENTS, GLOBAL_DIM, LensV4
from src.classification.lesion_cache import LENS_PATH, LENS_SHA, blocks, cohorts, load_lens
from src.classification.train_convnext_tiny_5class import create_grade_model
from src.eyepacs_paths import CLASSIFICATION_RESULTS, PREPROCESSED_ROOT, PROJECT_ROOT


ROOT = PROJECT_ROOT / "runs/lens-v4"
DETAIL_RUN = "20261213T171708Z-3e88747e"
DETAIL_EXPERIMENT = "lens_detail_5class_multitask_1024_scratch"
DETAIL_EXPORT = PROJECT_ROOT / "checkpoints" / DETAIL_EXPERIMENT / DETAIL_RUN / "detail_classifier.pt"
FULL_SOURCE = {
    "global": dict(run_id=LENS_PATH.parent.name, epoch=72, sha256=LENS_SHA),
    "detail": dict(run_id=DETAIL_RUN, epoch=35, experiment=DETAIL_EXPERIMENT,
                   sha256="83bae0b4e2df3799573242f59921231aa02a73be3aaab1c0d6ef3b08056dd2d7"),
}
GLOBAL_CACHE = PROJECT_ROOT / "runs/fundus-lesions/clean-dataset-external-b4"
DETAIL_CACHE = PROBES / "embeddings"
PICO_RUN = "20261204T182219Z-45c9f263"
PICO_SHA = "b23140e65fea8f984aeaaeca1e23f1f10ae70c6dc9bcdfaf00cfc694d76d1992"
PICO = (CLASSIFICATION_RESULTS / "transfer_learning/convnextv2_pico/convnextv2_pico_5class"
        / PICO_RUN / "best_model.pt")


def check_patients(rows):
    if set(rows) != {"train", "val"}:
        raise ValueError("Only train and validation are allowed")
    for split, part in rows.items():
        if (part.empty or not part.split.eq(split).all() or not part.image.is_unique
                or part.patient_id.isna().any() or set(part.level) != set(range(5))):
            raise ValueError(f"Invalid {split} roster")
    if set(rows["train"].patient_id) & set(rows["val"].patient_id):
        raise ValueError("Patient overlap")


def subset(rows, sample):
    if sample is None:
        return rows
    if sample < 1:
        raise ValueError("Positive sample size required")
    result = {s: part.groupby("level", sort=False).head(sample) for s, part in rows.items()}
    if any(len(part) != 5 * sample for part in result.values()):
        raise ValueError("Insufficient examples per grade")
    return result


def read_vectors(sample=None):
    rows, digest = cohorts()
    check_patients(rows)
    selected = subset(rows, sample)
    hashes, vectors = {}, {}
    # Reuse only the 192-dimensional tensor. No lesion statistics, maps or segmenter weights.
    for split, frame in rows.items():
        global_parts, local_parts = [], []
        for _, path, part in blocks(GLOBAL_CACHE, {split: frame}):
            state = torch.load(path, weights_only=True, map_location="cpu")
            key, x = state["key"], state["embedding"]
            if (key["manifest_sha256"] != digest or key["lens_sha256"] != LENS_SHA
                    or key["lens_precision"] != "bf16" or key["sample"] is not None
                    or key["images"] != part.image.tolist() or key["grades"] != part.level.tolist()
                    or x.shape != (len(part), GLOBAL_DIM) or x.dtype != torch.float32 or not x.isfinite().all()):
                raise ValueError(f"Invalid global embedding block: {path}")
            global_parts.append(x)
            hashes[f"global/{path.name}"] = sha256_file(path)
        for i in range(0, len(frame), 2048):
            part = frame.iloc[i:i + 2048]
            path = DETAIL_CACHE / f"{split}-{i:05d}.pt"
            state = torch.load(path, weights_only=True, map_location="cpu")
            check_cache(state, cache_key(part, digest))
            local_parts.append(state["embedding"])
            hashes[f"detail/{path.name}"] = sha256_file(path)
        ids = frame.index.get_indexer(selected[split].index)
        if (ids < 0).any():
            raise ValueError("Missing selected image")
        vectors[split] = torch.cat((torch.cat(global_parts), torch.cat(local_parts)), 1)[ids]
    return selected, vectors, dict(manifest_sha256=digest, global_sha=LENS_SHA, detail_sha=LOCAL_SHA,
                                   sample=sample, shards=hashes)


def teacher_key(frame, digest):
    if not frame.split.eq("train").all() or not frame.image.is_unique:
        raise ValueError("KD requires training rows only")
    part = frame[frame.level.isin([2, 3])]
    return dict(sha256=PICO_SHA, run=PICO_RUN, epoch=7, split=digest, preprocessing="crop_resize",
                images=part.image.tolist(), grades=part.level.tolist(), precision="cuda_bf16", batch=16)


def teacher_path(sample):
    return ROOT / ("pico23_train.pt" if sample is None else f"pico23_smoke_{sample}.pt")


def teacher_targets(frame, digest, sample):
    path = teacher_path(sample)
    data = torch.load(path, map_location="cpu", weights_only=True)
    key = teacher_key(frame, digest)
    m = data["margin"]
    if data["key"] != key or m.shape != (len(key["images"]),) or not m.isfinite().all():
        raise ValueError("Incompatible teacher cache")
    out = torch.zeros(len(frame))
    out[torch.from_numpy(frame.level.isin([2, 3]).to_numpy(copy=True))] = m
    return out, sha256_file(path)


@torch.inference_mode()
def prepare_teacher(sample=None):
    rows, digest = cohorts()
    check_patients(rows)
    frame = subset(rows, sample)["train"]
    key = teacher_key(frame, digest)
    path = teacher_path(sample)
    if path.exists():
        teacher_targets(frame, digest, sample)
        return path
    if sha256_file(PICO) != PICO_SHA:
        raise ValueError("Unexpected Pico checkpoint digest")
    ck = torch.load(PICO, weights_only=True, map_location="cpu", mmap=True)
    if (ck["run_id"], ck["epoch"], ck["model_name"], ck["preprocessing"], ck["image_size"],
            ck["split_sha256"]) != (PICO_RUN, 7, "convnextv2_pico", "crop_resize", 512, digest):
        raise ValueError("Pico does not match the clean cohort or preprocessing")
    model = create_grade_model(False, .3, "convnextv2_pico")
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.cuda().to(memory_format=torch.channels_last).eval()
    root = PREPROCESSED_ROOT / "crop_resize_512"
    ds = EyePACSDataset(frame[frame.level.isin([2, 3])], root, preprocessed_dir=root,
                        use_grade_labels=True, include_names=True, preprocessing="crop_resize")
    margins, images = [], []
    for x, _, names in DataLoader(ds, batch_size=key["batch"], shuffle=False):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = model(x.cuda().contiguous(memory_format=torch.channels_last)).float()
        margins.append((z[:, 3] - z[:, 2]).cpu())
        images.extend(Path(name).stem for name in names)
    m = torch.cat(margins)
    if images != key["images"] or not m.isfinite().all():
        raise ValueError("Invalid teacher extraction")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(path, {"key": key, "margin": m})
    return path


def full_split_model(head, digest, device):
    """Keep the original EyePACS encoder buffers and learned pooling, discard both classifiers."""
    from src.classification.train_detail_joint import load_classifier

    if sha256_file(DETAIL_EXPORT) != FULL_SOURCE["detail"]["sha256"]:
        raise ValueError("Unexpected archived Detail classifier")
    local, artifact = load_classifier(DETAIL_EXPORT)
    if (artifact["smoke"] or artifact["split_sha256"] != digest or
            any(artifact[k] != FULL_SOURCE["detail"][k] for k in ("run_id", "epoch", "experiment"))):
        raise ValueError("Incompatible Detail training source")
    global_encoder = load_lens(digest, device)
    global_encoder.classifier[-1] = nn.Identity()
    return LensV4(global_encoder, local.encoder, local.readout.pool, head).to(
        device=device, memory_format=torch.channels_last).eval()


def image_model(head, digest, device):
    global_encoder = load_lens(digest, device)
    # forward_embedding stops before the last module.
    global_encoder.classifier[-1] = nn.Identity()
    local = source_model(digest) if head.has_detail else None
    return LensV4(global_encoder, local.encoder if local else None,
                  local.pool if local else None, head).to(device).eval()


def load_head(run, last=False, *, checkpoint_path=None):
    data = json.loads((run / "config.json").read_text(encoding="utf-8"))
    if last and checkpoint_path is not None:
        raise ValueError("Choose either the last checkpoint or an explicit checkpoint")
    path = checkpoint_path or run / ("last_checkpoint.pt" if last else "best_macro_f1_model.pt")
    saved = torch.load(path, weights_only=True, map_location="cpu")
    ck = saved.get("checkpoint", saved)
    variant = data["variant"]
    if (data.get("lens_v4_format") != 1 or data["experiment"] != EXPERIMENTS[variant]
            or ck["experiment"] != data["experiment"] or ck["teacher"] != data["teacher"]
            or ck["run_id"] != data["run_id"] or data["run_id"] != run.name or ck["data"] != data["data"]
            or ck["split_sha256"] != data["data"]["manifest_sha256"]):
        raise ValueError("Mismatched V4 checkpoint")
    weights = ck["model_state_dict"]
    head = BoundaryHead(variant, weights["center"], weights["scale"])
    head.load_state_dict(weights, strict=True)
    return head.eval(), data, ck["epoch"]


def load_image_model(run: Path, device="cuda", *, last=False, checkpoint_path=None):
    head, data, _ = load_head(run, last, checkpoint_path=checkpoint_path)
    _, digest = cohorts()
    if (data["data"]["manifest_sha256"] != digest or data["data"]["global_sha"] != LENS_SHA
            or data["data"]["detail_sha"] != LOCAL_SHA):
        raise ValueError("Unexpected encoder identity")
    return image_model(head, digest, device)
