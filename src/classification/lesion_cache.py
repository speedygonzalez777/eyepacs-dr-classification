"""Frozen EyePACS embeddings and fundus lesion measurements."""
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch

from src.classification.evaluation import read_dataset, sha256_file
from src.classification.grade_resume import save_checkpoint
from src.classification.result_paths import resolve_result_path
from src.classification.train_convnext_tiny_5class import create_grade_model
from src.classification.training_config import TrainingConfig
from src.data.preprocessing import load_rgb_image
from src.eyepacs_paths import DATASET_ROOT, PREPROCESSED_ROOT, PROJECT_ROOT

MODEL_REPO = "ClementP/fundus-lesions-segmentation-unet_seresnext50_32x4d"
WEIGHTS = {
    "external": ("afb2708d5ffa1b0c859711a51a9c1f89ad74bd13",
                 "64285d17838e1605c17c42bbd283580d50e29e4c40b474549abda401e07389de", "no-retles/model.safetensors"),
    "main": ("a2cfcb594e483d8baa17f24e1152009641cb9847",
             "a7a7cb45b92328f7c9a8e581eec3944fd435d37fae8cbf340b1319c5f987c6d2", "model.safetensors"),
}
LENS_SHA = "8a14e809b007a202a2a50cd018d542b33e9c0ab28de0dfb550ad6c8c55a454e4"
LENS_PATH = Path("results/classification/knowledge_distillation/lens_v2_tiny/lens_v2_tiny_5class_kd/"
                 "20261210T221431Z-3a6c6509/best_macro_f1_model.pt")
CHANNELS = ("BG", "CTW", "EX", "HE", "MA")
THRESHOLDS = (0.20, 0.50)
SIZE = 1024
BLOCK = 128
SCHEMA = 1
QUADRANTS = ("upper_left", "upper_right", "lower_left", "lower_right")
FEATURES = tuple(
    f"{lesion}_{feature}"
    for lesion in CHANNELS[1:]
    for feature in (
        "mean_probability", "peak_probability", "top_0.1pct_mean",
        *(f"mean_probability_{q}" for q in QUADRANTS),
        *(f"{measure}_{threshold:.2f}" for threshold in THRESHOLDS
          for measure in ("log_components", "area_fraction", *(f"area_fraction_{q}" for q in QUADRANTS))),
    )
)


def get_weights(variant):
    revision, digest, filename = WEIGHTS[variant]
    path = PROJECT_ROOT / "runs/fundus-lesions" / filename
    if not path.is_file():
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(MODEL_REPO, "model.safetensors", revision=revision))
    if sha256_file(path) != digest:
        raise ValueError(f"Unexpected segmenter SHA-256: {path}")
    return path


def load_segmenter(variant, device):
    import torchseg
    from safetensors.torch import load_file

    model = torchseg.create_model("unet", encoder_name="seresnext50_32x4d", encoder_weights=None,
                                  in_channels=3, classes=len(CHANNELS))
    model.load_state_dict({key.removeprefix("model."): value for key, value in load_file(get_weights(variant)).items()},
                          strict=True)
    return model.requires_grad_(False).eval().to(device)


def load_lens(digest, device):
    path = resolve_result_path(LENS_PATH)
    if sha256_file(path) != LENS_SHA:
        raise ValueError(f"Unexpected LensNet SHA-256: {path}")
    config = TrainingConfig(**json.loads(path.with_name("config.json").read_text(encoding="utf-8"))["training"])
    weights = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if weights["split_sha256"] != digest or config.image_size != 512 or config.preprocessing != "crop_clahe_resize":
        raise ValueError("Unexpected LensNet manifest or preprocessing")
    model = create_grade_model(False, config.classifier_dropout, config.model_name, config=config)
    model.load_state_dict(weights["model_state_dict"], strict=True)
    return model.requires_grad_(False).eval().to(device=device, memory_format=torch.channels_last)


def autofit(image):
    """Match the toolkit crop, bicubic resize, zero padding and ROI geometry."""
    intensity = image.max(axis=2)
    roi = (intensity > 0.05 * intensity.max()).astype(np.uint8)
    x, y, width, height = cv2.boundingRect(roi)
    if min(width, height) < 2:
        raise ValueError("No usable fundus field of view")
    # Upstream slices through the exclusive last nonzero coordinate.
    crop = np.s_[y:y + height - 1, x:x + width - 1]
    factor = SIZE / max(height - 1, width - 1)
    resized = cv2.resize(image[crop], None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
    support = cv2.resize(roi[crop], (resized.shape[1], resized.shape[0]))
    h, w = resized.shape[:2]
    pad = ((SIZE - h) // 2, SIZE - h - (SIZE - h) // 2), ((SIZE - w) // 2, SIZE - w - (SIZE - w) // 2)
    return np.pad(resized, (*pad, (0, 0))), np.pad(support, pad).astype(bool)


def lesion_features(probability, support):
    if probability.shape != (len(CHANNELS), *support.shape) or not support.any():
        raise ValueError("Unexpected lesion map shape or empty support")
    if not np.isfinite(probability).all():
        raise ValueError("Non-finite lesion probabilities")
    x, y, width, height = cv2.boundingRect(support.astype(np.uint8))
    top = np.arange(support.shape[0])[:, None] < y + height / 2
    left = np.arange(support.shape[1])[None, :] < x + width / 2
    quadrant_masks = tuple(support & row & col for row in (top, ~top) for col in (left, ~left))

    def mean_in(array, region):
        return array[region].mean() if region.any() else 0.0

    result = []
    for channel in probability[1:]:
        values = channel[support]
        count = max(1, int(np.ceil(0.001 * len(values))))
        result.extend((values.mean(), values.max(), np.partition(values, len(values) - count)[-count:].mean()))
        result.extend(mean_in(channel, region) for region in quadrant_masks)
        for threshold in THRESHOLDS:
            mask = (channel >= threshold) & support
            components, _ = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
            result.extend((np.log1p(components - 1), mask.sum() / len(values)))
            result.extend(mean_in(mask, region) for region in quadrant_masks)
    return torch.tensor(result, dtype=torch.float32)


def cohorts(per_grade=None):
    rows, digest = read_dataset("clean_dataset", development_only=True)
    if per_grade is not None:
        if per_grade < 1:
            raise ValueError("Smoke sample size must be positive")
        rows = rows.groupby(["split", "level"], sort=False).head(per_grade)
    return {split: rows.loc[rows.split.eq(split)] for split in ("train", "val")}, digest


def cache_provenance(digest, segmenter, sample, maps):
    revision, weights, _ = WEIGHTS[segmenter]
    return {"schema": SCHEMA, "manifest_sha256": digest, "lens_sha256": LENS_SHA, "segmenter": segmenter,
            "segmenter_revision": revision, "segmenter_sha256": weights, "resolution": SIZE,
            "features": list(FEATURES), "channels": list(CHANNELS), "sample": sample, "maps": maps,
            "lens_precision": "bf16", "segmenter_precision": "fp32",
            "versions": {package: version(package) for package in ("torch", "torchseg", "timm", "opencv-python")}}


def shard_key(provenance, subset):
    return {**provenance, "images": subset.image.tolist(), "grades": subset.level.tolist()}


def load_shard(path, key):
    saved = torch.load(path, weights_only=True, map_location="cpu")
    count = len(key["images"])
    if saved["key"] != key:
        raise ValueError(f"Stale or incompatible cache at {path}. Choose a new cache directory.")
    for name, width in (("embedding", 192), ("lesion", len(FEATURES))):
        values = saved[name]
        if values.shape != (count, width) or values.dtype != torch.float32 or not values.isfinite().all():
            raise ValueError(f"Invalid {name} cache at {path}")
    return saved


def blocks(directory, rows):
    for split, subset in rows.items():
        for offset in range(0, len(subset), BLOCK):
            yield split, directory / f"{split}-{offset:05d}.pt", subset.iloc[offset:offset + BLOCK]


def normalized(images, device):
    batch = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).to(device, dtype=torch.float32)
    mean = batch.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
    std = batch.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
    return (batch / 255.0 - mean) / std


def save_maps(directory, name, image, probability, support, preview):
    directory.mkdir(exist_ok=True)
    temporary = directory / f"{name}.tmp"
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, rgb=image, probabilities=probability.astype(np.float16),
                            support=support, channels=CHANNELS)
    temporary.replace(directory / f"{name}.npz")
    if preview:
        from matplotlib import pyplot as plt

        fig, axes = plt.subplots(1, 5, figsize=(14, 3))
        axes[0].imshow(image)
        axes[0].set_title(name)
        for index, axis in enumerate(axes[1:], 1):
            axis.imshow(image)
            heat = np.ma.masked_where(~support | (probability[index] < 0.05), probability[index])
            axis.imshow(heat, cmap="turbo", vmin=0.05, vmax=1, alpha=0.72)
            axis.set_title(CHANNELS[index])
        for axis in axes:
            axis.axis("off")
        fig.tight_layout()
        fig.savefig(directory / f"{name}.png", dpi=125)
        plt.close(fig)


@torch.inference_mode()
def build_cache(directory, segmenter, batch_size, sample=None, maps=False):
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    rows, digest = cohorts(sample)
    provenance = cache_provenance(digest, segmenter, sample, maps)
    directory.mkdir(parents=True, exist_ok=True)
    metadata = directory / "provenance.json"
    if metadata.exists():
        if json.loads(metadata.read_text(encoding="utf-8")) != provenance:
            raise ValueError(f"Cache configuration differs in {directory}. Choose a new directory.")
    else:
        with metadata.open("x", encoding="utf-8") as stream:
            json.dump(provenance, stream, indent=2)
    device = torch.device("cuda")
    lens = segment = None
    count = 0
    torch.cuda.reset_peak_memory_stats(device)
    started = perf_counter()
    inference_seconds = 0.0
    for split, path, subset in blocks(directory, rows):
        key = shard_key(provenance, subset)
        if path.exists():
            load_shard(path, key)
            continue
        if lens is None:
            lens, segment = load_lens(digest, device), load_segmenter(segmenter, device)
        embeddings, features = [], []
        for offset in range(0, len(subset), batch_size):
            names = subset.image.iloc[offset:offset + batch_size]
            inputs = [autofit(load_rgb_image(DATASET_ROOT / "train" / f"{name}.jpeg")) for name in names]
            global_images = [load_rgb_image(PREPROCESSED_ROOT / "crop_clahe_resize_512" / f"{name}.png") for name in names]
            if any(image.shape != (512, 512, 3) for image in global_images):
                raise ValueError("Unexpected LensNet cache image shape")
            torch.cuda.synchronize(device)
            tick = perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                embeddings.append(lens.forward_embedding(normalized(global_images, device)).float().cpu())
            probabilities = segment(normalized([image for image, _ in inputs], device)).float().softmax(1).cpu().numpy()
            inference_seconds += perf_counter() - tick
            for name, (image, support), probability in zip(names, inputs, probabilities, strict=True):
                features.append(lesion_features(probability, support))
                if maps:
                    save_maps(directory / "maps", name, image, probability, support, preview=sample is not None)
            count += len(names)
        save_checkpoint(path, {"key": key, "embedding": torch.cat(embeddings), "lesion": torch.stack(features)})
        print(f"{split} {path.name} ({len(subset)} images)", flush=True)
    stats = {"images_computed": count, "seconds": perf_counter() - started, "forward_seconds": inference_seconds,
             "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
             "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20}
    print(json.dumps(stats), flush=True)
    return stats

