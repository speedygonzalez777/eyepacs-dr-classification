"""Complete the central EyePACS quality CSV with the original AutoMorph M0/M1 pipeline."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
import io
import json
import os
from pathlib import Path
import subprocess
import sys

import cv2
from efficientnet_pytorch import EfficientNet
from filelock import FileLock
import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision.transforms import Compose, Resize, ToTensor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.prepare_eyeq_cleaned import BASE, GRADES, EYEQ_SHA256, digest, load_annotations, read_rows
from src.eyepacs_paths import DATASET_ROOT

DATA = DATASET_ROOT
CACHE = DATA.parent / "automorph"
UPSTREAM = CACHE / "AutoMorph"
SPEC_PATH = ROOT / "configs" / "automorph_quality.json"
SPEC = json.loads(SPEC_PATH.read_text())
CLASSES = SPEC["class_order"]
PROBS = ["p_good", "p_usable", "p_reject"]
FIELDS = ["image", "level", "quality", "source", *PROBS, "quality_preprocessing"]
M0_M1 = "AutoMorph_M0_M1_512"
WRAPPER = "EyeQ_wrapper_520"
QUALITY_CSV = DATA / "qualityLabels.csv"
PROVENANCE = DATA / "qualityLabels.provenance.json"
LEGACY_AUDIT = ROOT / "manifests" / f"{BASE}_cleaned_full" / "verification.json"


def cache_identity():
    return {
        "protocol": 1,
        "model_spec_sha256": digest(SPEC_PATH),
        "eyeq_sha256": EYEQ_SHA256,
        "labels_sha256": digest(DATA / "trainLabels.csv"),
    }


def verify_quality_cache():
    identity = cache_identity()
    if PROVENANCE.exists():
        if json.loads(PROVENANCE.read_text(encoding="utf-8")) != identity:
            raise ValueError(f"AutoMorph cache inputs changed: {PROVENANCE}")
    elif QUALITY_CSV.exists():
        audit = json.loads(LEGACY_AUDIT.read_text(encoding="utf-8")) if LEGACY_AUDIT.exists() else {}
        if (audit.get("quality_labels_sha256") != digest(QUALITY_CSV)
                or audit.get("train_labels_sha256") != identity["labels_sha256"]
                or audit.get("quality_model_sha256") != identity["model_spec_sha256"]):
            raise ValueError("Unverified legacy qualityLabels.csv. Preserve it and generate a new cache.")
    return identity


def original_module(name, path):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_ensemble():
    models = []
    for seed, expected in reversed(SPEC["sha256"].items()):
        filename = Path(seed) / "best_loss_checkpoint.pth"
        path = UPSTREAM / SPEC["checkpoint_directory"] / filename
        if not path.exists():
            path = CACHE / "EyeQ" / "checkpoints" / "efficientnet" / filename
        if digest(path) != expected:
            raise ValueError(f"Invalid checkpoint: {path}")
        model = EfficientNet.from_name("efficientnet-b4")
        model._fc = nn.Sequential(nn.Linear(1792, 256), nn.ReLU(), nn.Dropout(0.5),
                                  nn.Linear(256, 64), nn.ReLU(), nn.Dropout(0.5), nn.Linear(64, 3))
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        models.append(model.eval().requires_grad_(False).to("cuda", memory_format=torch.channels_last))
    if len(models) != 8:
        raise ValueError("The full AutoMorph ensemble requires eight checkpoints.")
    return models


def prepare_path(path, m0, m1):
    try:
        image = m0.imread(str(path))
        # M0 writes its fourth return value as lossless RGB PNG; pass those pixels in memory.
        try:
            cropped = m0.process_without_gb(image, image, [], [], [])[3]
        except ValueError as exc:
            if "zero-size array to reduction operation maximum" not in str(exc):
                raise
            # M0 cannot find a circular boundary. Reproduce the cited wrapper's
            # RGB transform and singleton normalization, without its file operations.
            with Image.open(path) as original:
                tensor = Compose([Resize((520, 520)), ToTensor()])(original.convert("RGB"))
            positive = tensor[tensor > 0]
            normalized = (tensor - positive.mean()) / positive.std()
            if not torch.isfinite(normalized).all():
                raise ValueError("Non-finite wrapper normalization")
            return normalized
        pixels = m1.BasicDataset_OUT.preprocess(Image.fromarray(cropped), (512, 512), False, 0)
        if not np.isfinite(pixels).all():
            raise ValueError("Non-finite normalized pixels")
        return torch.from_numpy(pixels.astype(np.float32))
    except Exception as exc:
        raise ValueError(f"Cannot preprocess {path.name}: {exc}") from exc


def source_rows():
    labels = read_rows(DATA / "trainLabels.csv")
    if not labels["level"].isin(GRADES).all() or not labels["image"].str.fullmatch(r"[0-9]+_(?:left|right)").all():
        raise ValueError("Invalid EyePACS label or image name")
    joined = labels.join(load_annotations(), on="image", validate="one_to_one")
    matched = joined.loc[joined["quality"].notna()]
    if not matched["level"].eq(matched["DR_grade"]).all():
        raise ValueError("EyeQ DR grade mismatch")
    manual = {r.image: [r.image, r.level, r.quality, "EyeQ", "", "", "", ""] for r in matched.itertuples()}
    return dict(zip(labels.image, labels.level)), manual


def valid_prediction(row):
    try:
        p = np.array([float(row[k]) for k in PROBS])
        return (row["source"] == "AutoMorph" and np.isfinite(p).all()
                and (p >= 0).all() and (p <= 1).all() and abs(p.sum() - 1) < 1e-5
                and CLASSES[p.argmax()] == row["quality"])
    except (ValueError, TypeError):
        return False


def cached_rows(levels, manual):
    rows = manual.copy()
    if QUALITY_CSV.exists():
        with QUALITY_CSV.open(newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames not in (FIELDS, FIELDS[:-1]):
                raise ValueError("Unexpected qualityLabels.csv schema")
            for row in reader:
                name = row["image"]
                if name in manual:
                    continue
                if name in rows:
                    raise ValueError(f"Duplicate cached prediction: {name}")
                row.setdefault("quality_preprocessing", M0_M1)
                if (name in levels and levels[name] == row["level"] and valid_prediction(row)
                        and row["quality_preprocessing"] in (M0_M1, WRAPPER)):
                    rows[name] = [row[k] for k in FIELDS]
    return rows


def publish(buffer):
    # One atomic CSV snapshot per completed GPU batch.
    tmp = QUALITY_CSV.with_suffix(".csv.tmp")
    with tmp.open("wb") as f:
        f.write(buffer.getvalue().encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(QUALITY_CSV)


@torch.inference_mode()
def probabilities(models, images):
    batch = torch.stack(images).to("cuda", memory_format=torch.channels_last)
    return torch.stack([m(batch).softmax(1) for m in models]).mean(0).cpu().numpy()


def verify_reference(models, prepare, m1_dir):
    reference = read_rows(m1_dir / "test_outside" / "results_ensemble.csv")
    images = [prepare(UPSTREAM / "images" / Path(name).name) for name in reference["Name"]]
    pred = probabilities(models, images)
    expected = reference[["softmax_good", "softmax_usable", "softmax_bad"]].to_numpy(float)
    np.testing.assert_allclose(pred, expected, atol=1e-5, rtol=0)
    np.testing.assert_array_equal(pred.argmax(1), reference["Prediction"].astype(int))
    print(f"Reference predictions verified; max absolute error {np.abs(pred-expected).max():.2g}", flush=True)


def run(batch_size, workers):
    identity = verify_quality_cache()
    levels, manual = source_rows()
    saved = cached_rows(levels, manual)
    pending = [name for name in levels if name not in saved]
    print(f"{len(manual)} EyeQ, {len(saved)-len(manual)} cached AutoMorph, {len(pending)} pending", flush=True)
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(FIELDS)
    writer.writerows(saved.values())
    if not PROVENANCE.exists():
        with PROVENANCE.open("x", encoding="utf-8") as file:
            json.dump(identity, file, indent=2)
    if not pending and QUALITY_CSV.exists() and QUALITY_CSV.read_bytes() == buffer.getvalue().encode():
        return
    publish(buffer)
    if not pending:
        return
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    revision = subprocess.check_output(
        ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True,
    ).strip()
    if revision != SPEC["commit"]:
        raise ValueError(f"AutoMorph checkout must be at {SPEC['commit']}.")
    models = load_ensemble()
    m0 = original_module("fundus_prep", UPSTREAM / "M0_Preprocess" / "fundus_prep.py")
    m1_dir = UPSTREAM / "M1_Retinal_Image_quality_EyePACS"
    m1 = original_module("automorph_dataset", m1_dir / "dataset.py")
    prepare = partial(prepare_path, m0=m0, m1=m1)
    verify_reference(models, prepare, m1_dir)
    paths = [DATA / "train" / f"{name}.jpeg" for name in pending]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        # Keep at most two batches in flight, independent of dataset size.
        futures = [pool.submit(prepare, path) for path in paths[:batch_size]]
        for i in range(0, len(pending), batch_size):
            names = pending[i:i+batch_size]
            images = [f.result() for f in futures]
            futures = [pool.submit(prepare, path) for path in paths[i+batch_size:i+2*batch_size]]
            for size, method in ((512, M0_M1), (520, WRAPPER)):
                group = [(name, image) for name, image in zip(names, images, strict=True) if image.shape[-1] == size]
                if not group:
                    continue
                preds = probabilities(models, [image for _, image in group])
                for (name, _), p in zip(group, preds, strict=True):
                    row = [name, levels[name], CLASSES[p.argmax()], "AutoMorph", *map(float, p), method]
                    if not valid_prediction(dict(zip(FIELDS, row))):
                        raise ValueError(f"Invalid probabilities for {name}: {p}")
                    writer.writerow(row)
            publish(buffer)
            if i % (10 * batch_size) == 0 or i+len(names) == len(pending):
                print(f"AutoMorph saved {i+len(names)}/{len(pending)} pending images", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=3, help="Concurrent CPU image preparations")
    args = parser.parse_args()
    if min(args.batch_size, args.workers) < 1:
        parser.error("Both limits must be positive.")
    with FileLock(str(QUALITY_CSV) + ".lock", timeout=0):
        run(args.batch_size, args.workers)
