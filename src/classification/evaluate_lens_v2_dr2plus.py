"""Verify and replay the pinned V2 Tiny KD epoch-73 checkpoint for DR2+."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.special import softmax
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

from src.classification.binary_operating_points import binary_operating_metrics, optimize_binary_threshold
from src.classification.evaluation import read_dataset, sha256_file
from src.classification.lens_net_v2 import LENS_V2, generation_architecture
from src.classification.presets import LENS_V2_KD_EXPERIMENT
from src.classification.result_paths import new_run_id, resolve_result_path
from src.classification.train_convnext_tiny_5class import create_grade_model, grade_training_device
from src.classification.train_lens_dr2plus import grade_breakdown, save_predictions
from src.classification.training_config import DR2PLUS_TARGET
from src.data.preprocessing import load_rgb_image
from src.eyepacs_paths import CLASSIFICATION_RESULTS, PREPROCESSED_ROOT, PROJECT_ROOT
from src.research_io import write_json


RUN_ID = "20261210T221431Z-3a6c6509"
EPOCH = 73
CHECKPOINT = (CLASSIFICATION_RESULTS / "knowledge_distillation" / LENS_V2 / LENS_V2_KD_EXPERIMENT
              / RUN_ID / "best_val_ce_model.pt")
CHECKPOINT_SHA256 = "801266bdb4f1b689d9005e0d12dbe04682d84bc8cd91ca1d17158110fe7a8452"
VALIDATION = PROJECT_ROOT / "runs/lensnet-v3a/v2-kd-audit/v2kd_ce_val.npz"
VALIDATION_SHA256 = "a68548a8a866bb81a330365d437ec47680aecba0149d740eab059adca3e23f0b"
IMAGE_CACHE = PREPROCESSED_ROOT / "crop_clahe_resize_512"
BATCH_SIZE = 24
MIN_SPECIFICITY = 0.90
DATASET = "clean_dataset"


def dr2plus_probability(logits):
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 2 or logits.shape[1] != 5 or not np.isfinite(logits).all():
        raise ValueError("Expected finite logits in DR0 through DR4 order.")
    return softmax(logits, axis=1)[:, 2:].sum(axis=1).clip(0, 1)


def archived_validation(rows, split_digest, path):
    with np.load(path, allow_pickle=False) as archive:
        if (archive["checkpoint_sha256"].item() != CHECKPOINT_SHA256
                or archive["manifest_sha256"].item() != split_digest
                or not np.array_equal(archive["images"], rows.image.to_numpy())):
            raise ValueError("The validation archive does not match the pinned checkpoint and manifest order.")
        return dr2plus_probability(archive["logits"])


def metrics(grades, probabilities, threshold):
    targets = grades >= 2
    result = {
        "roc_auc": roc_auc_score(targets, probabilities),
        "pr_auc": average_precision_score(targets, probabilities),
    }
    for label, cutoff in (("fixed", .5), ("validation_threshold", threshold)):
        result[label] = {
            **binary_operating_metrics(targets, probabilities, cutoff),
            **grade_breakdown(grades, probabilities, cutoff),
        }
    return result


def calibrate(rows, split_digest):
    if sha256_file(VALIDATION) != VALIDATION_SHA256:
        raise ValueError("The archived validation predictions have changed.")
    if not rows.split.eq("val").all() or len(rows) != 4_626:
        raise ValueError("Calibration requires the complete clean validation split.")
    scores = archived_validation(rows, split_digest, VALIDATION)
    grades = rows.level.to_numpy()
    point = optimize_binary_threshold(grades >= 2, scores, min_specificity=MIN_SPECIFICITY)
    return scores, metrics(grades, scores, point["threshold"])


def load_pinned_model(path, split_digest):
    if sha256_file(path) != CHECKPOINT_SHA256:
        raise ValueError(f"Expected the exact V2 KD epoch-73 checkpoint at {path}.")
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (saved["epoch"] != EPOCH or saved["run_id"] != RUN_ID or saved["experiment"] != LENS_V2_KD_EXPERIMENT
            or saved["split_sha256"] != split_digest or saved["architecture"] != generation_architecture(LENS_V2)):
        raise ValueError("The checkpoint metadata differs from the pinned evaluation protocol.")
    model = create_grade_model(pretrained=False, model_name=LENS_V2)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    return model.requires_grad_(False).eval()


@torch.inference_mode()
def infer(model, rows, device, dtype):
    model.to(device, memory_format=torch.channels_last)
    mean = torch.tensor([.485, .456, .406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225], device=device).view(1, 3, 1, 1)
    paths = [IMAGE_CACHE / f"{name}.png" for name in rows.image]
    cached = {path.stem for path in IMAGE_CACHE.glob("*.png")}
    if missing := set(rows.image) - cached:
        raise FileNotFoundError(f"{len(missing)} required CLAHE 512 PNGs are missing from {IMAGE_CACHE}.")
    cv2.setNumThreads(1)
    batches = []
    with ThreadPoolExecutor(12) as decoder, torch.autocast(device.type, dtype=dtype):
        for start in range(0, len(paths), BATCH_SIZE):
            rgb = np.stack(list(decoder.map(load_rgb_image, paths[start:start + BATCH_SIZE])))
            if rgb.shape[1:] != (512, 512, 3) or rgb.dtype != np.uint8:
                raise ValueError(f"Invalid cached RGB format at row {start}.")
            images = torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2)
            batches.append(model((images.float() / 255 - mean) / std).float().cpu())
    return dr2plus_probability(torch.cat(batches).numpy())


def evaluate_test(model, checkpoint, validation, validation_scores, validation_metrics, split_digest):
    threshold = validation_metrics["validation_threshold"]["threshold"]
    rows, digest = read_dataset(DATASET)
    test = rows.loc[rows.split.eq("test")]
    if digest != split_digest or len(test) != 4_608 or not set(test.patient_id).isdisjoint(validation.patient_id):
        raise ValueError("The test split does not match the locked clean dataset.")
    device, dtype = grade_training_device(LENS_V2_KD_EXPERIMENT, require_bf16=True)
    test_scores = infer(model, test, device, dtype)
    test_grades = test.level.to_numpy()
    result = {
        "target": DR2PLUS_TARGET, "dataset": DATASET, "split_sha256": digest,
        "checkpoint": str(checkpoint), "checkpoint_sha256": CHECKPOINT_SHA256, "run_id": RUN_ID, "epoch": EPOCH,
        "validation_archive": str(VALIDATION), "validation_archive_sha256": VALIDATION_SHA256,
        "threshold_selection": "max F2 on archived validation only", "min_validation_specificity": MIN_SPECIFICITY,
        "test_forward": {"batch_size": BATCH_SIZE, "dtype": "bfloat16", "device": torch.cuda.get_device_name(device),
                         "torch": torch.__version__, "preprocessing": "crop_clahe_resize_512",
                         "normalization": "ImageNet RGB"},
        "val": validation_metrics, "test": metrics(test_grades, test_scores, threshold),
    }
    directory = PROJECT_ROOT / "runs/lens-dr2plus-evaluation/v2-tiny-kd-e73" / new_run_id()
    directory.mkdir(parents=True)
    save_predictions(directory, "val", validation, validation.level.to_numpy(), validation_scores, threshold)
    save_predictions(directory, "test", test, test_grades, test_scores, threshold)
    write_json(directory / "report.json", result)
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-checkpoint", action="store_true", help="Verify and load weights without inference.")
    mode.add_argument("--evaluate-test", action="store_true", help="Apply the validation threshold to the locked test.")
    parser.add_argument("--checkpoint", type=Path, help="Override the local path of the exact archived checkpoint.")
    args = parser.parse_args()
    if args.checkpoint and not (args.verify_checkpoint or args.evaluate_test):
        parser.error("--checkpoint requires --verify-checkpoint or --evaluate-test.")

    development, digest = read_dataset(DATASET, development_only=True)
    validation = development.loc[development.split.eq("val")]
    scores, report = calibrate(validation, digest)
    print(json.dumps(report, indent=2))
    if args.verify_checkpoint or args.evaluate_test:
        checkpoint = args.checkpoint or resolve_result_path(CHECKPOINT)
        try:
            model = load_pinned_model(checkpoint, digest)
        except OSError as error:
            parser.exit(1, f"Could not read the pinned checkpoint {checkpoint}: {error}\n")
        print(f"Verified epoch {EPOCH} | SHA-256 {CHECKPOINT_SHA256} | {checkpoint}", flush=True)
        if args.evaluate_test:
            print(evaluate_test(model, checkpoint, validation, scores, report, digest), flush=True)


if __name__ == "__main__":
    main()
