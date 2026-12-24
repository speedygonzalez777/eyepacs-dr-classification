"""Verify the LensNet V1 ablation data and report budgets without model training."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.classification.augmentation_ablation import ablation_plan
from src.classification.class_balanced_sampler import BalancedSamplingWindow, ClassBalancedSampler
from src.classification.evaluation import read_dataset
from src.classification.fundus_augmentation import HeavyFundusAugmentation, fit_rgb_pca
from src.classification.presets import FIVE_CLASS_CONFIGS, LENS_V1_AUGMENTATION_ABLATIONS
from src.classification.training import create_dataloader, prepared_image_directory


def verify_sampling(labels: np.ndarray, sampler: ClassBalancedSampler) -> dict:
    first = sampler.epoch_indices(0)
    if not np.array_equal(first, ClassBalancedSampler(labels, sampler.seed).epoch_indices(0)):
        raise RuntimeError("The sampling epoch is not reproducible.")
    second = sampler.epoch_indices(1)
    if np.array_equal(first, second):
        raise RuntimeError("The sampling order did not change across epochs.")
    grades = labels[first]
    histogram = np.bincount(grades, minlength=5)
    if not (histogram == sampler.draws_per_grade).all() or len(np.unique(grades[:32])) < 2:
        raise RuntimeError("Unexpected class balance or class order.")
    coverage = []
    for grade, indices in enumerate(sampler.indices):
        first_draws = first[grades == grade]
        coverage.append(len(np.unique(first_draws)))
        grade_draws = np.concatenate((first_draws, second[labels[second] == grade]))
        for start in range(0, len(grade_draws), len(indices)):
            cycle = grade_draws[start:start + len(indices)]
            if len(np.unique(cycle)) != len(cycle):
                raise RuntimeError(f"DR{grade} repeats an image before completing its cycle.")
    if sum(coverage) != len(labels):
        raise RuntimeError("The first balanced epoch does not cover the full training cohort.")
    return {"draws_by_grade": histogram.tolist(), "unique_by_grade": coverage}


def verify_images(rows, config, pca: dict) -> dict:
    # Fetch each selected training image twice through the actual online transforms.
    subset = rows.groupby(["split", "level"], sort=False).head(2)
    config = replace(config, num_workers=0, pin_memory=False)
    augmentation = HeavyFundusAugmentation(pca)
    train = create_dataloader(subset, "train", config, use_grade_labels=True, heavy_augmentation=augmentation).dataset
    val = create_dataloader(subset, "val", config, use_grade_labels=True, heavy_augmentation=augmentation,
                            balance_classes=True).dataset
    plain_val = create_dataloader(subset, "val", config, use_grade_labels=True).dataset
    np.random.seed(config.random_seed)
    for index in range(len(train)):
        first, grade = train[index]
        second, second_grade = train[index]
        if (first.shape != (3, 512, 512) or not torch.isfinite(first).all() or not torch.isfinite(second).all()
                or grade != second_grade or torch.equal(first, second)):
            raise RuntimeError(f"Unexpected augmentation output for training index {index}.")
    for index in range(len(val)):
        image, grade = val[index]
        plain, plain_grade = plain_val[index]
        if grade != plain_grade or not torch.equal(image, plain):
            raise RuntimeError(f"Validation image or label changed at index {index}.")
    return {"training_images_checked_twice": len(train), "validation_images_equal": len(val)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-bf16", action="store_true")
    parser.add_argument("--fit-pca", type=Path, help="Write refitted train-only PCA to a new file and exit.")
    args = parser.parse_args()
    rows, digest = read_dataset("clean_dataset", development_only=True)
    train = rows.loc[rows.split.eq("train")]
    val = rows.loc[rows.split.eq("val")]
    config = FIVE_CLASS_CONFIGS[next(iter(LENS_V1_AUGMENTATION_ABLATIONS))]
    directory = prepared_image_directory(config)
    if args.fit_pca:
        pca = fit_rgb_pca(train.image, directory, digest)
        with args.fit_pca.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(pca, indent=2) + "\n")
        return
    expected = {f"{image}.png" for image in rows.image}
    present = {path.name for path in directory.iterdir() if path.name in expected and path.is_file()
               and path.stat().st_size > 24}
    missing = expected - present
    if missing:
        raise RuntimeError(f"{directory}: {len(missing)} missing or empty PNGs, e.g. {sorted(missing)[:5]}")
    if set(train.patient_id) & set(val.patient_id):
        raise RuntimeError("Training and validation patients overlap.")
    if args.require_bf16 and (
        not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        raise RuntimeError("CUDA with native BF16 support is required.")

    sampler = ClassBalancedSampler(train.level, config.random_seed)
    plans = {
        name: ablation_plan(name, train, FIVE_CLASS_CONFIGS[name], digest)
        for name in LENS_V1_AUGMENTATION_ABLATIONS
    }
    balanced_window = BalancedSamplingWindow(sampler, len(train))
    window_counts = np.zeros(5, dtype=np.int64)
    for window in range(config.num_epochs):
        balanced_window.set_window(window)
        draws = np.fromiter(balanced_window, dtype=np.intp)
        if len(draws) != len(train):
            raise RuntimeError(f"Wrong draw count in validation interval {window + 1}.")
        window_counts += np.bincount(train.level.to_numpy()[draws], minlength=5)
    print(json.dumps({
        "dataset": "clean_dataset", "split_sha256": digest, "verified_cache_files": len(present),
        "validation_images": len(val), "first_balanced_sampling_epoch": verify_sampling(train.level.to_numpy(), sampler),
        "balanced_draws_by_grade_at_budget_end": window_counts.tolist(),
        "online_image_checks": verify_images(rows, config, next(plan["pca"] for plan in plans.values() if "pca" in plan)),
        "arms": plans,
    }, indent=2))


if __name__ == "__main__":
    main()
