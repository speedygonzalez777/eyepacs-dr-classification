"""Shared fixed-update protocol for the LensNet V1 Tiny 2 × 2."""

from math import ceil

from src.classification.fundus_augmentation import HEAVY_SETTINGS, load_rgb_pca
from src.classification.presets import LENS_V1_AUGMENTATION_ABLATIONS, LENS_V1_AUGMENTATION_REFERENCE


def ablation_factors(experiment: str) -> dict:
    heavy, balanced = LENS_V1_AUGMENTATION_ABLATIONS[experiment]
    return {
        "reference_experiment": LENS_V1_AUGMENTATION_REFERENCE,
        "augmentation": "heavy" if heavy else "legacy",
        "sampling": "class_balanced" if balanced else "natural_shuffle",
        "early_stopping": False,
    }


def ablation_plan(experiment: str, training_rows, config, split_hash: str) -> dict:
    factors = ablation_factors(experiment)
    balanced = factors["sampling"] == "class_balanced"
    counts = training_rows.level.value_counts().reindex(range(5), fill_value=0)
    if not counts.all() or counts.sum() != len(training_rows):
        raise ValueError("The training roster must contain all five EyePACS grades.")
    draws = [int(counts.iloc[0] if balanced else count) for count in counts]
    samples = len(training_rows)
    steps = ceil(samples / (config.effective_batch_size or config.batch_size))
    epochs, tail = divmod(samples * config.num_epochs, sum(draws))
    return {
        **factors,
        "training_images_by_grade": counts.astype(int).tolist(),
        "draws_by_grade_per_sampling_epoch": draws,
        "draws_per_validation_interval": samples,
        "physical_batches_per_validation_interval": ceil(samples / config.batch_size),
        "optimizer_steps_per_validation_interval": steps,
        "optimizer_steps_total": config.num_epochs * steps,
        "validation_intervals": config.num_epochs,
        "warmup_optimizer_steps": config.warmup_epochs * steps,
        "complete_sampling_epochs": epochs,
        "final_partial_sampling_epoch_draws": tail,
        **({"heavy_settings": HEAVY_SETTINGS, "pca": load_rgb_pca(split_hash)}
           if factors["augmentation"] == "heavy" else {}),
    }
