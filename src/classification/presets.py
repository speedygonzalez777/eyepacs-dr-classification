"""Named transfer-learning experiment presets."""
from src.classification.architectures import TIMM_MODELS
# Preserve the historical imports used by scripts and saved-run tooling.
from src.classification.training_config import TrainingConfig, with_preprocessed_input
from src.eyepacs_paths import CLASSIFICATION_RESULTS, DATASET_ROOT


LABELS_CSV = DATASET_ROOT / "trainLabels.csv"
IMAGES_DIR = DATASET_ROOT / "train"
RESULTS_DIR = CLASSIFICATION_RESULTS / "transfer_learning"
RUN_NAME = "convnext_large_crop_clahe_resize_lr5e-5_wd0.01_dropout0.3"
SPLIT_FRACTIONS = (0.70, 0.15, 0.15)
EVALUATION_THRESHOLD = 0.5


# (First epoch, first trainable index in torchvision ConvNeXt.features).
# Indices 6 and 4 include the downsampling before stages 4 and 3.
UNFREEZE_SCHEDULE = ((1, 8), (3, 6), (6, 4), (9, 0))
PLATEAU_SETTINGS = {
    "mode": "max",
    "factor": 0.5,
    "patience": 2,
    "threshold": 0.001,
    "threshold_mode": "abs",
    "cooldown": 1,
    "min_lr": 1e-6,
}
BASE_EXPERIMENTS = {
    "base_baseline": {},
    "base_scheduler": {"use_scheduler": True},
    "base_unfreeze": {"training_mode": "gradual_unfreeze"},
    "base_scheduler_unfreeze": {
        "training_mode": "gradual_unfreeze",
        "use_scheduler": True,
    },
}
EFFICIENTNET_EXPERIMENT = "efficientnet_b3_partial"
EFFICIENTNET_FINETUNE_START_EPOCH = 3
TINY_EXPERIMENT = "convnext_tiny_regularized"
TINY_PARTIAL = "convnext_tiny_partial"
TINY_LAST_STAGE = 7
TRAIN_EVAL_SIZE = 1024
MIN_DELTA_VAL_LOSS = TrainingConfig.min_delta_val_loss


DEFAULT_CONFIG = TrainingConfig()

REFERENCE_SETTINGS = {
    "batch_size": 15,
    "early_stopping_patience": 4,
    "min_delta_roc_auc": 0.0,
    "dataloader_seed": 42,
}
BASE_SETTINGS = {
    "model_name": "convnext_base",
    "learning_rate": 1e-4,
    "weight_decay": 1e-4,
    "classifier_dropout": None,
}
BASE_CONFIG = TrainingConfig(**REFERENCE_SETTINGS, **BASE_SETTINGS)
EFFICIENTNET_EXPERIMENTS = {
    name: TrainingConfig(
        **REFERENCE_SETTINGS, model_name="efficientnet_b3", training_mode=mode,
        learning_rate=1e-4, weight_decay=1e-4,
    )
    for name, mode in (
        (EFFICIENTNET_EXPERIMENT, EFFICIENTNET_EXPERIMENT),
        ("efficientnet_b3_full", "full_finetune"),
    )
}
EFFICIENTNET_CONFIG = EFFICIENTNET_EXPERIMENTS[EFFICIENTNET_EXPERIMENT]

TINY_CONFIG = TrainingConfig(**REFERENCE_SETTINGS, model_name="convnext_tiny", learning_rate=1e-4)
NO_CLAHE_CONFIG = TrainingConfig(
    **REFERENCE_SETTINGS, model_name="convnext_tiny", learning_rate=1e-4, preprocessing="crop_resize",
)
IMAGENET_CONFIGS = {
    name: TrainingConfig(
        **{**REFERENCE_SETTINGS, "batch_size": 32}, model_name=name, learning_rate=1e-5,
    )
    for name in TIMM_MODELS
}
FIVE_CLASS_CONFIGS = {
    **{f"{name}_5class": config for name, config in IMAGENET_CONFIGS.items()},
    "convnext_tiny_5class": TINY_CONFIG,
    "convnext_tiny_5class_no_clahe": NO_CLAHE_CONFIG,
}
NAMED_CONFIGS = {
    **{f"{name}_binary": config for name, config in IMAGENET_CONFIGS.items()},
    **EFFICIENTNET_EXPERIMENTS,
    TINY_EXPERIMENT: TINY_CONFIG,
    TINY_PARTIAL: TrainingConfig(
        **REFERENCE_SETTINGS, model_name="convnext_tiny", learning_rate=1e-4, training_mode=TINY_PARTIAL,
    ),
}
EXPERIMENT_CONFIGS = {
    **{
        name: TrainingConfig(**REFERENCE_SETTINGS, **BASE_SETTINGS, **settings)
        for name, settings in BASE_EXPERIMENTS.items()
    },
    **NAMED_CONFIGS,
    **FIVE_CLASS_CONFIGS,
}
