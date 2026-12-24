"""Named transfer-learning experiment presets."""
from dataclasses import replace

from src.classification.architectures import TIMM_MODELS
from src.classification.checkpoint_selection import DR01_AUC_MONITOR, F2_MONITOR, MACRO_F1_MONITOR
from src.classification.detail_dr01 import DETAIL_DR01, DETAIL_FINETUNE, DETAIL_FINETUNE_1024
from src.classification.detail_multitask import DETAIL_MULTITASK_1024
from src.classification.dr01_specialist import SPECIALIST_EXPERIMENT, SPECIALIST_MODEL
from src.classification.lens_net import LENS_VARIANTS
from src.classification.lens_net_v2 import LENS_GENERATION_MODELS, LENS_V2
from src.classification.lens_net_v3a import LENS_V3A
from src.classification.lens_dual import DUAL_MODEL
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
LENS_TINY_CONFIG = TrainingConfig(
    model_name="lens_tiny", training_mode="from_scratch", batch_size=8, effective_batch_size=32,
    num_epochs=60, learning_rate=3e-4, weight_decay=1e-4, classifier_dropout=0.2,
    early_stopping_patience=8, min_delta_val_loss=0.0, use_scheduler=True, warmup_epochs=5, dataloader_seed=42,
)
LENS_CONFIGS = {
    **{f"{name}_5class": replace(LENS_TINY_CONFIG, model_name=name) for name in LENS_VARIANTS},
    "lens_tiny_5class_dw7_gap": replace(
        LENS_TINY_CONFIG, lens_kernel_sizes=(7,), lens_nested_fusion=False, lens_spatial_attention=False,
    ),
    "lens_tiny_5class_mix_gap": replace(
        LENS_TINY_CONFIG, lens_nested_fusion=False, lens_spatial_attention=False,
    ),
    "lens_tiny_5class_nested_gap": replace(LENS_TINY_CONFIG, lens_spatial_attention=False),
    "lens_tiny_5class_ordinal": replace(LENS_TINY_CONFIG, ordinal_loss_weight=0.1),
    "lens_tiny_5class_dr01": replace(LENS_TINY_CONFIG, dr01_loss_weight=0.1),
}
LENS_F2_CONFIGS = {
    f"{name}_f2": replace(
        config, num_epochs=120, batch_size=16, early_stopping_patience=12,
        checkpoint_monitor=F2_MONITOR, min_delta_f2=0.001, min_specificity=0.90, require_bf16=True,
    )
    for name, config in LENS_CONFIGS.items()
}
LENS_F2_CONFIGS.update(
    lens_tiny_5class_both_losses_f2=replace(
        LENS_F2_CONFIGS["lens_tiny_5class_f2"], ordinal_loss_weight=0.1, dr01_loss_weight=0.1,
    ),
    lens_tiny_5class_no_clahe_f2=replace(LENS_F2_CONFIGS["lens_tiny_5class_f2"], preprocessing="crop_resize"),
)
# Each pair is (heavy augmentation, class balancing).
LENS_V1_AUGMENTATION_ABLATIONS = {
    "lens_tiny_5class_aug_ablation_baseline": (False, False),
    "lens_tiny_5class_aug_ablation_oversampling": (False, True),
    "lens_tiny_5class_aug_ablation_heavy": (True, False),
    "lens_tiny_5class_aug_ablation_heavy_oversampling": (True, True),
}
LENS_V1_AUGMENTATION_REFERENCE = "lens_tiny_5class_f2"
LENS_V1_AUGMENTATION_CONFIG = replace(
    with_preprocessed_input(LENS_F2_CONFIGS[LENS_V1_AUGMENTATION_REFERENCE]), persistent_workers=False,
)
LENS_TINY_KD_F2_CONFIG = replace(
    LENS_F2_CONFIGS["lens_tiny_5class_f2"],
    kd_teacher_run="results/classification/transfer_learning/convnext_tiny/convnext_tiny_5class/20261204T175843Z-2f30a63e",
)
LENS_DUAL_F2_CONFIG = with_preprocessed_input(replace(
    LENS_F2_CONFIGS["lens_tiny_5class_f2"], model_name=DUAL_MODEL, lens_detail_size=768, local_loss_weight=0.2, batch_size=8,
))
LENS_GENERATION_CONFIG = replace(
    with_preprocessed_input(LENS_TINY_CONFIG), batch_size=16, num_epochs=120, warmup_epochs=10, early_stopping_patience=12,
    min_delta_val_loss=0.001, checkpoint_monitor=MACRO_F1_MONITOR, require_bf16=True, persistent_workers=False,
)
LENS_V2_KD_EXPERIMENT = f"{LENS_V2}_5class_kd"
LENS_V3A_KD_EXPERIMENT = f"{LENS_V3A}_5class_kd"
LENS_GENERATION_KD_EXPERIMENTS = {LENS_V2_KD_EXPERIMENT: LENS_V2, LENS_V3A_KD_EXPERIMENT: LENS_V3A}
LENS_V2_KD_SNAPSHOT_EPOCHS = (20, 40, 60)
LENS_KD_TEACHER_EPOCH = 4
LENS_KD_TEACHER_SHA256 = "51f865a5d5e05df10edb6cfbe454cd7469be6e32ef907dd3ac55779e876e1eb3"
LENS_V2_KD_CONFIG = replace(
    LENS_GENERATION_CONFIG, model_name=LENS_V2, kd_teacher_run=LENS_TINY_KD_F2_CONFIG.kd_teacher_run,
    kd_temperature=LENS_TINY_KD_F2_CONFIG.kd_temperature, kd_weight=LENS_TINY_KD_F2_CONFIG.kd_weight,
)
FIVE_CLASS_CONFIGS = {
    **{f"{name}_5class": config for name, config in IMAGENET_CONFIGS.items()},
    "convnext_tiny_5class": TINY_CONFIG,
    "convnext_tiny_5class_no_clahe": NO_CLAHE_CONFIG,
    **LENS_CONFIGS,
    **LENS_F2_CONFIGS,
    **dict.fromkeys(LENS_V1_AUGMENTATION_ABLATIONS, LENS_V1_AUGMENTATION_CONFIG),
    **{f"{name}_5class": replace(LENS_GENERATION_CONFIG, model_name=name) for name in LENS_GENERATION_MODELS},
    LENS_V2_KD_EXPERIMENT: LENS_V2_KD_CONFIG,
    LENS_V3A_KD_EXPERIMENT: replace(LENS_V2_KD_CONFIG, model_name=LENS_V3A),
    "lens_tiny_5class_kd_f2": LENS_TINY_KD_F2_CONFIG,
    "lens_tiny_5class_kd_ordinal_f2": replace(LENS_TINY_KD_F2_CONFIG, ordinal_loss_weight=0.1),
    "lens_dual_tiny_5class_f2": LENS_DUAL_F2_CONFIG,
    "lens_dual_tiny_5class_kd_f2": replace(LENS_DUAL_F2_CONFIG, kd_teacher_run=LENS_TINY_KD_F2_CONFIG.kd_teacher_run),
    SPECIALIST_EXPERIMENT: replace(
        LENS_DUAL_F2_CONFIG, model_name=SPECIALIST_MODEL, checkpoint_monitor=DR01_AUC_MONITOR,
        local_loss_weight=0, batch_size=16, num_epochs=60, warmup_epochs=3, early_stopping_patience=8,
        num_workers=6, prefetch_factor=2,
    ),
}
NAMED_CONFIGS = {
    **{f"{name}_binary": config for name, config in IMAGENET_CONFIGS.items()},
    **EFFICIENTNET_EXPERIMENTS,
    TINY_EXPERIMENT: TINY_CONFIG,
    TINY_PARTIAL: TrainingConfig(
        **REFERENCE_SETTINGS, model_name="convnext_tiny", learning_rate=1e-4, training_mode=TINY_PARTIAL,
    ),
}
DETAIL_DR01_CONFIG = replace(
    LENS_TINY_CONFIG, model_name=DETAIL_DR01, image_size=768, preprocessed=True,
    batch_size=16, require_bf16=True, warmup_epochs=3, checkpoint_monitor=DR01_AUC_MONITOR,
    num_workers=6, prefetch_factor=2, persistent_workers=True,
)
EXPERIMENT_CONFIGS = {
    **{
        name: TrainingConfig(**REFERENCE_SETTINGS, **BASE_SETTINGS, **settings)
        for name, settings in BASE_EXPERIMENTS.items()
    },
    **NAMED_CONFIGS,
    **FIVE_CLASS_CONFIGS,
    DETAIL_DR01: DETAIL_DR01_CONFIG,
    DETAIL_FINETUNE: replace(
        DETAIL_DR01_CONFIG, model_name=DETAIL_FINETUNE, training_mode="head_then_finetune",
        num_epochs=40, warmup_epochs=0, classifier_learning_rate=1e-4, backbone_last_stage_learning_rate=1e-5,
    ),
    DETAIL_FINETUNE_1024: replace(
        DETAIL_DR01_CONFIG, model_name=DETAIL_FINETUNE_1024, training_mode="full_local_finetune",
        image_size=1024, batch_size=8, num_epochs=40,
        learning_rate=1e-4, classifier_learning_rate=1e-4, backbone_last_stage_learning_rate=3e-5,
    ),
    DETAIL_MULTITASK_1024: replace(
        DETAIL_DR01_CONFIG, model_name=DETAIL_MULTITASK_1024, training_mode="full_local_multitask",
        image_size=1024, batch_size=8, effective_batch_size=32, num_epochs=40,
        learning_rate=1e-4, classifier_learning_rate=3e-5, backbone_last_stage_learning_rate=1e-5,
        weight_decay=1e-4, early_stopping_patience=8, use_scheduler=True,
    ),
}
