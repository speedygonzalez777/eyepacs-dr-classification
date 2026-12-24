"""Training parameters and the local PNG input profile."""
from dataclasses import dataclass, replace

from src.classification.checkpoint_selection import BCE_MONITOR


@dataclass(frozen=True)
class TrainingConfig:
    model_name: str = "convnext_large"
    training_mode: str = "full_finetune"
    preprocessing: str = "crop_clahe_resize"
    image_size: int = 512
    batch_size: int = 8
    num_epochs: int = 30
    learning_rate: float = 5e-5
    classifier_learning_rate: float = 1e-4
    backbone_last_stage_learning_rate: float = 1e-5
    weight_decay: float = 0.01
    classifier_dropout: float | None = 0.3
    early_stopping_patience: int = 15
    min_delta_roc_auc: float = 0.001
    random_seed: int = 42
    num_workers: int = 3
    pin_memory: bool = True
    preprocessed: bool = False
    prefetch_factor: int = 2
    persistent_workers: bool = False
    dataloader_seed: int | None = None
    use_scheduler: bool = False
    min_delta_val_loss: float = 0.001
    split_learning_rates: bool = False
    effective_batch_size: int | None = None
    warmup_epochs: int = 0
    lens_kernel_sizes: tuple[int, ...] = (3, 7)
    lens_expansion_ratio: float = 3
    lens_nested_fusion: bool = True
    lens_spatial_attention: bool = True
    lens_drop_path: float = 0.05
    ordinal_loss_weight: float = 0.0
    dr01_loss_weight: float = 0.0
    checkpoint_monitor: str = BCE_MONITOR
    min_delta_f2: float = 0.001
    min_specificity: float = 0.90
    require_bf16: bool = False
    kd_teacher_run: str | None = None
    kd_temperature: float = 3.0
    kd_weight: float = 0.5
    lens_detail_size: int | None = None
    local_loss_weight: float = 0.0
    specialist_pos_weight: float | None = None
    specialist_max_metric_drop: float = 0.01


PREPROCESSED_VARIANTS = ("crop_resize", "crop_clahe_resize")
DR2PLUS_TARGET = "dr0_dr1_vs_dr2_dr4"
MAX_LENS_BATCH_SIZE = 20
MAX_SPECIALIST_BATCH_SIZE = 32


def with_preprocessed_input(config: TrainingConfig) -> TrainingConfig:
    return replace(config, preprocessed=True, num_workers=3, prefetch_factor=1,
                   persistent_workers=True, pin_memory=True)


def optimizer_settings(optimizer) -> dict[str, dict[str, float]]:
    names = ("all",) if len(optimizer.param_groups) == 1 else ("classifier", "backbone")
    return {
        name: {"learning_rate": group["lr"], "weight_decay": group["weight_decay"]}
        for name, group in zip(names, optimizer.param_groups, strict=True)
    }

