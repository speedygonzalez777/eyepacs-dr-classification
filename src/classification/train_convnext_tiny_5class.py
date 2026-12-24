"""Five-grade training with binary DR validation and checkpoint selection."""
from dataclasses import asdict, replace
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

from src.classification.augmentation_ablation import ablation_plan
from src.classification.binary_operating_points import binary_operating_metrics, f2_from_counts, optimize_binary_threshold
from src.classification.checkpoint_selection import (
    DR01_AUC_MONITOR, DR01_BCE_MONITOR, F2_MONITOR, GRADE_CE_MONITOR, MACRO_F1_MONITOR,
    TUNED_THRESHOLD, CheckpointSelection,
)
from src.classification.distillation import GradeDistillationLoss
from src.classification.dr01_specialist import (
    DR01SpecialistLoss, LensDR01Specialist, SOURCE_EPOCH, SOURCE_EXPERIMENT, SOURCE_FILENAME, SOURCE_RUN, SOURCE_SHA256,
    SPECIALIST_EXPERIMENT, SPECIALIST_MODEL,
)
from src.classification.dual_loss import DualGradeLoss
from src.classification.dual_data import specialist_normalization, transfer_specialist_inputs
from src.classification.evaluation import read_dataset, sha256_file, verify_checkpoint
from src.classification.fundus_augmentation import HeavyFundusAugmentation
from src.classification.grade_metrics import SPECIFICITIES, dr01_metrics, grading_metrics
from src.classification.grade_resume import (
    ResumeError, capture_rng, commit_epoch, initialize_run, load_run, repair_epoch, restore_rng, write_run_metadata,
)
from src.classification.lens_dual import DUAL_MODEL, LENSDualNet, patch_boxes
from src.classification.lens_losses import LENSGradeLoss
from src.classification.lens_net import LENS_VARIANTS, LENSNet
from src.classification.lens_net_v2 import LENSGenerationNet
from src.classification.lens_net_v3a import (
    LENS_GENERATION_MODELS, LENS_V3A, PINNED_KD_MODELS, LensV3A, generation_architecture,
)
from src.eyepacs_paths import PROJECT_ROOT, DATASET_MANIFESTS
from src.classification.result_paths import resolve_result_path, training_method

from src.classification.presets import (
    EVALUATION_THRESHOLD,
    FIVE_CLASS_CONFIGS,
    IMAGES_DIR,
    LENS_KD_TEACHER_EPOCH,
    LENS_KD_TEACHER_SHA256,
    LENS_GENERATION_KD_EXPERIMENTS,
    LENS_V2_KD_SNAPSHOT_EPOCHS,
    LENS_V3A_KD_EXPERIMENT,
    LENS_V1_AUGMENTATION_ABLATIONS,
    TINY_CONFIG,
)
from src.classification.architectures import IMAGENET_WEIGHTS, TIMM_MODELS
from src.classification.training_config import (
    MAX_LENS_BATCH_SIZE, MAX_SPECIALIST_BATCH_SIZE, TrainingConfig, optimizer_settings, with_preprocessed_input,
)
from src.classification.training import (
    calculate_binary_metrics,
    create_dataloader,
    create_optimizer,
    create_model,
    configure_training_mode,
    set_seed,
    train_one_epoch,
)
from src.classification.training_progress import (
    report_early_stopping, report_epoch_start, report_five_class_metrics,
)


GRADES = (0, 1, 2, 3, 4)


def create_grade_model(pretrained: bool = True, dropout: float = TINY_CONFIG.classifier_dropout,
                       model_name: str = "convnext_tiny", *, config: TrainingConfig | None = None) -> nn.Module:
    if model_name == LENS_V3A:
        config = config or FIVE_CLASS_CONFIGS[LENS_V3A_KD_EXPERIMENT]
        return LensV3A(dropout=config.classifier_dropout, drop_path=config.lens_drop_path)
    if model_name in LENS_GENERATION_MODELS:
        config = config or FIVE_CLASS_CONFIGS[f"{model_name}_5class"]
        return LENSGenerationNet(model_name, dropout=config.classifier_dropout, drop_path=config.lens_drop_path)
    if model_name in LENS_VARIANTS or model_name in (DUAL_MODEL, SPECIALIST_MODEL):
        preset = SPECIALIST_EXPERIMENT if model_name == SPECIALIST_MODEL else (
            f"{model_name}_5class{'_f2' if model_name == DUAL_MODEL else ''}"
        )
        config = config or FIVE_CLASS_CONFIGS[preset]
        global_model = LENSNet(
            "lens_tiny" if model_name in (DUAL_MODEL, SPECIALIST_MODEL) else model_name,
            kernel_sizes=config.lens_kernel_sizes, expansion_ratio=config.lens_expansion_ratio,
            nested_fusion=config.lens_nested_fusion, spatial_attention=config.lens_spatial_attention,
            dropout=config.classifier_dropout, drop_path=config.lens_drop_path,
        )
        if model_name == SPECIALIST_MODEL:
            return LensDR01Specialist(global_model, dropout=config.classifier_dropout)
        return LENSDualNet(global_model, dropout=config.classifier_dropout) if model_name == DUAL_MODEL else global_model
    if model_name in TIMM_MODELS:
        return create_model(model_name, pretrained, num_classes=len(GRADES), dropout=dropout)
    if model_name != "convnext_tiny":
        raise ValueError(f"Unsupported five-grade model: {model_name}")
    model = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
    model.classifier[2] = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(model.classifier[2].in_features, len(GRADES)),
    )
    return model


def load_specialist_source(model: LensDR01Specialist, config: TrainingConfig, split_hash: str) -> dict:
    directory = resolve_result_path(
        Path("results/classification/knowledge_distillation/lens_tiny") / SOURCE_EXPERIMENT / SOURCE_RUN,
    )
    metadata = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    fields = ("image_size", "preprocessing", "classifier_dropout", "lens_kernel_sizes", "lens_expansion_ratio",
              "lens_nested_fusion", "lens_spatial_attention", "lens_drop_path")
    training = metadata["training"]
    source = TrainingConfig(**training)
    if (
        metadata["experiment"] != SOURCE_EXPERIMENT or metadata["run_id"] != SOURCE_RUN
        or metadata["data"]["dataset"] != "clean_dataset" or metadata["data"]["split_sha256"] != split_hash
        or metadata["target"] != "level" or tuple(metadata["classes"]) != GRADES or source.model_name != "lens_tiny"
        or any(training[key] != (list(config.lens_kernel_sizes) if key == "lens_kernel_sizes" else getattr(config, key))
               for key in fields)
    ):
        raise ValueError("The frozen LensNet-Tiny configuration or validation split does not match the specialist.")
    path = directory / SOURCE_FILENAME
    if sha256_file(path) != SOURCE_SHA256:
        raise ValueError("Unexpected frozen LensNet-Tiny checkpoint hash.")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if checkpoint["epoch"] != SOURCE_EPOCH:
        raise ValueError(f"The frozen LensNet-Tiny checkpoint must be from epoch {SOURCE_EPOCH}.")
    history = pd.read_csv(directory / "history.csv", float_precision="round_trip")
    verify_checkpoint(checkpoint, metadata, source, history, split_hash, five_class=True,
                      use_best_val_ce=SOURCE_FILENAME == "best_val_ce_model.pt")
    model.global_branch.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return {"experiment": SOURCE_EXPERIMENT, "run_id": SOURCE_RUN,
            "filename": SOURCE_FILENAME, "epoch": SOURCE_EPOCH, "checkpoint_sha256": SOURCE_SHA256,
            "recorded_val_metrics": {
                key: checkpoint["metrics"][key]
                for key in ("val_dr01_roc_auc", "val_binary_roc_auc", "val_binary_pr_auc",
                            "val_5class_macro_f1", "val_binary_tuned_f2", "val_5class_qwk", "val_5class_ce")
            }}


def load_distillation_teacher(config: TrainingConfig, dataset: str, split_hash: str, device: torch.device
                              ) -> tuple[GradeDistillationLoss, dict]:
    run_dir = resolve_result_path(config.kd_teacher_run)
    metadata = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    training = metadata["training"]
    if (
        training["model_name"] not in {"convnext_tiny", "convnextv2_pico"}
        or metadata["target"] != "level"
        or tuple(metadata["classes"]) != GRADES
        or training["image_size"] != config.image_size
        or metadata["data"].get("dataset") != dataset
        or metadata["data"].get("split_sha256") != split_hash
    ):
        raise ValueError("The distillation teacher must use five grades, the same image size and the same dataset split.")
    teacher_config = TrainingConfig(**{
        key: training[key]
        for key in ("model_name", "training_mode", "preprocessing", "image_size", "batch_size", "classifier_dropout")
    })
    checkpoint_path = run_dir / "best_model.pt"
    checkpoint_hash = sha256_file(checkpoint_path)
    if config.model_name in PINNED_KD_MODELS and (
        checkpoint_hash != LENS_KD_TEACHER_SHA256 or training["model_name"] != "convnext_tiny"
        or training["preprocessing"] != "crop_clahe_resize"
    ):
        raise ValueError("The LensNet generation KD teacher must match the pinned ConvNeXt-Tiny CLAHE checkpoint.")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    history = pd.read_csv(run_dir / "history.csv", float_precision="round_trip")
    verify_checkpoint(checkpoint, metadata, teacher_config, history, split_hash, five_class=True)
    if config.model_name in PINNED_KD_MODELS and checkpoint["epoch"] != LENS_KD_TEACHER_EPOCH:
        raise ValueError(f"The LensNet generation KD teacher must come from epoch {LENS_KD_TEACHER_EPOCH}.")
    teacher = create_grade_model(False, teacher_config.classifier_dropout, teacher_config.model_name)
    teacher.load_state_dict(checkpoint["model_state_dict"], strict=True)
    provenance = {
        "run_id": metadata["run_id"], "model_name": teacher_config.model_name, "epoch": checkpoint["epoch"],
        "preprocessing": teacher_config.preprocessing, "checkpoint_sha256": checkpoint_hash,
    }
    criterion = GradeDistillationLoss(teacher, config.kd_temperature, config.kd_weight, config.ordinal_loss_weight)
    return criterion.to(device), provenance


@torch.no_grad()
def evaluate_grades(model, loader, device, split: str = "val", *,
                    amp_dtype: torch.dtype | None = torch.bfloat16,
                    validation_thresholds: dict[int, float] | None = None,
                    min_specificity: float | None = None,
                    decision_threshold: float | None = None,
                    branch_validation: dict | None = None,
                    reporting_min_specificity: float | None = None,
                    predictions: list | None = None,
                    attention_output: Path | None = None) -> dict[str, float | None]:
    if ((min_specificity is not None or reporting_min_specificity is not None)
            and (split != "val" or decision_threshold is not None)):
        raise ValueError("Binary threshold fitting is only allowed on validation without a supplied threshold.")
    model.eval()
    specialist = isinstance(model, LensDR01Specialist)
    normalization = specialist_normalization(loader, device) if specialist else None
    dual = isinstance(model, LENSDualNet)
    heads = ("", "global_", "soft_", "strict_") if specialist else ("", "global_", "local_") if dual else ("",)
    groups = {name: [] for name in heads}
    grades, attention_rows, names, routes = [], [], [], []
    for images, labels, *extra in loader:
        if specialist:
            images = transfer_specialist_inputs(images, device, normalization)
        else:
            images = tuple(img.to(device, non_blocking=True) for img in images) if dual else images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda" and amp_dtype is not None):
            if specialist:
                heads = model.heads_from_logits(*images) if images[0].ndim == 2 else model.forward_heads(*images)
                conditional, original, soft, strict, routed, attention = heads
                outputs = (conditional, original, soft, conditional)
                routes.append(routed.cpu().numpy())
            elif dual:
                full, global_logits, local_logits, attention = model.forward_heads(*images)
                outputs = (full, global_logits, local_logits)
            else:
                outputs = (model(images),)
        for (name, batches), logits in zip(groups.items(), outputs, strict=True):
            if name == "strict_":
                ce, bce, _, probs, margin = groups[""][-1]
                batches.append((ce, bce, strict.cpu().numpy(), probs, margin))
                continue
            logits = logits.float()
            if predictions is not None and not name:
                predictions.append((logits.cpu(), labels.cpu(), extra[0]))
            probs = logits.softmax(dim=1)
            # log[P(DR) / P(no DR)] directly from the five logits.
            dr_logits = torch.logsumexp(logits[:, 1:] - logits[:, :1], dim=1)
            ce = F.cross_entropy(logits, labels, reduction="sum").item()
            bce = F.binary_cross_entropy_with_logits(dr_logits, (labels > 0).float(), reduction="sum").item()
            batches.append((ce, bce, logits.argmax(dim=1).cpu().numpy(),
                            probs[:, 1:].sum(dim=1).cpu().numpy(), (logits[:, 1] - logits[:, 0]).cpu().numpy()))
        grades.append(labels.cpu().numpy())
        if attention_output is not None:
            if not (dual or specialist) or not extra:
                raise ValueError("Attention output requires a Dual loader with image names.")
            attention_rows.append(attention.cpu().numpy())
            names.extend(extra[0])

    if not grades:
        raise ValueError(f"The {split} split is empty.")
    targets = np.concatenate(grades)
    if attention_output is not None:
        with attention_output.open("xb") as stream:
            np.savez_compressed(stream, image=names, weights=np.concatenate(attention_rows),
                                boxes=patch_boxes(*images[1].shape[-2:]))
    metrics = {}
    for name, batches in groups.items():
        thresholds, cutoff = validation_thresholds, decision_threshold
        if name and split != "val":
            validation = branch_validation or {}
            thresholds = {
                target: validation[f"val_{name}dr01_threshold_at_specificity_{target}"]
                for target in SPECIFICITIES
                if validation.get(f"val_{name}dr01_threshold_at_specificity_{target}") is not None
            }
            cutoff = validation.get(f"val_{name}binary_tuned_threshold")
        specificity = min_specificity
        if not name and specificity is None:
            specificity = reporting_min_specificity
        scores = _score_grades(batches, targets, split, thresholds, specificity, cutoff)
        if specialist:
            scores.update(_specialist_metrics(groups, name, targets, np.concatenate(routes), split))
        metrics.update({f"{split}_{name}{key.removeprefix(split + '_')}": val for key, val in scores.items()})
    return metrics


def _calibration(targets, probabilities):
    if not len(targets):
        return None, None
    probabilities = probabilities.clip(0, 1)
    bins = np.minimum((15 * probabilities).astype(int), 14)
    error = sum(abs(float((probabilities[bins == index] - targets[bins == index]).sum()))
                for index in range(15)) / len(targets)
    return float(np.mean((probabilities - targets)**2)), error


def _specialist_metrics(groups, name, targets, routed, split):
    original = np.concatenate([batch[2] for batch in groups["global_"]])
    predictions = np.concatenate([batch[2] for batch in groups[name]])
    binary_score = np.concatenate([batch[3] for batch in groups[name]])
    margins = np.concatenate([batch[4] for batch in groups[name]])
    selected = targets <= 1
    pair_targets, pair_margins = targets[selected], margins[selected].astype(np.float64)
    brier, ece = _calibration(targets > 0, binary_score)
    pair_prob = np.exp(-np.logaddexp(0, -pair_margins))
    pair_brier, pair_ece = _calibration(pair_targets, pair_prob)
    correct = predictions == targets
    originally_correct = original == targets
    return {
        f"{split}_dr01_bce": float(np.logaddexp(0, (1 - 2 * pair_targets) * pair_margins).mean()) if len(pair_targets) else None,
        f"{split}_dr01_brier": pair_brier, f"{split}_dr01_ece": pair_ece,
        f"{split}_binary_brier": brier, f"{split}_binary_ece": ece,
        f"{split}_corrected_errors": int((correct & ~originally_correct).sum()),
        f"{split}_introduced_errors": int((~correct & originally_correct).sum()),
        f"{split}_local_calls": len(targets) if name == "soft_" else 0 if name == "global_" else int(routed.sum()),
    }


def _score_grades(batches, targets, split, validation_thresholds, min_specificity, decision_threshold):
    ce, bce, predicted_grades, dr_probabilities, dr01_margins = zip(*batches, strict=True)
    predictions = np.concatenate(predicted_grades)
    binary_targets = targets > 0
    dr_scores = np.concatenate(dr_probabilities)
    binary = calculate_binary_metrics(binary_targets, dr_scores)
    binary["f2"] = float(f2_from_counts(binary["tp"], binary["fp"], binary["fn"]))
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, labels=GRADES, zero_division=0,
    )
    matrix = confusion_matrix(targets, predictions, labels=GRADES)
    metrics = {
        f"{split}_5class_ce": sum(ce) / len(targets),
        f"{split}_binary_bce": sum(bce) / len(targets),
        f"{split}_5class_accuracy": float(accuracy_score(targets, predictions)),
        f"{split}_5class_macro_f1": float(f1.mean()),
        **{f"{split}_binary_{key}": float(value) if isinstance(value, np.floating) else value
           for key, value in binary.items()},
        **grading_metrics(targets, predictions, matrix, split),
        **dr01_metrics(targets, np.concatenate(dr01_margins), split, validation_thresholds),
    }
    if min_specificity is not None or decision_threshold is not None:
        # Float32 summation of probabilities can round just above one.
        bounded_scores = dr_scores.clip(0, 1)
        if min_specificity is not None:
            tuned = optimize_binary_threshold(binary_targets, bounded_scores, min_specificity=min_specificity)
        else:
            tuned = binary_operating_metrics(binary_targets, bounded_scores, decision_threshold)
        metrics.update({f"{split}_binary_tuned_{key}": value for key, value in tuned.items()})
    for grade in GRADES:
        prefix = f"{split}_grade_{grade}"
        metrics.update({
            f"{prefix}_precision": float(precision[grade]),
            f"{prefix}_recall": float(recall[grade]),
            f"{prefix}_f1": float(f1[grade]),
            f"{prefix}_support": int(support[grade]),
        })
        metrics.update({f"{prefix}_pred_{pred}": int(matrix[grade, pred]) for pred in GRADES})
    return metrics


def grade_amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.float16
    return torch.bfloat16


@torch.no_grad()
def cache_specialist_validation(model, rows, config, device, amp_dtype):
    # Reuse the canonical 512-pixel loader for this single deterministic pass.
    global_loader = create_dataloader(
        rows, "val", replace(config, lens_detail_size=None, persistent_workers=False),
        use_grade_labels=True, include_names=True,
    )
    by_id = {}
    for images, _, names in global_loader:
        with torch.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
            logits = model.global_logits(images.to(device, non_blocking=True)).cpu()
        for name, row in zip(names, logits, strict=True):
            key = Path(name).stem
            if key in by_id:
                raise ValueError(f"Duplicate validation image {key}")
            by_id[key] = row
    return by_id


def warmup_cosine(epoch_index: int, warmup: int, epochs: int) -> float:
    if epoch_index < warmup:
        return (epoch_index + 1) / warmup
    return (1 + math.cos(math.pi * (epoch_index - warmup) / max(1, epochs - warmup))) / 2


def grade_training_device(experiment, require_bf16):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = grade_amp_dtype(device)
    if require_bf16 and (device.type != "cuda" or amp_dtype != torch.bfloat16):
        raise RuntimeError(f"{experiment} requires CUDA with native BF16 support.")
    return device, amp_dtype


def run_five_class(output_dir: Path, experiment: str | None = None, dataset: str | None = None,
                   *, no_clahe: bool = False, pretrained: bool = True, preprocessed: bool = False,
                   config: TrainingConfig | None = None, resume: bool = False, paired=None) -> None:
    state = None
    if resume:
        saved, state, restore_config = load_run(output_dir)
        experiment = experiment or saved["experiment"]
        if (experiment not in FIVE_CLASS_CONFIGS and paired is None) or experiment != saved["experiment"]:
            raise ResumeError("Resume requires a saved run from the five-grade training pipeline.")
        dataset = dataset or saved["data"]["dataset"]
        pretrained = saved["pretrained_weights"] is not None
        config = config or TrainingConfig(**saved.get("resume_training", saved["training"]))
    experiment = experiment or "convnext_tiny_5class"
    config = config or FIVE_CLASS_CONFIGS[experiment]
    fixed_ablation = experiment in LENS_V1_AUGMENTATION_ABLATIONS
    new_generation = config.model_name in LENS_GENERATION_MODELS
    if preprocessed and not new_generation:
        config = with_preprocessed_input(config)
    elif preprocessed:
        config = replace(config, preprocessed=True)
    if no_clahe:
        config = replace(config, preprocessing="crop_resize")
    dual = config.model_name == DUAL_MODEL
    specialist = config.model_name == SPECIALIST_MODEL
    lens = dual or specialist or new_generation or config.model_name in LENS_VARIANTS
    monitor = config.checkpoint_monitor
    optimize_f2 = monitor == F2_MONITOR or specialist
    tune_f2 = optimize_f2 or new_generation
    cached_kd = paired is not None and paired.arm == "kd"
    distilling = config.kd_teacher_run is not None or cached_kd
    generation_kd_model = LENS_GENERATION_KD_EXPERIMENTS.get(experiment)
    snapshot_epochs = LENS_V2_KD_SNAPSHOT_EPOCHS if generation_kd_model else ()
    auxiliary = bool(config.ordinal_loss_weight or config.dr01_loss_weight)
    if generation_kd_model and (config.model_name != generation_kd_model or not distilling
                                or (config.kd_temperature, config.kd_weight) != (3.0, 0.5)):
        raise ValueError(f"{experiment} requires {generation_kd_model} and reference KD (T=3, weight=0.5).")
    if new_generation and (
        dataset not in (None, "clean_dataset") or config.preprocessing != "crop_clahe_resize"
        or config.training_mode != ("full_finetune" if paired else "from_scratch") or config.image_size != 512 or auxiliary
        or (distilling and not (generation_kd_model or cached_kd))
        or config.local_loss_weight or config.split_learning_rates or monitor != MACRO_F1_MONITOR
        or not config.use_scheduler or config.dataloader_seed is None or config.persistent_workers
    ):
        raise ValueError("LensNet generation presets require the clean 512-pixel CLAHE input and Macro F1 selection.")
    if specialist and (
        auxiliary or distilling or config.local_loss_weight or config.split_learning_rates or monitor != DR01_AUC_MONITOR
        or not 0 <= config.specialist_max_metric_drop <= 1
    ):
        raise ValueError("Specialist training requires DR01 AUC selection and only its binary objective.")
    if (dual or specialist) and (
        auxiliary or not optimize_f2 or config.lens_detail_size is None
        or dataset not in (None, "clean_dataset")
    ):
        raise ValueError("Dual requires clean_dataset, a detail input, F2 selection and disabled ordinal/DR0/DR1 losses.")
    if distilling and (config.dr01_loss_weight or not lens or not (optimize_f2 or generation_kd_model or cached_kd)):
        raise ValueError("Distillation requires a supported LENS selection protocol and disabled DR0/DR1 loss.")
    min_delta = config.min_delta_f2 if optimize_f2 else config.min_delta_val_loss
    selection = CheckpointSelection(monitor, min_delta, config.early_stopping_patience,
                                    paired.first_stale_epoch - 1 if paired else config.warmup_epochs)
    macro = CheckpointSelection(MACRO_F1_MONITOR, min_delta, config.early_stopping_patience, config.warmup_epochs) if dual else None
    if tune_f2 and not 0 <= config.min_specificity <= 1:
        raise ValueError("Minimum specificity must be in [0, 1].")
    max_batch = MAX_SPECIALIST_BATCH_SIZE if specialist else MAX_LENS_BATCH_SIZE
    if lens and not 1 <= config.batch_size <= max_batch:
        raise ValueError(f"LENS physical batch size must be in [1, {max_batch}].")
    pretrained = pretrained and not lens
    dataset = dataset or ("clean_dataset" if lens or config.model_name in TIMM_MODELS else "original")
    device, amp_dtype = grade_training_device(experiment, not lens or config.require_bf16)
    effective_batch = config.effective_batch_size or config.batch_size
    if effective_batch < config.batch_size or effective_batch % config.batch_size:
        raise ValueError("The physical batch size must divide the effective batch size.")
    accumulation_steps = effective_batch // config.batch_size
    torch.backends.cudnn.benchmark = device.type == "cuda" and not (dual or specialist or new_generation)
    set_seed(config.random_seed)
    source_split = DATASET_MANIFESTS[dataset]
    if paired:
        rows, split_hash = paired.data()
    else:
        rows, split_hash = (read_dataset(dataset, development_only=True) if new_generation or fixed_ablation
                            else read_dataset(dataset))
    train_rows = rows.loc[rows.split.eq("train")]
    if specialist:
        train_rows = train_rows.loc[train_rows.level.isin((0, 1))]
    named = {"include_names": True} if paired else {}
    ablation = ablation_plan(experiment, train_rows, config, split_hash) if fixed_ablation else None
    train_options = dict(named)
    if ablation:
        train_options["balance_classes"] = ablation["sampling"] == "class_balanced"
        if "pca" in ablation:
            train_options["heavy_augmentation"] = HeavyFundusAugmentation(ablation["pca"])
    train = create_dataloader(train_rows if specialist else rows, "train", config, use_grade_labels=True, **train_options)
    if ablation and len(train) != ablation["physical_batches_per_validation_interval"]:
        raise ValueError("Training loader length differs from the fixed ablation budget.")
    if not specialist:
        val = create_dataloader(rows, "val", config, use_grade_labels=True, **named)

    model = create_grade_model(pretrained and state is None, config.classifier_dropout, config.model_name, config=config).to(device)
    if specialist:
        specialist_source = load_specialist_source(model, config, split_hash)
        model.detail_encoder.to(memory_format=torch.channels_last)
        frozen_logits = cache_specialist_validation(model, rows, config, device, amp_dtype)
        val = create_dataloader(rows, "val", config, use_grade_labels=True, frozen_val_logits=frozen_logits)
    if dual or new_generation:
        model.to(memory_format=torch.channels_last)
    if paired and state is None:
        paired.initialize(model, split_hash)
    if config.model_name in TIMM_MODELS:
        configure_training_mode(model, config)
    optimizer = create_optimizer(model, config)
    groups = optimizer_settings(optimizer)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, paired.schedule if paired else lambda epoch: warmup_cosine(epoch, config.warmup_epochs, config.num_epochs),
    ) if lens and config.use_scheduler else None
    criterion = nn.CrossEntropyLoss()
    if specialist:
        counts = train_rows.level.value_counts().reindex((0, 1), fill_value=0)
        criterion = DR01SpecialistLoss(counts.tolist(), config.specialist_pos_weight).to(device)
    distillation = None
    if cached_kd:
        criterion, teacher_provenance = paired.loss(train_rows, split_hash, device)
    elif distilling:
        distillation, teacher_provenance = load_distillation_teacher(config, dataset, split_hash, device)
        criterion = distillation
    if dual or (auxiliary and not distilling):
        train_counts = rows.loc[rows["split"].eq("train"), "level"].value_counts().reindex(GRADES, fill_value=0)
        criterion = (DualGradeLoss(train_counts.tolist(), config.local_loss_weight, distillation) if dual else
                     LENSGradeLoss(config.ordinal_loss_weight, config.dr01_loss_weight, train_counts.tolist())).to(device)

    resume_training = asdict(config)
    resume_training["lens_kernel_sizes"] = list(config.lens_kernel_sizes)
    training = dict(resume_training)
    del training["min_delta_roc_auc"]
    if not lens:
        del training["backbone_last_stage_learning_rate"]
        training["learning_rate"] = training["backbone_learning_rate"] = groups["backbone"]["learning_rate"]
    metadata = {
        "experiment": experiment, "run_id": output_dir.name,
        "training": training, "classes": list(GRADES), "target": "level",
        "pretrained_weights": IMAGENET_WEIGHTS[config.model_name] if pretrained else None,
        "optimizer": "AdamW", "optimizer_param_groups": groups, "loss": type(criterion).__name__,
        "scheduler": "warmup_cosine" if scheduler else None,
        "amp_dtype": str(amp_dtype).removeprefix("torch.") if device.type == "cuda" else "float32",
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "checkpoint_monitor": monitor, "early_stopping_monitor": monitor,
        "min_delta_binary_bce": config.min_delta_val_loss, "binary_threshold": EVALUATION_THRESHOLD,
        "data": {"dataset": dataset, "images_dir": str(IMAGES_DIR), "split_manifest": source_split.name,
                 "source_split": source_split.relative_to(PROJECT_ROOT).as_posix(), "split_sha256": split_hash,
                 "augmentation_splits": ["train"]},
    }
    if paired:
        metadata["paired"] = paired.protocol()
    if ablation:
        metadata["augmentation_ablation"] = ablation
        metadata["early_stopping_monitor"] = None
    if tune_f2:
        metadata["min_specificity"] = config.min_specificity
    if optimize_f2:
        metadata["min_delta_f2"] = min_delta
    if new_generation:
        metadata.update(
            architecture=generation_architecture(config.model_name), min_delta_macro_f1=min_delta,
            secondary_checkpoint_monitor=GRADE_CE_MONITOR, macro_checkpoint_monitor=MACRO_F1_MONITOR,
            tuned_f2_checkpoint_monitor=F2_MONITOR,
        )
    if distilling:
        metadata.update(distillation_teacher=teacher_provenance, secondary_checkpoint_monitor=GRADE_CE_MONITOR)
    if snapshot_epochs:
        metadata["snapshot_epochs"] = list(snapshot_epochs)
    if dual:
        metadata.update(
            early_stopping_monitor=[monitor, MACRO_F1_MONITOR], secondary_checkpoint_monitor=GRADE_CE_MONITOR,
            macro_checkpoint_monitor=MACRO_F1_MONITOR, local_class_weights=criterion.class_weights.tolist(),
        )
    if specialist:
        metadata.update(
            frozen_global_source=specialist_source, specialist_pos_weight=criterion.pos_weight.item(),
            macro_checkpoint_monitor=MACRO_F1_MONITOR, validation_primary_mode="conditional",
            validation_global_cache="in_memory_by_image_id",
            min_delta_dr01_auc=config.min_delta_f2,
            specialist_train_grade_counts={f"DR{grade}": int(value) for grade, value in counts.items()},
        )
    if config.dr01_loss_weight:
        metadata["dr01_class_weights"] = criterion.dr01_class_weights.tolist()
    if not resume or "method" in saved:
        metadata["method"] = training_method(pretrained=pretrained, teacher=distilling, task_checkpoint=bool(paired),
                                             hierarchy=specialist, frozen_source=specialist)
    if not resume or "resume_training" in saved:
        metadata["resume_training"] = resume_training
    if not resume:
        initialize_run(output_dir, metadata)
    elif metadata != saved:
        raise ResumeError("The current configuration or data differs from the saved training run.")
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda" and amp_dtype == torch.float16)
    history = []
    validation = []
    best_grade_ce = math.inf
    best_grade_f2 = -math.inf
    specialist_best = {}
    start_epoch = 1
    if state is not None:
        checkpoint = state["checkpoint"]
        if (any(checkpoint.get(key) != metadata.get(key) for key in ("run_id", "experiment", "architecture"))
                or checkpoint["split_sha256"] != split_hash):
            raise ResumeError("The latest checkpoint does not belong to this training run.")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        scaler.load_state_dict(checkpoint["scaler_state_dict"])
        selection.load_state_dict(state["early_stopping"])
        if macro is not None:
            macro.load_state_dict(state["macro_early_stopping"])
        best_grade_ce, best_grade_f2 = state["best_grade_ce"], state["best_grade_f2"]
        specialist_best = state.get("specialist_best", {})
        history, start_epoch = state["history"], checkpoint["epoch"] + 1
        if paired:
            validation = state["validation"]
            if len(validation) != len(history):
                raise ResumeError("Incomplete paired validation history")
        for loader, generator_state in zip((train, val), state.get("loader_rng", ())):
            if generator_state is not None:
                loader.generator.set_state(generator_state)
        repair_epoch(output_dir, state)
        restore_rng(state["rng"], device)
        del state, checkpoint
    if resume and restore_config:
        write_run_metadata(output_dir, metadata)
    if resume:
        stopped = selection.stale_epochs >= selection.patience and (macro is None or macro.stale_epochs >= macro.patience)
        if (stopped and not fixed_ablation) or start_epoch > config.num_epochs:
            print("Training completed.", flush=True)
            return
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("Run directory:", output_dir)
    with SummaryWriter(log_dir=output_dir / "tensorboard", purge_step=start_epoch if resume else None) as writer:
        for epoch in range(start_epoch, config.num_epochs + 1):
            report_epoch_start(epoch, config.num_epochs, trainable)
            if new_generation:
                train.generator.manual_seed(config.dataloader_seed + epoch - 1)
            if ablation and train_options["balance_classes"]:
                train.sampler.set_window(epoch - 1)
            model.train()
            if config.training_mode == "head_only":
                configure_training_mode(model, config)
            predictions = []
            train_loss = train_one_epoch(model, train, criterion, optimizer, scaler, device,
                                         amp_dtype=amp_dtype, accumulation_steps=accumulation_steps,
                                         **({"max_grad_norm": paired.clip} if paired else {}))
            metrics = evaluate_grades(model, val, device, amp_dtype=amp_dtype,
                                      min_specificity=config.min_specificity if tune_f2 else None,
                                      reporting_min_specificity=config.min_specificity,
                                      **({"predictions": predictions} if paired else {}))
            if paired:
                metrics.update(paired.record(epoch, predictions, validation, optimizer, model))
            if isinstance(train_loss, dict):
                train_scores = {"train_5class_ce": train_loss["train_ce_loss"], **train_loss}
            elif specialist:
                train_scores = {"train_dr01_bce": train_loss}
            else:
                train_scores = {"train_loss" if auxiliary else "train_5class_ce": train_loss}
            scores = {**train_scores, **metrics}
            if ablation:
                scores["optimizer_steps"] = epoch * ablation["optimizer_steps_per_validation_interval"]
            if specialist:
                guard = config.specialist_max_metric_drop
                scores["val_specialist_eligible"] = int(
                    metrics[DR01_AUC_MONITOR] >= metrics["val_global_dr01_roc_auc"]
                    and all(metrics[f"val_{key}"] >= metrics[f"val_global_{key}"] - guard
                            for key in ("5class_macro_f1", "5class_qwk", "binary_roc_auc", "binary_tuned_f2"))
                )
            if scheduler is not None:
                scores["learning_rate"] = scheduler.get_last_lr()[0]
            invalid = [name for name, value in scores.items() if value is not None and not np.isfinite(value)]
            if invalid:
                raise FloatingPointError(f"Non-finite metrics at epoch {epoch}: {', '.join(invalid)}")
            for name, value in scores.items():
                if value is not None:
                    writer.add_scalar(name, value, epoch)
            writer.flush()
            history.append({"epoch": epoch, **scores})
            report_five_class_metrics(scores)

            save_checkpoint, should_stop = selection.update(metrics[monitor], epoch)
            checkpoints = {"best_model.pt": monitor} if save_checkpoint else {}
            if (distilling or dual or new_generation) and metrics[GRADE_CE_MONITOR] < best_grade_ce:
                best_grade_ce = metrics[GRADE_CE_MONITOR]
                checkpoints["best_val_ce_model.pt"] = GRADE_CE_MONITOR
            if new_generation and save_checkpoint:
                checkpoints["best_macro_f1_model.pt"] = MACRO_F1_MONITOR
            if new_generation and metrics[F2_MONITOR] > best_grade_f2:
                best_grade_f2 = metrics[F2_MONITOR]
                checkpoints["best_tuned_f2_model.pt"] = F2_MONITOR
            if macro is not None:
                save_macro, stop_macro = macro.update(metrics[MACRO_F1_MONITOR], epoch)
                should_stop = should_stop and stop_macro
                if save_macro:
                    checkpoints["best_macro_f1_model.pt"] = MACRO_F1_MONITOR
            if specialist:
                for filename, selected_by, direction in (
                    ("best_macro_f1_model.pt", MACRO_F1_MONITOR, 1),
                    ("best_tuned_f2_model.pt", F2_MONITOR, 1),
                    ("best_dr01_bce_model.pt", DR01_BCE_MONITOR, -1),
                    ("recommended_model.pt", DR01_AUC_MONITOR, 1),
                ):
                    if filename == "recommended_model.pt" and not scores["val_specialist_eligible"]:
                        continue
                    score = direction * metrics[selected_by]
                    if score > specialist_best.get(filename, -math.inf):
                        specialist_best[filename] = score
                        checkpoints[filename] = selected_by
            if scheduler is not None:
                scheduler.step()
            checkpoint = {
                "experiment": metadata["experiment"], "run_id": output_dir.name,
                "epoch": epoch, "metrics": scores,
                "model_name": config.model_name, "training_mode": config.training_mode,
                "preprocessing": config.preprocessing, "image_size": config.image_size,
                "batch_size": config.batch_size, "split_sha256": split_hash,
                "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
            }
            if tune_f2:
                checkpoint["binary_decision_threshold"] = scores[TUNED_THRESHOLD]
            if lens:
                checkpoint["lens_model_settings"] = {
                    key: value for key, value in training.items() if key.startswith("lens_")
                }
            if scheduler is not None:
                checkpoint["scheduler_state_dict"] = scheduler.state_dict()
            if new_generation:
                checkpoint["architecture"] = metadata["architecture"]
            if generation_kd_model or cached_kd:
                checkpoint["distillation_teacher"] = metadata["distillation_teacher"]
            commit_epoch(output_dir, checkpoint, history, checkpoints, {
                "metadata": metadata, "early_stopping": selection.state_dict(),
                **({"validation": validation} if paired else {}),
                "macro_early_stopping": macro.state_dict() if macro is not None else None,
                "best_grade_ce": best_grade_ce, "best_grade_f2": best_grade_f2,
                "specialist_best": specialist_best, "rng": capture_rng(device),
                "loader_rng": [loader.generator.get_state() if loader.generator is not None else None
                               for loader in (train, val)],
            }, snapshot=epoch in snapshot_epochs)
            if paired and paired.pause and epoch == 1:
                return
            if should_stop and not fixed_ablation:
                report_early_stopping(monitor, epoch=epoch, best=selection.best)
                break
    if specialist and "recommended_model.pt" not in specialist_best:
        print("No checkpoint met the DR01 specialist validation guard relative to the frozen baseline.", flush=True)
    print("Training completed.", flush=True)
