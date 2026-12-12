import json
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.eyepacs_paths import PROJECT_ROOT
from src.classification.checkpoint_selection import DR01_AUC_MONITOR, F2_MONITOR
from src.classification.dr01_specialist import SPECIALIST_MODEL
from src.classification.detail_dr01 import DETAIL_EXPERIMENTS
from src.classification.evaluation import read_dataset, sha256_file, verify_checkpoint, verify_split
from src.classification.grade_metrics import SPECIFICITIES
from src.classification.lens_net import LENS_VARIANTS
from src.classification.lens_net_v3a import LENS_GENERATION_MODELS, generation_architecture
from src.classification.lens_dual import DUAL_MODEL
from src.classification.result_paths import resolve_result_path
from src.eyepacs_paths import REFERENCE_SPLIT, REFERENCE_SPLIT_SHA256
from src.classification.presets import (
    BASE_EXPERIMENTS,
    NO_CLAHE_CONFIG,
    EVALUATION_THRESHOLD,
    FIVE_CLASS_CONFIGS,
    IMAGES_DIR,
    NAMED_CONFIGS,
)
from src.classification.training_config import TrainingConfig
from src.data.preprocessing import PREPROCESSING_FUNCTIONS
from src.classification.training import (
    configure_training_mode,
    count_parameters,
    create_dataloader,
    create_model,
    evaluate,
    print_metrics,
    prepared_image_directory,
)


def evaluate_checkpoint(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    output_dir: Path,
    run_id: str | None = None,
    *,
    checkpoint: dict | None = None,
    result_info: dict | None = None,
) -> None:
    print("\nLoading best model for final test evaluation...")
    if checkpoint is None:
        checkpoint = torch.load(output_dir / "best_model.pt", map_location="cpu", weights_only=True)
    if run_id is not None and checkpoint.get("run_id") != run_id:
        raise ValueError("The checkpoint's run ID does not match the configuration.")
    model.load_state_dict(checkpoint["model_state_dict"])

    full_b3 = (checkpoint.get("model_name"), checkpoint.get("training_mode")) == (
        "efficientnet_b3", "full_finetune"
    )
    test_loss, test_metrics = evaluate(
        model, test_loader, nn.BCEWithLogitsLoss(), device, use_amp=not full_b3,
        amp_dtype=torch.bfloat16 if checkpoint.get("model_name") == "convnext_tiny" else None,
    )
    if not all(np.isfinite(value) for value in (test_loss, *test_metrics.values())):
        raise FloatingPointError("Non-finite binary test metrics.")

    print_metrics("Test", test_loss, test_metrics)

    test_results = {
        "test_loss": test_loss,
        **{f"test_{key}": value for key, value in test_metrics.items()}
    }
    if run_id is not None:
        test_results.update(run_id=run_id, checkpoint_epoch=checkpoint["epoch"])
    if result_info is not None:
        test_results.update(result_info)

    pd.DataFrame([test_results]).to_csv(
        output_dir / "test_results.csv", index=False, mode="x"
    )


# These experiment names identify the retired train-only filtering protocol.
LEGACY_SPLITS = {
    "convnext_tiny_5class_no_clahe_cleaned": "ad178e9f552946b4dcd4e8a47ef2f23e7da1d2d45393e228146026cdd3dfb7f3",
    "convnext_tiny_5class_no_clahe_cleaned_full": "405f78b1613a8a347894834ce97b8731f7293464e5edb1bb087cab77a3b084fa",
}


def read_run_split(experiment, data, local_path, expected_hash):
    if experiment in LEGACY_SPLITS:
        if expected_hash != LEGACY_SPLITS[experiment] or "dataset" in data:
            raise ValueError("Historical train-only split identity mismatch")
        if not local_path.exists():
            revision = "cee754f9ea0ae0196d3a30f04b92f09a0138aee8"
            blob = f"{revision}:manifests/{experiment}/split.csv"
            with TemporaryDirectory() as directory:
                historical = Path(directory) / "split.csv"
                with historical.open("wb") as stream:
                    result = subprocess.run(["git", "show", blob], cwd=PROJECT_ROOT, stdout=stream)
                if result.returncode:
                    raise FileNotFoundError(f"Restore {blob} to {local_path} or fetch its Git history")
                return verify_split(historical, expected_hash)
    elif "dataset" in data:
        rows, digest = read_dataset(data["dataset"])
        if digest != expected_hash or (local_path.exists() and sha256_file(local_path) != digest):
            raise ValueError("Dataset checksum differs from the saved run")
        return rows, digest
    return verify_split(local_path if local_path.exists() else REFERENCE_SPLIT, expected_hash)


def evaluate_saved_run(output_dir: Path, images_dir: Path = IMAGES_DIR, *, use_best_val_ce: bool = False,
                       use_best_macro_f1: bool = False, use_best_tuned_f2: bool = False,
                       split: str = "test", save_attention: bool = False,
                       specialist_checkpoint: str | None = None, detail_checkpoint: str | None = None,
                       predictions_file: Path | None = None, detail_stage: str | None = None) -> None:
    output_dir = resolve_result_path(output_dir)
    if split not in ("val", "test") or sum((use_best_val_ce, use_best_macro_f1, use_best_tuned_f2,
                                          specialist_checkpoint is not None)) > 1:
        raise ValueError("Select a validation or test split and one checkpoint.")
    suffix = f"_{specialist_checkpoint}" if specialist_checkpoint else (
        "_best_val_ce" if use_best_val_ce else "_best_macro_f1" if use_best_macro_f1 else "_best_tuned_f2" if use_best_tuned_f2 else ""
    )
    result_filename = f"{split}_results{suffix}.csv"
    if detail_checkpoint is None and predictions_file is None and detail_stage is None and (output_dir / result_filename).exists():
        raise FileExistsError(f"Test results already exist in {output_dir}.")
    metadata = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    experiment = metadata.get("experiment")
    if experiment in DETAIL_EXPERIMENTS:
        if split != "val" or save_attention or use_best_val_ce or use_best_macro_f1 or use_best_tuned_f2 or specialist_checkpoint:
            raise ValueError("Standalone Detail supports validation and --detail-checkpoint only.")
        from src.classification.train_detail_dr01 import evaluate_detail_run

        evaluate_detail_run(output_dir, detail_checkpoint or "auc", predictions_file, detail_stage)
        return
    if detail_checkpoint or detail_stage or predictions_file is not None:
        raise ValueError("Detail checkpoint and prediction export options require a standalone Detail run.")
    five_class = experiment in FIVE_CLASS_CONFIGS or experiment in LEGACY_SPLITS
    recovered = metadata.get("recovery")
    if (use_best_val_ce or use_best_macro_f1 or use_best_tuned_f2 or split == "val") and not five_class:
        raise ValueError("This evaluation option requires a five-grade run.")
    if experiment not in (*BASE_EXPERIMENTS, *NAMED_CONFIGS, *FIVE_CLASS_CONFIGS, *LEGACY_SPLITS) and not recovered:
        raise ValueError("This run has no supported experiment configuration or recovery record.")

    training = dict(metadata["training"])
    dual = training["model_name"] == DUAL_MODEL
    specialist = training["model_name"] == SPECIALIST_MODEL
    new_generation = training["model_name"] in LENS_GENERATION_MODELS
    if new_generation and metadata.get("architecture") != generation_architecture(training["model_name"]):
        raise ValueError("The saved LensNet stage architecture differs from the registered model.")
    lens = dual or specialist or new_generation or training["model_name"] in LENS_VARIANTS
    if specialist and use_best_val_ce:
        raise ValueError("The DR01 specialist uses a dedicated DR01 BCE checkpoint.")
    if specialist_checkpoint is not None and not specialist:
        raise ValueError("Select a specialist checkpoint only for a DR01 specialist run.")
    if save_attention and not (dual or specialist):
        raise ValueError("Patch attention is available for Dual runs.")
    if five_class:
        from src.classification.train_convnext_tiny_5class import GRADES, create_grade_model, evaluate_grades, grade_amp_dtype

        preset = NO_CLAHE_CONFIG if experiment in LEGACY_SPLITS else FIVE_CLASS_CONFIGS[experiment]
        amp_modes = ("float32", "float16", "bfloat16") if lens else ("bfloat16",)
        auxiliary = lens and (training.get("ordinal_loss_weight") or training.get("dr01_loss_weight"))
        distilling = lens and training.get("kd_teacher_run") is not None
        expected_loss = "DualGradeLoss" if dual else (
            "GradeDistillationLoss" if distilling else "LENSGradeLoss" if auxiliary else "CrossEntropyLoss"
        )
        if specialist:
            expected_loss = "DR01SpecialistLoss"
        if (
            tuple(metadata["classes"]) != GRADES
            or metadata["target"] != "level"
            or metadata["loss"] != expected_loss
            or metadata["amp_dtype"] not in amp_modes
            or (lens and metadata["pretrained_weights"] is not None)
            or metadata["binary_threshold"] != EVALUATION_THRESHOLD
            or any(training[key] != getattr(preset, key) for key in
                   ("model_name", "training_mode", "image_size"))
            or training["preprocessing"] not in PREPROCESSING_FUNCTIONS
        ):
            raise ValueError("Five-class architecture, loss or preprocessing does not match the run variant.")
        if not lens:
            training["backbone_last_stage_learning_rate"] = training.pop("backbone_learning_rate")
    elif (
        metadata["loss"] != "BCEWithLogitsLoss"
        or metadata["evaluation"]["threshold"] != EVALUATION_THRESHOLD
        or (metadata["training"]["model_name"] == "efficientnet_b3"
            and metadata["training"]["training_mode"] == "full_finetune"
            and metadata["evaluation"].get("forward_dtype") != "float32")
    ):
        raise ValueError("Unexpected binary loss, threshold or evaluation precision.")
    config = TrainingConfig(**training)
    manifest = metadata["data"]["split_manifest"]
    if not isinstance(manifest, str) or Path(manifest).name != manifest:
        raise ValueError("The split manifest must be a file in the run directory.")
    expected_hash = metadata["data"].get("split_sha256")
    if five_class and expected_hash is None:
        raise ValueError("The five-class run must record its split checksum.")
    if expected_hash is None:
        # Older binary metadata did not record a hash and used the full original split.
        expected_hash = REFERENCE_SPLIT_SHA256
    manifest_path = output_dir / manifest
    if new_generation and split == "val":
        labels_df, split_hash = read_dataset("clean_dataset", development_only=True)
        if metadata["data"]["dataset"] != "clean_dataset" or expected_hash != split_hash:
            raise ValueError("The saved validation split no longer matches clean_dataset.")
    else:
        labels_df, split_hash = read_run_split(experiment, metadata["data"], manifest_path, expected_hash)
    if five_class and experiment not in LEGACY_SPLITS and "dataset" not in metadata["data"] and split_hash != REFERENCE_SPLIT_SHA256:
        raise ValueError("Historical five-class run requires its original split")
    raw_labels_path = images_dir.parent / "trainLabels.csv"
    if "labels_sha256" in metadata["data"] and sha256_file(raw_labels_path) != metadata["data"]["labels_sha256"]:
        raise ValueError("Original EyePACS label file checksum mismatch.")
    if not (new_generation and split == "val"):
        original_labels = pd.read_csv(raw_labels_path).set_index("image")["level"]
        if not original_labels.index.is_unique or not labels_df["image"].map(original_labels).eq(labels_df["level"]).all():
            raise ValueError("Dataset labels differ from the run manifest.")
    prepared = prepared_image_directory(config)
    directory, pattern = (prepared, "*.png") if prepared else (images_dir, "*.jpeg")
    available = {path.stem for path in directory.glob(pattern)}
    missing = set(labels_df.loc[labels_df["split"].eq(split), "image"]) - available
    if missing:
        raise FileNotFoundError(f"{len(missing)} {split} images are missing from {directory}.")
    filename = "best_val_ce_model.pt" if use_best_val_ce else "best_macro_f1_model.pt" if use_best_macro_f1 else "best_model.pt"
    if use_best_tuned_f2:
        filename = "best_tuned_f2_model.pt"
    if specialist_checkpoint is not None:
        filename = {"f2": "best_tuned_f2_model.pt", "dr01_bce": "best_dr01_bce_model.pt",
                    "recommended": "recommended_model.pt"}[specialist_checkpoint]
    checkpoint_path = output_dir / filename
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    history = pd.read_csv(output_dir / "history.csv", float_precision="round_trip")
    verify_checkpoint(checkpoint, metadata, config, history, split_hash, five_class,
                      use_best_val_ce=use_best_val_ce, use_best_macro_f1=use_best_macro_f1,
                      use_best_tuned_f2=use_best_tuned_f2,
                      specialist_checkpoint=specialist_checkpoint)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if (config.require_bf16 or (not lens and (five_class or config.model_name == "convnext_tiny"))) and (
        device.type != "cuda" or not torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        raise RuntimeError("The saved experiment requires native CUDA BF16.")
    torch.backends.cudnn.benchmark = device.type == "cuda" and not (dual or specialist or new_generation)
    if five_class:
        model = create_grade_model(pretrained=False, dropout=config.classifier_dropout,
                                   model_name=config.model_name, config=config)
    else:
        model = configure_training_mode(
            create_model(config.model_name, pretrained=False, dropout=config.classifier_dropout), config
        )
    if five_class or recovered:
        # Strict loading also checks the actual checkpoint head and tensor shapes.
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(device)
    if dual or new_generation:
        model.to(memory_format=torch.channels_last)
    if specialist:
        model.detail_encoder.to(memory_format=torch.channels_last)
    print(f"Evaluating {output_dir.name}, epoch {checkpoint['epoch']} on {device}", flush=True)
    if recovered:
        val_loader = create_dataloader(labels_df, "val", config, images_dir)
        _, val = evaluate(model, val_loader, nn.BCEWithLogitsLoss(), device)
        recorded = history.loc[history["epoch"].eq(checkpoint["epoch"])].iloc[0]
        # Older CUDA runs computed sigmoid in FP16. Allow the resulting ranking ties.
        if not np.isfinite(val["roc_auc"]) or abs(val["roc_auc"] - recorded["val_roc_auc"]) > 0.001:
            raise ValueError("Validation replay did not corroborate the recovered run configuration.")
        print(f"Recovered validation ROC-AUC: {val['roc_auc']:.6f}", flush=True)

    loader = create_dataloader(labels_df, split, config, images_dir, include_names=save_attention, use_grade_labels=five_class)
    info = {
        "sample_count": int(labels_df["split"].eq(split).sum()),
        "split_sha256": split_hash,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "parameters": count_parameters(model)[0],
        "device": str(device),
        "checkpoint_epoch": checkpoint["epoch"],
        "run_id": metadata.get("run_id") or output_dir.name,
    }
    if five_class:
        saved_amp = metadata["amp_dtype"]
        amp_dtype = {"float32": None, "float16": torch.float16, "bfloat16": grade_amp_dtype(device)}[saved_amp]
        validation = checkpoint["metrics"]
        threshold_keys = {target: f"val_dr01_threshold_at_specificity_{target}" for target in SPECIFICITIES}
        if split == "test" and not any(key in validation for key in threshold_keys.values()):
            # Historical runs predate threshold storage. Replay validation when its inputs are available.
            if set(labels_df.loc[labels_df["split"].eq("val"), "image"]) <= available:
                val_loader = create_dataloader(labels_df, "val", config, images_dir, use_grade_labels=True)
                validation = evaluate_grades(model, val_loader, device, amp_dtype=amp_dtype)
        thresholds = {target: validation[key] for target, key in threshold_keys.items() if validation.get(key) is not None}
        tuned = new_generation or config.checkpoint_monitor in (F2_MONITOR, DR01_AUC_MONITOR)
        decision_threshold = checkpoint["binary_decision_threshold"] if tuned and split == "test" else None
        scores = evaluate_grades(model, loader, device, split=split, amp_dtype=amp_dtype,
                                 validation_thresholds=thresholds, decision_threshold=decision_threshold,
                                 min_specificity=config.min_specificity if tuned and split == "val" else None,
                                 branch_validation=validation,
                                 attention_output=output_dir / f"{split}_attention{suffix}.npz" if save_attention else None)
        if not all(value is None or np.isfinite(value) for value in scores.values()):
            raise FloatingPointError("Non-finite five-class test metrics.")
        print_metrics(f"{split} binary", scores[f"{split}_binary_bce"], {
            key.removeprefix(f"{split}_binary_"): value
            for key, value in scores.items() if key.startswith(f"{split}_binary_")
        })
        print(f"{split} five-class CE: {scores[f'{split}_5class_ce']:.4f} | "
              f"accuracy: {scores[f'{split}_5class_accuracy']:.4f} | "
              f"macro F1: {scores[f'{split}_5class_macro_f1']:.4f}", flush=True)
        if decision_threshold is not None:
            print(f"Test at saved threshold {decision_threshold:.8f} | F2: {scores['test_binary_tuned_f2']:.4f} | "
                  f"Recall: {scores['test_binary_tuned_recall']:.4f} | "
                  f"Specificity: {scores['test_binary_tuned_specificity']:.4f}", flush=True)
        pd.DataFrame([{**info, **scores}]).to_csv(output_dir / result_filename, index=False, mode="x")
    else:
        evaluate_checkpoint(model, loader, device, output_dir, metadata.get("run_id"),
                            checkpoint=checkpoint, result_info=info)
