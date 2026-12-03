import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
from torchvision.models import convnext_tiny
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset import EyePACSDataset  # noqa: E402
from src.transfer_learning_model import (  # noqa: E402
    configure_convnext_classifier_dropout,
    create_convnext_base_binary_model,
    create_convnext_large_binary_model,
    create_convnext_tiny_binary_model,
    create_efficientnet_b3_binary_model,
    create_swin_v2_tiny_binary_model,
)

GRADES = (0, 1, 2, 3, 4)
GRADE_NAMES = {
    0: "No DR",
    1: "Mild DR",
    2: "Moderate DR",
    3: "Severe non-proliferative DR",
    4: "Proliferative DR",
}


def binary_errors_by_grade(
    true_grades: np.ndarray,
    binary_predictions: np.ndarray,
) -> pd.DataFrame:
    true_grades = np.asarray(true_grades)
    binary_predictions = np.asarray(binary_predictions)
    if true_grades.ndim != 1 or binary_predictions.shape != true_grades.shape:
        raise ValueError("Grades and binary predictions must be one-dimensional arrays of equal size.")
    if not np.isin(true_grades, GRADES).all():
        raise ValueError("EyePACS grades must be integers from 0 to 4.")
    if not np.isin(binary_predictions, (0, 1)).all():
        raise ValueError("Binary predictions must contain only 0 and 1.")
    true_grades = true_grades.astype(np.int64)
    binary_predictions = binary_predictions.astype(np.int64)

    rows = []
    for grade in GRADES:
        selected = true_grades == grade
        samples = int(selected.sum())
        errors = int((binary_predictions[selected] != (grade > 0)).sum())
        rows.append({
            "eyepacs_grade": grade,
            "grade_name": GRADE_NAMES[grade],
            "samples": samples,
            "binary_errors": errors,
            "error_rate": errors / samples if samples else np.nan,
            "false_positives": errors if grade == 0 else 0,
            "false_negatives": errors if grade > 0 else 0,
        })
    return pd.DataFrame(rows)


def grade_class_metrics(
    true_grades: np.ndarray,
    predicted_grades: np.ndarray,
) -> tuple[np.ndarray, pd.DataFrame]:
    true_grades = np.asarray(true_grades)
    predicted_grades = np.asarray(predicted_grades)
    if true_grades.ndim != 1 or predicted_grades.shape != true_grades.shape:
        raise ValueError("True and predicted grades must be one-dimensional arrays of equal size.")
    if not np.isin(true_grades, GRADES).all() or not np.isin(predicted_grades, GRADES).all():
        raise ValueError("True and predicted grades must be integers from 0 to 4.")
    true_grades = true_grades.astype(np.int64)
    predicted_grades = predicted_grades.astype(np.int64)

    matrix = confusion_matrix(true_grades, predicted_grades, labels=GRADES)
    rows = []
    for index, grade in enumerate(GRADES):
        support = int(matrix[index].sum())
        predicted_count = int(matrix[:, index].sum())
        correct = int(matrix[index, index])
        precision = correct / predicted_count if predicted_count else 0.0
        recall = correct / support if support else np.nan
        rows.append({
            "eyepacs_grade": grade,
            "grade_name": GRADE_NAMES[grade],
            "support": support,
            "correct": correct,
            "errors": support - correct,
            "error_rate": 1.0 - recall if support else np.nan,
            "precision": precision,
            "recall": recall,
        })
    return matrix, pd.DataFrame(rows)


def create_run_model(metadata: dict) -> tuple[nn.Module, bool]:
    training = metadata.get("training", {})
    if metadata.get("classes") == list(GRADES):
        model = convnext_tiny(weights=None)
        head = model.classifier[2]
        model.classifier[2] = nn.Sequential(
            nn.Dropout(p=training["classifier_dropout"]),
            nn.Linear(head.in_features, len(GRADES)),
        )
        return model, True

    factories = {
        "convnext_large": create_convnext_large_binary_model,
        "convnext_base": create_convnext_base_binary_model,
        "convnext_tiny": create_convnext_tiny_binary_model,
        "efficientnet_b3": create_efficientnet_b3_binary_model,
        "swin_v2_tiny": create_swin_v2_tiny_binary_model,
    }
    model_name = training["model_name"]
    if model_name not in factories:
        raise ValueError(f"Unsupported model in run configuration: {model_name}")
    model = factories[model_name](pretrained=False)
    dropout = training.get("classifier_dropout")
    if model_name.startswith("convnext_") and dropout is not None:
        configure_convnext_classifier_dropout(model, dropout=float(dropout))
    elif model_name == "efficientnet_b3" and dropout is not None:
        model.classifier[0].p = float(dropout)
    return model, False


def resolve_path(path: str | Path, project_root: Path) -> Path:
    resolved = Path(path)
    return resolved if resolved.is_absolute() else project_root / resolved


def run_analysis(
    run_dir: Path,
    split: str,
    images_dir_override: Path | None = None,
    output_dir_override: Path | None = None,
    device_name: str = "auto",
) -> Path:
    config_path = run_dir / "config.json"
    checkpoint_path = run_dir / "best_model.pt"
    if not config_path.is_file():
        raise FileNotFoundError(f"Run configuration not found: {config_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Best checkpoint not found: {checkpoint_path}")

    metadata = json.loads(config_path.read_text(encoding="utf-8"))
    data_config = metadata.get("data", {})
    split_manifest = run_dir / data_config.get("split_manifest", "split.csv")
    if not split_manifest.is_file():
        raise FileNotFoundError(f"Saved split manifest not found: {split_manifest}")
    labels = pd.read_csv(split_manifest, dtype={"patient_id": str})
    required = {"image", "level", "split"}
    missing = required.difference(labels.columns)
    if missing:
        raise ValueError(f"Split manifest is missing required columns: {', '.join(sorted(missing))}")
    selected = labels.loc[labels["split"] == split].copy()
    if selected.empty:
        raise ValueError(f"The saved split contains no {split!r} samples.")
    if not selected["level"].isin(GRADES).all():
        raise ValueError("The selected split contains an invalid EyePACS grade.")

    images_dir = images_dir_override or resolve_path(data_config["images_dir"], PROJECT_ROOT)
    if not images_dir.is_dir():
        raise FileNotFoundError(
            f"Images directory not found: {images_dir}. Supply --images-dir to override the path saved in config.json."
        )
    training = metadata["training"]
    dataset = EyePACSDataset(
        labels_df=selected,
        images_dir=images_dir,
        preprocessing=training["preprocessing"],
        image_size=int(training["image_size"]),
        include_names=True,
        use_grade_labels=True,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(training.get("batch_size", 16)),
        shuffle=False,
        num_workers=int(training.get("num_workers", 0)),
        pin_memory=torch.cuda.is_available(),
    )

    model, five_class = create_run_model(metadata)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    checkpoint_run_id = checkpoint.get("run_id")
    if checkpoint_run_id and metadata.get("run_id") and checkpoint_run_id != metadata["run_id"]:
        raise ValueError("The checkpoint's run ID does not match config.json.")
    model.load_state_dict(checkpoint["model_state_dict"])

    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    device = torch.device(device_name)
    model.to(device).eval()
    full_efficientnet = (
        training.get("model_name"),
        training.get("training_mode"),
    ) == ("efficientnet_b3", "full_finetune")
    amp_enabled = device.type == "cuda" and not full_efficientnet
    amp_dtype = torch.bfloat16 if training.get("model_name") == "convnext_tiny" else None

    evaluation_config = metadata.get("evaluation", {})
    threshold = float(metadata.get(
        "binary_threshold",
        evaluation_config.get("threshold", 0.5),
    ))
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"Binary threshold must be between 0 and 1, got {threshold}.")
    output_dir = output_dir_override or run_dir / f"error_analysis_{split}"
    if output_dir.exists():
        raise FileExistsError(f"Analysis output directory already exists: {output_dir}")

    all_grades = []
    all_binary_probabilities = []
    all_binary_predictions = []
    all_image_names = []
    all_grade_predictions = []
    with torch.inference_mode():
        for images, grades, image_names in loader:
            with torch.autocast(device_type=device.type, enabled=amp_enabled, dtype=amp_dtype):
                logits = model(images.to(device, non_blocking=True))
            logits = logits.float()
            grades_np = grades.numpy().astype(np.int64)
            if five_class:
                probabilities = logits.softmax(dim=1)
                grade_predictions = logits.argmax(dim=1).cpu().numpy()
                binary_probabilities = probabilities[:, 1:].sum(dim=1).cpu().numpy()
                all_grade_predictions.append(grade_predictions)
            else:
                binary_probabilities = torch.sigmoid(logits.reshape(-1)).cpu().numpy()
            binary_predictions = (binary_probabilities >= threshold).astype(np.int64)
            all_grades.append(grades_np)
            all_binary_probabilities.append(binary_probabilities)
            all_binary_predictions.append(binary_predictions)
            all_image_names.extend(image_names)

    true_grades = np.concatenate(all_grades)
    binary_probabilities = np.concatenate(all_binary_probabilities)
    binary_predictions = np.concatenate(all_binary_predictions)
    true_binary = (true_grades > 0).astype(np.int64)
    binary_errors = binary_errors_by_grade(true_grades, binary_predictions)
    binary_matrix = confusion_matrix(true_binary, binary_predictions, labels=(0, 1))

    output_dir.mkdir(parents=True)

    binary_errors.to_csv(output_dir / "binary_errors_by_grade.csv", index=False)
    pd.DataFrame(
        binary_matrix,
        index=("true_healthy", "true_dr"),
        columns=("predicted_healthy", "predicted_dr"),
    ).to_csv(output_dir / "binary_confusion_matrix.csv", index_label="true_label")

    error_mask = binary_predictions != true_binary
    sample_data = {
        "image": all_image_names,
        "true_grade": true_grades,
        "true_binary": true_binary,
        "predicted_binary": binary_predictions,
        "binary_probability": binary_probabilities,
        "binary_error": error_mask,
    }
    if five_class:
        grade_predictions = np.concatenate(all_grade_predictions)
        grade_matrix, class_metrics = grade_class_metrics(true_grades, grade_predictions)
        class_metrics.to_csv(output_dir / "grade_class_metrics.csv", index=False)
        pd.DataFrame(
            grade_matrix,
            index=GRADES,
            columns=GRADES,
        ).to_csv(output_dir / "grade_confusion_matrix.csv", index_label="true_grade")
        sample_data["grade_error"] = grade_predictions != true_grades
        sample_data["predicted_grade"] = grade_predictions
        error_mask |= grade_predictions != true_grades
    pd.DataFrame(sample_data).loc[error_mask].to_csv(
        output_dir / "misclassified_samples.csv",
        index=False,
    )

    error_count = int((binary_predictions != true_binary).sum())
    summary = {
        "run_id": metadata.get("run_id", run_dir.name),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "split": split,
        "model_type": "five_class" if five_class else "binary",
        "samples": int(len(true_grades)),
        "binary_threshold": threshold,
        "binary_errors": error_count,
        "binary_error_rate": error_count / len(true_grades),
        "binary_confusion_matrix": {
            "true_healthy_predicted_healthy": int(binary_matrix[0, 0]),
            "true_healthy_predicted_dr": int(binary_matrix[0, 1]),
            "true_dr_predicted_healthy": int(binary_matrix[1, 0]),
            "true_dr_predicted_dr": int(binary_matrix[1, 1]),
        },
        "binary_errors_by_grade": binary_errors.astype(object)
        .where(pd.notna(binary_errors), None)
        .to_dict(orient="records"),
    }
    if five_class:
        summary["grade_metrics"] = class_metrics.astype(object).where(
            pd.notna(class_metrics), None
        ).to_dict(orient="records")
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print(f"Analyzed {len(true_grades)} {split} samples; binary error rate: {error_count / len(true_grades):.4f}")
    print("Binary mistakes by true EyePACS grade (sorted by error rate):")
    ranked = binary_errors.sort_values(["error_rate", "binary_errors"], ascending=False, na_position="last")
    for row in ranked.itertuples(index=False):
        print(
            f"  grade {row.eyepacs_grade} ({row.grade_name}): {row.binary_errors}/{row.samples} "
            f"({row.error_rate:.2%})"
        )
    if five_class:
        print("Five-class confusion matrix and per-grade metrics were also saved.")
    print("Analysis saved to:", output_dir)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze binary classification errors by original EyePACS grade."
    )
    parser.add_argument("run_dir", type=Path, help="Run directory containing config.json and best_model.pt.")
    parser.add_argument("--split", choices=("test", "val"), default="test")
    parser.add_argument("--images-dir", type=Path, help="Override the image directory saved in config.json.")
    parser.add_argument("--output-dir", type=Path, help="Override the new analysis output directory.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    run_analysis(
        args.run_dir,
        args.split,
        images_dir_override=args.images_dir,
        output_dir_override=args.output_dir,
        device_name=args.device,
    )


if __name__ == "__main__":
    main()
