"""Measure spatial scale use on validation with a saved V3-A checkpoint."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.classification.evaluation import read_dataset, sha256_file
from src.classification.lens_net_v3a import LENS_V3A, generation_architecture
from src.classification.lens_v3a_diagnostics import ScaleDiagnostics
from src.classification.train_convnext_tiny_5class import create_grade_model, grade_amp_dtype, load_distillation_teacher
from src.classification.training import create_dataloader
from src.classification.training_config import TrainingConfig


def diagnose(path, batch_size, per_grade, uniform, gradients):
    metadata = json.loads((path.parent / "config.json").read_text(encoding="utf-8"))
    config = replace(TrainingConfig(**metadata["training"]), batch_size=batch_size)
    if config.model_name != LENS_V3A or metadata["architecture"] != generation_architecture(LENS_V3A):
        raise ValueError("The run configuration must describe LensNet V3-A.")
    checkpoint = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    checkpoint = checkpoint.get("checkpoint", checkpoint)
    for field in ("experiment", "run_id", "architecture", "distillation_teacher"):
        if checkpoint[field] != metadata[field]:
            raise ValueError(f"Checkpoint disagrees with the run configuration on {field}.")
    rows, digest = read_dataset("clean_dataset", development_only=True)
    if digest != metadata["data"]["split_sha256"] or digest != checkpoint["split_sha256"]:
        raise ValueError("Checkpoint does not match the clean_dataset manifest.")
    rows = rows.loc[rows.split.eq("val")]
    if per_grade:
        rows = rows.groupby("level", group_keys=False).sample(n=per_grade, random_state=42).sort_index()
    loader = create_dataloader(rows, "val", config, use_grade_labels=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = grade_amp_dtype(device) if device.type == "cuda" else torch.float32
    model = create_grade_model(False, model_name=config.model_name, config=config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval().to(device=device, memory_format=torch.channels_last)
    model.set_uniform_scales(uniform)
    if gradients:
        criterion, teacher = load_distillation_teacher(config, "clean_dataset", digest, device)
        if teacher != metadata["distillation_teacher"]:
            raise ValueError("Teacher provenance differs from the saved run.")
    with ScaleDiagnostics(model, gradients=gradients) as audit:
        for images, labels in loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            audit.start_batch(labels)
            with torch.set_grad_enabled(gradients), torch.autocast(device.type, amp_dtype, enabled=device.type == "cuda"):
                logits = model(images)
                if gradients:
                    loss, *_ = criterion(logits, labels, criterion.teacher_logits(images))
            if gradients:
                loss.backward()
                audit.collect_parameter_gradients()
                model.zero_grad(set_to_none=True)
    return {"run_id": metadata["run_id"], "epoch": checkpoint["epoch"], "checkpoint_sha256": sha256_file(path),
            "manifest_sha256": digest, "split": "val", "samples_per_grade_limit": per_grade,
            "batch_size": batch_size, "dtype": str(amp_dtype), "uniform": uniform,
            "gradient_loss": "saved KD objective in eval mode" if gradients else None, **audit.report()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--per-grade", type=int)
    parser.add_argument("--uniform", action="store_true")
    parser.add_argument("--gradients", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 16 or (args.per_grade is not None and args.per_grade < 1):
        parser.error("--batch-size must be in [1, 16] and --per-grade must be positive.")
    torch.set_num_threads(1)
    result = diagnose(args.checkpoint.resolve(), args.batch_size, args.per_grade, args.uniform, args.gradients)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
