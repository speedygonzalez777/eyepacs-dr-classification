"""Verify LensNet generation KD on a small subset, including interrupted snapshot publication."""

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
from unittest.mock import patch

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.classification import grade_resume, train_convnext_tiny_5class as training, train_transfer_learning
from src.classification.evaluation import read_dataset, verify_checkpoint
from src.classification.presets import FIVE_CLASS_CONFIGS, LENS_GENERATION_KD_EXPERIMENTS, LENS_V2_KD_EXPERIMENT


def small_roster():
    rows, digest = read_dataset("clean_dataset", development_only=True)
    train = rows.loc[rows.split.eq("train")]
    subset = train.groupby("level").sample(n=7, random_state=42)
    train = pd.concat([subset, train.drop(subset.index).sample(n=2, random_state=42)])
    validation = rows.loc[rows.split.eq("val")].groupby("level").sample(n=5, random_state=42)
    return pd.concat([train, validation]), digest


def run(output, experiment=LENS_V2_KD_EXPERIMENT):
    rows, digest = small_roster()
    config = replace(FIVE_CLASS_CONFIGS[experiment], num_epochs=2)
    teachers = []
    calls = []
    load_teacher = training.load_distillation_teacher

    def teacher_forward(teacher, _args):
        assert not torch.is_grad_enabled() and torch.is_autocast_enabled("cuda")
        assert torch.get_autocast_dtype("cuda") == torch.bfloat16
        assert not any(module.training for module in teacher.modules())
        calls.append(True)

    def track_teacher(*args):
        criterion, provenance = load_teacher(*args)
        criterion.teacher.register_forward_pre_hook(teacher_forward)
        teachers.append(criterion.teacher)
        return criterion, provenance

    with (patch.object(training, "read_dataset", return_value=(rows, digest)),
          patch.object(training, "load_distillation_teacher", side_effect=track_teacher),
          patch.object(training, "LENS_V2_KD_SNAPSHOT_EPOCHS", (1, 2))):
        with patch.object(grade_resume, "publish_snapshot", side_effect=InterruptedError("smoke interrupt")):
            try:
                train_transfer_learning.run_named_five_class(output, experiment, "clean_dataset", config=config)
            except InterruptedError as error:
                if str(error) != "smoke interrupt":
                    raise
        assert grade_resume.load_committed_epoch(output)["checkpoint"]["epoch"] == 1
        assert not (output / "epoch_01.pt").exists()
        with patch("sys.argv", ["train_transfer_learning.py", "--resume", str(output)]):
            train_transfer_learning.main()

    history = pd.read_csv(output / "history.csv", float_precision="round_trip")
    metadata, state, _ = grade_resume.load_run(output)
    assert history.epoch.tolist() == [1, 2]
    assert metadata["amp_dtype"] == "bfloat16" and metadata["method"]["category"] == "knowledge_distillation"
    assert metadata["checkpoint_monitor"] == "val_5class_macro_f1"
    assert history.train_5class_ce.equals(history.train_ce_loss)
    for row in history.itertuples():
        assert math.isclose(row.train_total_loss, .5 * (row.train_ce_loss + row.train_kd_loss), abs_tol=1e-6)
    assert state["checkpoint"]["scheduler_state_dict"]["last_epoch"] == 2
    optimizer = state["checkpoint"]["optimizer_state_dict"]
    assert {int(slot["step"]) for slot in optimizer["state"].values()} == {4}
    batches = math.ceil(37 / config.batch_size)
    assert len(calls) == 2 * batches
    assert all(not parameter.requires_grad and parameter.grad is None for teacher in teachers
               for parameter in teacher.parameters())

    student = training.create_grade_model(False, model_name=config.model_name, config=config).eval()
    selections = {
        "best_model.pt": {},
        "best_macro_f1_model.pt": {"use_best_macro_f1": True},
        "best_val_ce_model.pt": {"use_best_val_ce": True},
        "best_tuned_f2_model.pt": {"use_best_tuned_f2": True},
    }
    for filename, selector in selections.items():
        checkpoint = torch.load(output / filename, map_location="cpu", weights_only=True, mmap=True)
        verify_checkpoint(checkpoint, metadata, config, history, digest, True, **selector)
        student.load_state_dict(checkpoint["model_state_dict"], strict=True)
    for epoch in (1, 2):
        snapshot = torch.load(output / f"epoch_{epoch:02d}.pt", map_location="cpu", weights_only=True)
        assert snapshot["epoch"] == epoch and snapshot["distillation_teacher"] == metadata["distillation_teacher"]
        assert "optimizer_state_dict" not in snapshot
        student.load_state_dict(snapshot["model_state_dict"], strict=True)
    with torch.inference_mode():
        assert student.forward_embedding(torch.zeros(1, 3, 512, 512)).shape == (1, 192)
    result = {"epochs": history.epoch.tolist(), "train_images": 37, "validation_images": 25,
              "optimizer_updates": 4, "physical_batches": len(calls), "batch_size": config.batch_size,
              "teacher": metadata["distillation_teacher"], "amp_dtype": metadata["amp_dtype"],
              "verified_selectors": list(selections),
              "repaired_snapshot": "epoch_01.pt", "strict_snapshots": ["epoch_01.pt", "epoch_02.pt"]}
    (output / "smoke_verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{experiment} smoke and resume verification passed.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--experiment", choices=LENS_GENERATION_KD_EXPERIMENTS, default=LENS_V2_KD_EXPERIMENT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    run(args.output.resolve(), args.experiment)
