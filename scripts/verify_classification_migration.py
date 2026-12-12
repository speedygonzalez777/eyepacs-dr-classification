"""Check relocated checkpoint bytes, strict state loading, and synthetic inference."""

import csv
import json
from pathlib import Path
from shutil import copytree
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from torch import nn

from migrate_classification_results import ROOT, MAP, REPORT, digest
from src.classification.architectures import create_model
from src.classification.detail_dr01 import DETAIL_EXPERIMENTS, LensDetailFinetune, load_detail_dr01
from src.classification.detail_multitask import DETAIL_MULTITASK_1024, LensDetailMultitask
from src.classification.detail_multitask_data import load_selected_hierarchy
from src.classification.lens_dr01_hierarchy import HIERARCHY_PRESETS, load_lens_dr01_hierarchy
from src.classification.lens_net import LENSNet
from src.classification.result_paths import resolve_result_path
from src.classification.train_convnext_tiny_5class import create_grade_model, warmup_cosine
from src.classification.training import create_optimizer
from src.classification.training_config import TrainingConfig


def grade_model(config):
    return create_grade_model(False, config.classifier_dropout, config.model_name, config=config)


def finite(tensor, shape):
    assert tuple(tensor.shape) == shape and torch.isfinite(tensor).all()


def check_resume(config, model, state, history):
    checkpoint = state["checkpoint"]
    assert list(history.epoch) == list(range(1, checkpoint["epoch"] + 1))
    pd.testing.assert_frame_equal(history, pd.DataFrame(state["history"]), check_dtype=False, check_exact=True)
    optim = create_optimizer(model, config)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda epoch: warmup_cosine(epoch, config.warmup_epochs, config.num_epochs)
    )
    optim.load_state_dict(checkpoint["optimizer_state_dict"])
    schedule.load_state_dict(checkpoint["scheduler_state_dict"])
    assert schedule.last_epoch == checkpoint["epoch"]
    assert optim.param_groups[0]["lr"] == schedule.get_last_lr()[0]
    assert schedule.get_last_lr()[0] == config.learning_rate * warmup_cosine(
        checkpoint["epoch"], config.warmup_epochs, config.num_epochs
    )
    assert list(state["rng"]) == ["python", "numpy", "torch", "cuda"]
    assert set(int(slot["step"]) for slot in optim.state.values()) == {checkpoint["epoch"] * 665}
    return {
        "epoch": checkpoint["epoch"], "scheduler_last_epoch": schedule.last_epoch,
        "next_lr": schedule.get_last_lr()[0], "adamw_steps": checkpoint["epoch"] * 665,
        "stale_epochs": state["early_stopping"]["stale_epochs"],
        "loader_rng": bool(state.get("loader_rng")), "completed": state["early_stopping"]["stale_epochs"]
        >= config.early_stopping_patience,
    }


def verify_one(path, device):
    outer = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    state = outer.get("checkpoint", outer)
    model_name = state.get("model_name")
    image = torch.zeros((1, 3, 512, 512), device=device)
    resume = None
    if "classifier_state_dict" in state:
        model = nn.Linear(state["hidden_size"], 1).to(device)
        model.load_state_dict(state["classifier_state_dict"], strict=True)
        finite(model(torch.zeros((1, state["hidden_size"]), device=device)), (1, 1))
        return "frozen DINOv3 linear head", state["epoch"], None
    if "transfer_learning" in path.parts and path.parent.name == "legacy":
        name = model_name or path.parent.parent.parent.name
        model = create_model(name, pretrained=False)
        if "classifier.2.1.weight" in state["model_state_dict"]:
            model.classifier[2] = nn.Sequential(nn.Dropout(), model.classifier[2])
        model.load_state_dict(state["model_state_dict"], strict=True, assign=True)
        finite(model.eval().to(device)(image), (1, 1))
        return "legacy ImageNet binary", state["epoch"], None
    if model_name in HIERARCHY_PRESETS:
        model = load_lens_dr01_hierarchy(path, device)
        size = model.detail_image_size
        detail = torch.zeros((1, 3, size, size), device=device)
        finite(model.global_branch(image), (1, 5))
        finite(model.detail_branch(detail), (1, 5 if state["original_detail"] else 1))
        finite(model(image, detail), (1,))
        return "routed bundle", None, None
    if model_name == "lens_dual_tiny_dr01_fusion":
        weights = state["state_dict"].copy()
        coefficient = weights.pop("weights").cpu().numpy()
        np.testing.assert_allclose(coefficient, state["coefficients"], atol=1e-7)
        branches = nn.ModuleDict({"global_branch": LENSNet("lens_tiny", **state["global_architecture"]),
                                  "detail_branch": LensDetailFinetune(state["local_dropout"])}).eval().to(device)
        branches.load_state_dict(weights, strict=True)
        global_logits = branches["global_branch"](image)
        local = branches["detail_branch"](torch.zeros((1, 3, 768, 768), device=device))
        margin = coefficient[0] * (global_logits[:, 1] - global_logits[:, 0]) + coefficient[1] * local[:, 0] + coefficient[2]
        finite(margin.sigmoid(), (1,))
        return "archival fusion branches and soft score", None, None
    if "identity" in state and "best_state" in state:
        branch = state["identity"]["branch"]
        model = LensDetailMultitask() if branch == "detail" else LENSNet("lens_tiny")
        for label in ("model", "best_state"):
            model.load_state_dict(state[label], strict=True)
        model = model.eval().to(device)
        if branch == "detail":
            result = model.forward_heads(torch.zeros((1, 3, 1024, 1024), device=device))
            for value in result:
                finite(value, (1,))
        else:
            finite(model(image), (1, 5))
        frame = pd.read_csv(path.with_name("history.csv"), float_precision="round_trip")
        assert list(frame.epoch) == list(range(1, len(state["history"]) + 1))
        assert state["scheduler"]["last_epoch"] == len(frame)
        return f"OOF {branch}, last and best state", len(frame), None
    if model_name in DETAIL_EXPERIMENTS:
        model, _ = load_detail_dr01(path, device)
        size = state.get("image_size", 768)
        finite(model(torch.zeros((1, 3, size, size), device=device)), (1, 1))
        return "binary detail", state["epoch"], None
    if model_name == DETAIL_MULTITASK_1024:
        model = LensDetailMultitask(state["classifier_dropout"], severity_kind=state["severity_kind"])
        model.load_state_dict(state["model_state_dict"], strict=True)
        detail = torch.zeros((1, 3, state["image_size"], state["image_size"]), device=device)
        for value in model.to(device).eval().forward_heads(detail):
            finite(value, (1,))
        return "multitask detail", state["epoch"], None
    metadata = json.loads(path.with_name("config.json").read_bytes())
    config = TrainingConfig(**metadata["training"])
    model = grade_model(config)
    model.load_state_dict(state["model_state_dict"], strict=True)
    if state is not outer:
        history = pd.read_csv(path.with_name("history.csv"), float_precision="round_trip")
        resume = check_resume(config, model, outer, history)
    inputs = (image,)
    if config.lens_detail_size is not None:
        size = config.lens_detail_size
        inputs += (torch.zeros((1, 3, size, size), device=device),)
    finite(model.to(device).eval()(*inputs), (1, 5))
    return "five-grade", state["epoch"], resume


def main():
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoints, states = [], {}
    with (REPORT / "sha256.csv").open(newline="", encoding="utf-8") as stream, torch.inference_mode():
        for row in csv.DictReader(stream):
            destination = ROOT / row["new"]
            assert row["sha256_before"] == row["sha256_after"] == digest(destination)
            assert resolve_result_path(row["old"]) == destination
            kind, epoch, resume = verify_one(destination, device)
            checkpoints.append({"path": row["new"], "kind": kind, "epoch": epoch, "strict_and_finite": True})
            if resume:
                states[row["new"]] = resume
            print(f"{kind}: {row['new']}", flush=True)
        for directory in json.loads(MAP.read_text(encoding="utf-8")).values():
            path = ROOT / directory
            if "lens_detail_dr01_multitask_1024" in path.parts:
                model = load_selected_hierarchy(path, device)
                routing = model(torch.zeros((1, 3, 512, 512), device=device),
                                torch.zeros((1, 3, 1024, 1024), device=device))
                finite(routing, (1,))
    completed = []
    with TemporaryDirectory(dir=ROOT / "runs", prefix="verify-resume-") as work:
        for path, state in states.items():
            if not state["completed"]:
                continue
            original = (ROOT / path).parent
            clone = Path(work) / original.name
            copytree(original, clone, ignore=lambda _path, names: set(names) & {"segments", "tensorboard"})
            result = subprocess.run(
                [sys.executable, "-B", "scripts/train_transfer_learning.py", "--resume", str(clone)],
                capture_output=True, text=True, cwd=ROOT, check=True,
            )
            assert result.stdout.strip().endswith("Training completed."), result.stdout
            assert "Epoch " not in result.stdout
            assert digest(clone / "last_checkpoint.pt") == digest(original / "last_checkpoint.pt")
            completed.append(path)
    (REPORT / "verification.json").write_text(json.dumps({
        "verified_checkpoints": checkpoints, "resume_states": states, "cli_completed_without_training": completed,
        "selected_multitask_hierarchy_inference": True, "inference_device": str(device),
    }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
