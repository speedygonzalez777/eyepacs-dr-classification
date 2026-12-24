"""Exercise the training entry points against complete console blocks on CPU."""
from dataclasses import replace
from functools import partial
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.classification import (
    augmentation_ablation,
    detail_spatial, probe_detail_severity, train_convnext_tiny_5class as grades, train_detail_dr01 as detail,
    train_detail_joint as joint, train_detail_lesions as lesions, train_detail_multitask as multitask,
    train_detail_repool as repool, train_dinov3_linear_probe as dino, train_lens_dr2plus as dr2plus,
    train_lens_v2_dr2plus_finetune as finetune,
    train_lesion_probe as lesion_probe,
    train_transfer_learning as transfer, training_progress,
)
from src.classification.class_balanced_sampler import BalancedSamplingWindow, ClassBalancedSampler
from src.classification.detail_multitask import DETAIL_MULTITASK_1024, DetailLogits
from src.classification.distillation import GradeDistillationLoss
from src.classification.presets import EXPERIMENT_CONFIGS
from tests.classification.test_lens_v4 import inputs as v4_inputs
from tests.classification.test_lens_v4_images import FakeLoader, MiniV4
from src.classification import train_lens_v4 as v4, train_lens_v4_images as v4_images

CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(training_progress, "tqdm", partial(training_progress.tqdm, mininterval=0))


class CpuTorch:
    """Let CUDA-gated entry points accept a CPU stand-in without changing their public API."""
    cuda = SimpleNamespace(is_available=lambda: True, is_bf16_supported=lambda **kw: True)

    def device(self, *_):
        return CPU

    def __getattr__(self, name):
        return getattr(torch, name)


def roster(targets):
    return pd.DataFrame({"image": [f"eye{i}" for i in range(len(targets))], "level": targets,
                         "patient_id": [f"patient{i}" for i in range(len(targets))]})


def console(capsys, *, after=(), before=()):
    output, progress = capsys.readouterr()
    # The terminal rewrites the Training bar using carriage returns, while stdout holds whole epoch lines.
    assert "\rTraining:" in progress
    assert "train_loss=" in progress
    for line in before:
        assert output.startswith(line + "\n")
        output = output.removeprefix(line + "\n")
    for line in reversed(after):
        assert output.endswith(line + "\n")
        output = output.removesuffix(line + "\n")
    return output


def expected_epoch(epoch, total, count, train, val, metrics=None, *, grade=False, binary_loss=None):
    text = f"Epoch {epoch}/{total}\nTrainable parameters: {count:,}\nTrain loss: {train:.4f}\nVal loss: {val:.4f}\n"
    if grade:
        text += f"Binary val loss: {binary_loss:.4f}\n"
    if metrics is not None:
        m = metrics
        text += (
            f"ROC-AUC: {m['roc_auc']:.4f} | PR-AUC: {m['pr_auc']:.4f} | Balanced acc: {m['balanced_accuracy']:.4f} | "
            f"Precision: {m['precision']:.4f} | Recall: {m['recall']:.4f} | Specificity: {m['specificity']:.4f} | "
            f"F1: {m['f1']:.4f} | F2: {m['f2']:.4f}\n"
        )
        if grade:
            text += f"5-class accuracy: {m['accuracy']:.4f} | Macro F1: {m['macro_f1']:.4f}\n"
        text += (
            f"TN: {m['tn']:.4f} | FP: {m['fp']:.4f} | FN: {m['fn']:.4f} | TP: {m['tp']:.4f}\n"
            f"Tuned threshold: {m['tuned_threshold']:.8f} | F2: {m['tuned_f2']:.4f} | "
            f"Recall: {m['tuned_recall']:.4f} | Specificity: {m['tuned_specificity']:.4f}\n"
        )
    return text


def saved(path, row, selections):
    result = ""
    for filename, monitor in selections:
        destination = path / filename
        assert destination.is_file()
        result += f"Saved best checkpoint ({monitor}: {row[monitor]:.4f}): {destination}\n"
    return result


def read_history(run):
    return pd.read_csv(run / "history.csv", float_precision="round_trip")


def grade_block(row, total, count, loss):
    scores = {key.removeprefix("val_binary_"): value for key, value in row.items() if key.startswith("val_binary_")}
    scores.update(accuracy=row.val_5class_accuracy, macro_f1=row.val_5class_macro_f1)
    return expected_epoch(int(row.epoch), total, count, row[loss], row.val_5class_ce, scores, grade=True,
                          binary_loss=row.val_binary_bce)


def dr01_block(row, total, count, train, val):
    scores = {key.removeprefix("val_binary_fixed_"): value for key, value in row.items()
              if key.startswith("val_binary_fixed_")}
    scores.update(roc_auc=row.val_dr01_roc_auc, pr_auc=row.val_dr01_pr_auc)
    scores.update({key.removeprefix("val_binary_"): value for key, value in row.items()
                   if key.startswith("val_binary_tuned_")})
    return expected_epoch(int(row.epoch), total, count, train, val, scores)


@pytest.fixture
def binary_loader():
    # The standard threshold and the F2 point produce different confusion counts.
    x = torch.tensor([[-2.], [.7], [.8], [.9], [1.], [1.1]])
    y = torch.tensor([0., 0., 1., 1., 0., 1.])
    return DataLoader(TensorDataset(x, y), batch_size=3)


@pytest.mark.parametrize("experiment", [
    "base_baseline", "base_scheduler_unfreeze", "efficientnet_b3_full", "efficientnet_b3_partial",
    "convnext_tiny_regularized", "convnext_tiny_partial", "mobilevit_s_binary",
])
def test_binary_transfer_console(experiment, tmp_path, monkeypatch, capsys, binary_loader):
    model = nn.Linear(1, 1)
    model.register_buffer("running_mean", torch.zeros(1))
    model.register_buffer("running_var", torch.ones(1))
    with torch.no_grad():
        model.weight.fill_(1)
        model.bias.zero_()
    monkeypatch.setattr(transfer, "create_model", lambda *a, **kw: model)
    monkeypatch.setattr(transfer, "configure_training_mode", lambda model, config: model)
    monkeypatch.setattr(transfer, "binary_training_device", lambda *a: CPU)
    monkeypatch.setattr(transfer, "create_optimizer", lambda model, cfg: torch.optim.SGD([
        {"params": [model.bias]}, {"params": [model.weight]},
    ], lr=0))
    monkeypatch.setattr(transfer, "save_experiment_config", lambda *a, **kw: None)
    monkeypatch.setattr(transfer, "read_dataset", lambda dataset: (None, "test"))
    monkeypatch.setattr(transfer, "set_convnext_trainable_features", lambda *a: None)
    monkeypatch.setattr(transfer, "set_efficientnet_b3_trainable_features", lambda *a, **kw: None)
    monkeypatch.setattr(transfer, "UNFREEZE_SCHEDULE", ((1, 8), (2, 0)))
    sample = roster(np.arange(6) % 2).assign(binary_label=np.arange(6) % 2)
    monkeypatch.setattr(transfer, "train_eval_sample", lambda *a: sample)
    monkeypatch.setattr(transfer, "sha256_file", lambda *a: "fixture")

    def loader(*a, **kw):
        if kw.get("include_names"):
            return DataLoader([(*item, f"eye{i}") for i, item in enumerate(binary_loader.dataset)], batch_size=3)
        return binary_loader

    monkeypatch.setattr(transfer, "create_dataloader", loader)
    cfg = replace(EXPERIMENT_CONFIGS[experiment], num_epochs=3, early_stopping_patience=1)
    run = tmp_path / "binary"
    transfer.run_training(cfg, run, experiment, "original", pretrained=False)
    rows = read_history(run)
    actual = capsys.readouterr()
    assert "\rTraining:" in actual.err and "2/2" in actual.err
    start, body = actual.out.split("Epoch 1/3\n", 1)
    assert start.endswith("Total parameters: 2\n")
    expected = []
    for _, row in rows.iterrows():
        binary = {key.removeprefix("val_"): value for key, value in row.items() if key.startswith("val_")}
        expected.append(expected_epoch(int(row.epoch), 3, 2, row.train_loss, row.val_loss, binary))
    monitor = "val_loss" if cfg.model_name == "convnext_tiny" else "val_roc_auc"
    stop = 3 if experiment == "efficientnet_b3_partial" else 2
    assert len(rows) == stop
    expected[0] += saved(run, rows.iloc[0], [("best_model.pt", monitor)])
    expected[-1] += f"Early stopping at epoch {stop}. Best {monitor}: {rows.iloc[0][monitor]:.4f}\n"
    assert "Epoch 1/3\n" + body == "\n".join(expected) + f"\nDone.\nResults saved to: {run}\n"
    assert rows.loc[0, "val_tn"] != rows.loc[0, "val_tuned_tn"]
    assert rows.loc[0, "val_tuned_threshold"] == pytest.approx(torch.sigmoid(torch.tensor(1.1)).item())


def test_dr2plus_console_and_checkpoint(tmp_path, monkeypatch, capsys):
    grades = torch.tensor([0, 1, 2, 3, 4, 0, 1])
    logits = torch.tensor([[.3], [-1.], [.2], [.9], [1.], [.1], [-.8]])
    loader = DataLoader(TensorDataset(logits, grades), batch_size=2)
    model = nn.Linear(1, 1)
    with torch.no_grad():
        model.weight.fill_(1)
        model.bias.zero_()
    monkeypatch.setattr(dr2plus, "make_loader", lambda *a: loader)
    monkeypatch.setattr(dr2plus, "create_binary_model", lambda config: model)
    monkeypatch.setattr(dr2plus, "create_optimizer", lambda model, config: torch.optim.SGD(model.parameters(), lr=0))
    monkeypatch.setattr(dr2plus, "input_directory", lambda config: tmp_path)
    experiment = "lens_v1_tiny_dr2plus"
    config = replace(dr2plus.load_config(experiment), batch_size=2, effective_batch_size=6,
                     num_epochs=3, warmup_epochs=0, early_stopping_patience=1)
    run = tmp_path / experiment
    dr2plus.run_training(experiment, config, run, roster(grades.tolist()).assign(split="val"),
                         "fixture", CPU, torch.float32)

    history = read_history(run)
    assert history.epoch.tolist() == [1, 2]
    best = history.iloc[0]
    f2 = dr2plus.F2_MONITOR
    scores = {key.removeprefix("val_binary_"): value for key, value in best.items() if key.startswith("val_binary_")}
    expected_bce = nn.functional.binary_cross_entropy_with_logits(logits[:, 0], grades.ge(2).float()).item()
    assert history.train_loss.tolist() == pytest.approx([expected_bce] * 2)
    assert history.val_loss.tolist() == pytest.approx([expected_bce] * 2)
    assert (scores["fp"], scores["tuned_fp"], scores["tuned_fn"]) == (2, 0, 1)
    assert scores["tuned_specificity"] == 1
    assert (best.val_tuned_grade_2_pred_0, best.val_tuned_grade_3_pred_1, best.val_tuned_grade_4_pred_1) == (1, 1, 1)
    output = capsys.readouterr()
    assert output.err.count("4/4") == 2
    expected = f"Results directory {run}\n"
    expected += expected_epoch(1, 3, 2, best.train_loss, best.val_loss, scores)
    expected += saved(run, best, [("best_model.pt", f2)]) + "\n"
    expected += expected_epoch(2, 3, 2, best.train_loss, best.val_loss, scores)
    expected += f"Early stopping at epoch 2. Best {f2}: {best[f2]:.4f}\n"
    assert output.out == expected

    checkpoint = torch.load(run / "best_model.pt", weights_only=True)
    assert checkpoint["epoch"] == 1
    assert checkpoint["metrics"][dr2plus.TUNED_THRESHOLD] == best.val_binary_tuned_threshold
    predictions = pd.read_csv(run / "val_predictions.csv")
    assert predictions.level.tolist() == grades.tolist()
    assert predictions.binary_target.tolist() == grades.ge(2).int().tolist()
    assert predictions.prediction_validation_threshold.tolist() == [0, 0, 0, 1, 1, 0, 0]

    test_logits = logits.clone()
    test_logits[0] = 2.0
    test_rows = roster(grades.tolist()).assign(split="test")
    monkeypatch.setattr(dr2plus, "read_dataset", lambda dataset: (test_rows, "fixture"))
    monkeypatch.setattr(dr2plus, "check_inputs", lambda *a: None)
    monkeypatch.setattr(dr2plus, "grade_training_device", lambda *a: (CPU, torch.float32))
    monkeypatch.setattr(dr2plus, "make_loader", lambda *a: DataLoader(TensorDataset(test_logits, grades), batch_size=3))
    dr2plus.evaluate_test(run, tmp_path)
    test_metrics = json.loads((run / "test_metrics.json").read_text(encoding="utf-8"))
    assert test_metrics["validation_threshold"]["threshold"] == checkpoint["metrics"][dr2plus.TUNED_THRESHOLD]
    assert test_metrics["validation_threshold"]["specificity"] == 0.75
    assert test_metrics["validation_threshold"]["grade_0_pred_1"] == 1


@pytest.mark.parametrize("experiment", finetune.EXPERIMENTS)
def test_dr2plus_finetune_console(tmp_path, monkeypatch, capsys, experiment):
    grades = torch.tensor([0, 1, 2, 3, 4, 0, 1])
    margins = torch.tensor([.3, -1., .2, .9, 1., .1, -.8]).unsqueeze(1)
    plan = finetune.load_plan(experiment)
    if plan.frozen_backbone:
        logits = margins
    else:
        logits = torch.cat((torch.full((7, 2), -np.log(2)), (margins - np.log(3)).expand(-1, 3)), dim=1)
    width = logits.shape[1]
    model = nn.Linear(width, width, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.eye(width))
    loader = DataLoader(TensorDataset(logits, grades), batch_size=2)
    monkeypatch.setattr(finetune, "make_loader", lambda *a: loader)
    monkeypatch.setattr(finetune, "input_directory", lambda config: tmp_path)
    cfg = replace(plan.training, classifier_learning_rate=0., batch_size=2, effective_batch_size=6,
                  num_epochs=3, warmup_epochs=0, early_stopping_patience=1)
    plan = replace(plan, training=cfg, first_stale_epoch=2)
    run = tmp_path / experiment
    source_path = tmp_path / "source.pt"
    source_path.write_bytes(b"fixture checkpoint")
    finetune.run_training(experiment, plan, run, roster(grades.tolist()).assign(split="val"),
                          "fixture", CPU, torch.float32, source_path, model, {"classifier": (model,)})
    assert source_path.read_bytes() == b"fixture checkpoint"

    history = read_history(run)
    assert history.epoch.tolist() == [1, 2]
    best = history.iloc[0]
    bce = nn.functional.binary_cross_entropy_with_logits(margins[:, 0], grades.ge(2).float()).item()
    ce = nn.functional.cross_entropy(logits, grades).item() if width == 5 else 0
    assert best.val_binary_bce == pytest.approx(bce)
    assert best.train_loss == pytest.approx(bce + plan.grade_ce_weight * ce)
    assert best.val_loss == pytest.approx(best.train_loss)
    if width == 5:
        assert best.train_5class_ce == pytest.approx(ce)
        assert best.val_5class_ce == pytest.approx(ce)
    f2 = finetune.F2_MONITOR
    assert best.val_f2_delta_vs_e73 == pytest.approx(best[f2] - finetune.REFERENCE_F2)
    scores = {key.removeprefix("val_binary_"): value for key, value in best.items() if key.startswith("val_binary_")}
    assert scores["tuned_specificity"] == 1
    assert (scores["fp"], scores["tuned_fp"], scores["tuned_fn"]) == (2, 0, 1)
    output = capsys.readouterr()
    assert output.err.count("4/4") == 2
    expected = f"Results directory {run}\n"
    expected += expected_epoch(1, 3, width**2, best.train_loss, best.val_loss, scores)
    expected += saved(run, best, [("best_model.pt", f2)]) + "\n"
    expected += expected_epoch(2, 3, width**2, best.train_loss, best.val_loss, scores)
    expected += f"Early stopping at epoch 2. Best {f2}: {best[f2]:.4f}\n"
    assert output.out == expected
    ck = torch.load(run / "best_model.pt", weights_only=True)
    assert ck["epoch"] == 1
    assert ck["initialization"]["sha256"] == finetune.source.CHECKPOINT_SHA256
    assert ck["metrics"][finetune.TUNED_THRESHOLD] == best.val_binary_tuned_threshold
    predictions = pd.read_csv(run / "val_predictions.csv")
    assert predictions.level.tolist() == grades.tolist()
    assert predictions.prediction_validation_threshold.tolist() == [0, 0, 0, 1, 1, 0, 0]


def test_dino_binary_console(tmp_path, monkeypatch, capsys, binary_loader):
    monkeypatch.setattr(dino, "create_embedding_loaders", lambda _: (binary_loader,) * 3)
    monkeypatch.setattr(dino, "NUM_EPOCHS", 1)
    torch.manual_seed(7)
    dino.train_classifier({"train": {"hidden_size": 1}}, CPU, tmp_path)
    row = read_history(tmp_path).iloc[0]
    scores = {key.removeprefix("val_"): value for key, value in row.items() if key.startswith("val_")}
    actual = console(capsys)
    epoch, test = actual.split("Test loss:", 1)
    assert epoch == expected_epoch(1, 1, 2, row.train_loss, row.val_loss, scores) + saved(
        tmp_path, row, [("best_model.pt", "val_roc_auc")])
    assert test.count("\n") == 1


@pytest.mark.parametrize("experiment", [
    name for name, cfg in grades.FIVE_CLASS_CONFIGS.items()
    if cfg.model_name not in (grades.DUAL_MODEL, grades.SPECIALIST_MODEL)
])
def test_shared_grade_trainer_console(experiment, tmp_path, monkeypatch, capsys):
    cfg = replace(grades.FIVE_CLASS_CONFIGS[experiment], num_epochs=1, require_bf16=False)
    labels = torch.arange(20) % 5
    x = torch.linspace(-1, 1, 80).reshape(20, 4)
    data = DataLoader(TensorDataset(x, labels), batch_size=7, generator=torch.Generator().manual_seed(7))
    monkeypatch.setattr(grades, "read_dataset", lambda *a, **kw: (roster(labels).assign(split="train"), "test"))
    monkeypatch.setattr(grades, "create_dataloader", lambda *a, **kw: data)
    if experiment in grades.LENS_V1_AUGMENTATION_ABLATIONS:
        monkeypatch.setattr(augmentation_ablation, "load_rgb_pca",
                            lambda _: {"eigenvectors": np.eye(3).tolist(), "eigenvalues": [0.1, 0.01, 0.001]})
        cfg = replace(cfg, batch_size=8)

        def ablation_loader(*args, balance_classes=False, **kwargs):
            sampler = BalancedSamplingWindow(ClassBalancedSampler(labels), len(labels)) if balance_classes else None
            return DataLoader(data.dataset, batch_size=cfg.batch_size, sampler=sampler,
                              generator=torch.Generator().manual_seed(7))

        monkeypatch.setattr(grades, "create_dataloader", ablation_loader)
    monkeypatch.setattr(grades, "grade_training_device", lambda *a: (CPU, None))
    monkeypatch.setattr(grades, "create_grade_model", lambda *a, **kw: nn.Linear(4, 5))
    monkeypatch.setattr(grades, "configure_training_mode", lambda model, config: model)
    if cfg.model_name not in grades.LENS_GENERATION_MODELS and cfg.model_name not in grades.LENS_VARIANTS:
        monkeypatch.setattr(grades, "create_optimizer", lambda model, cfg: torch.optim.AdamW([
            {"params": [model.bias]}, {"params": [model.weight]},
        ]))
    monkeypatch.setattr(grades, "load_distillation_teacher", lambda *a: (
        GradeDistillationLoss(nn.Linear(4, 5), cfg.kd_temperature, cfg.kd_weight), {"epoch": 1}))
    run = tmp_path / "grades"
    grades.run_five_class(run, experiment, config=cfg, pretrained=False)
    row = read_history(run).iloc[0]
    selectors = [("best_model.pt", cfg.checkpoint_monitor)]
    loss = "train_5class_ce"
    if cfg.ordinal_loss_weight or cfg.dr01_loss_weight:
        loss = "train_loss"
    if cfg.kd_teacher_run:
        selectors.append(("best_val_ce_model.pt", "val_5class_ce"))
        loss = "train_total_loss"
        assert row.train_kd_loss > 0
    if cfg.model_name in grades.LENS_GENERATION_MODELS:
        if not cfg.kd_teacher_run:
            selectors.append(("best_val_ce_model.pt", "val_5class_ce"))
        selectors.extend([("best_macro_f1_model.pt", "val_5class_macro_f1"),
                          ("best_tuned_f2_model.pt", "val_binary_tuned_f2")])
    assert console(capsys, before=[f"Run directory: {run}"], after=["Training completed."]) == (
        grade_block(row, 1, 25, loss) + saved(run, row, selectors))
    checkpoint = torch.load(run / "best_model.pt", weights_only=True)
    assert ("binary_decision_threshold" in checkpoint) == (
        cfg.checkpoint_monitor == "val_binary_tuned_f2" or cfg.model_name in grades.LENS_GENERATION_MODELS)


class BatchList(list):
    sampler = SimpleNamespace(epoch=0)


class SmallDetail(nn.Module):
    def __init__(self, *_):
        super().__init__()
        self.encoder = nn.Linear(1, 1)
        self.pool = nn.Identity()
        self.classifier = nn.Sequential(nn.Identity(), nn.Identity(), nn.Dropout(0), nn.Linear(1, 1))
        self.severity_kind = "mlp"

    def initialize_classifier(self, source):
        pass

    def set_head_only(self, value):
        self.encoder.requires_grad_(not value)


@pytest.mark.parametrize("name", [detail.DETAIL_DR01, detail.DETAIL_FINETUNE, detail.DETAIL_FINETUNE_1024])
def test_detail_binary_presets(name, tmp_path, monkeypatch, capsys):
    prediction = pd.DataFrame({"grade": [0, 0, 1, 1], "dr01_logit": [-2., 1., -.5, 2.]})
    prediction["p_dr1"] = torch.tensor(prediction.dr01_logit.to_numpy()).sigmoid().numpy()
    monkeypatch.setattr(detail, "torch", CpuTorch())
    monkeypatch.setattr(detail, "detail_roster", lambda: (None, {"train": [2, 2]}, "test"))
    monkeypatch.setattr(detail, "create_dataloader", lambda *a, **kw: None)
    monkeypatch.setattr(detail, "LensDetailDR01", SmallDetail)
    monkeypatch.setattr(detail, "LensDetailFinetune", SmallDetail)
    monkeypatch.setattr(detail, "load_dual_detail", lambda *a: (nn.Identity(), {"batch_size": 1}))
    monkeypatch.setattr(detail, "load_detail_768_transfer", lambda *a: (SmallDetail(), {}))
    monkeypatch.setattr(detail, "create_optimizer", lambda model, _: torch.optim.SGD(model.parameters(), lr=0.1))
    monkeypatch.setattr(detail, "detail_predictions", lambda *a, **kw: prediction)
    monkeypatch.setattr(detail, "HEAD_EPOCHS", 1)

    def train_step(model, train, criterion, optimizer, *args, **kwargs):
        optimizer.step()
        with training_progress.TrainingProgress(1) as progress:
            progress.update(.5)
        return {"train_weighted_bce": .5, "train_unweighted_bce": .25}

    monkeypatch.setattr(detail, "train_one_epoch", train_step)
    staged = name == detail.DETAIL_FINETUNE
    cfg = replace(EXPERIMENT_CONFIGS[name], num_epochs=2 if staged else 1)
    run = tmp_path / name
    detail.run_detail_dr01(run, cfg)
    header = [f"Run directory: {run}"]
    if staged:
        header.insert(0, "Replaying the archived local classifier on the DR0/DR1 validation cohort.")
    rows = read_history(run)
    expected = []
    for _, row in rows.iterrows():
        count = 2 if staged and row.epoch == 1 else 4
        block = dr01_block(row, cfg.num_epochs, count, .5, row.val_unweighted_bce)
        selectors = []
        for filename, monitor in detail.DETAIL_CHECKPOINTS.values():
            if row.epoch == 1:
                selectors.append((filename, monitor))
            if staged:
                selectors.append((f"{row.stage}_{filename}", monitor))
        expected.append(block + saved(run, row, selectors))
    assert console(capsys, before=header) == "\n".join(expected)


@pytest.mark.parametrize("protocol", [joint.task.Protocol, joint.task.ScratchProtocol, joint.task.DR01ScratchProtocol])
@pytest.mark.parametrize("arm", ["classification", "multitask"])
def test_joint_and_scratch_console(protocol, arm, tmp_path, monkeypatch, capsys):
    dr01 = protocol is joint.task.DR01ScratchProtocol
    cfg = protocol(smoke=True, epochs=2)
    if dr01:
        labels = torch.tensor([0, 0, 1, 1])
        logits = torch.tensor([[2., 0.], [0., 1.], [1., .5], [0., 2.]])
    else:
        labels = torch.arange(10) % 5
        logits = torch.eye(5).repeat(2, 1)
    val_rows = roster(labels.numpy())
    monkeypatch.setattr(joint, "DEVICE", CPU)
    monkeypatch.setattr(joint.task, "WORK", tmp_path)
    monkeypatch.setattr(joint.task, "setup", lambda _: None)
    monkeypatch.setattr(joint.task, "inputs", lambda *a, **kw: (
        {"train": val_rows, "val": val_rows}, {"train": None, "val": None}, "test"))
    aux = SimpleNamespace(lateral=nn.Identity(), spatial=nn.Identity()) if arm == "multitask" else None
    monkeypatch.setattr(joint.task, "initialize", lambda *a: (nn.Linear(1, 2), aux, "initial"))
    monkeypatch.setattr(joint.task, "optimizer_for", lambda model, *a: torch.optim.SGD(model.parameters(), lr=.1))
    monkeypatch.setattr(joint.task, "schedule", lambda *a: {"lr_head": .1})
    monkeypatch.setattr(joint.task, "loaders", lambda *a: (None, None))
    monkeypatch.setattr(joint.task, "eye_loader", lambda *a: None)
    monkeypatch.setattr(joint.task.ddr, "loader", lambda *a: None)
    monkeypatch.setattr(joint.task, "normalization", lambda *a: None)
    monkeypatch.setattr(joint, "validate_ddr", lambda *a: {"val_localization_loss": .33})

    def train_step(*args):
        with training_progress.TrainingProgress(1) as progress:
            progress.update(.25)
        return {"train_loss": .25, "train_weighted_bce": .25, "train_unweighted_bce": .25}

    def validate(*args):
        if not dr01:
            return repool.scores(logits, labels), logits
        margins = (logits[:, 1] - logits[:, 0]).numpy()
        predictions = pd.DataFrame({"grade": labels.numpy(), "dr01_logit": margins,
                                    "p_dr1": torch.from_numpy(margins).double().sigmoid().numpy()})
        return detail.detail_metrics(predictions, 1.), logits

    monkeypatch.setattr(joint, "train_epoch", train_step)
    monkeypatch.setattr(joint, "validate_eye", validate)
    run = joint.train(arm, "fixture", cfg, until=1)
    row = read_history(run).iloc[0]
    if dr01:
        expected = dr01_block(row, 2, 4, .25, row.val_unweighted_bce)
        monitors = [("best_dr01_f1_model.pt", "val_dr01_tuned_f1"), ("best_val_bce_model.pt", "val_unweighted_bce")]
    else:
        expected = grade_block(row, 2, 4, "train_loss")
        monitors = [("best_macro_f1_model.pt", "val_5class_macro_f1"), ("best_val_ce_model.pt", "val_5class_ce")]
    assert console(capsys, before=[f"Run directory: {run}"]) == expected + saved(
        run, row, [(joint.BEST, joint.MONITOR), *monitors])
    assert ("val_localization_loss" in row) == (arm == "multitask")


GRADE_CHECKPOINTS = [
    ("best_model.pt", "val_5class_macro_f1"), ("best_macro_f1_model.pt", "val_5class_macro_f1"),
    ("best_val_ce_model.pt", "val_5class_ce"), ("best_tuned_f2_model.pt", "val_binary_tuned_f2"),
]


@pytest.mark.parametrize("variant", list(v4.EXPERIMENTS))
def test_v4_frozen_console(variant, tmp_path, monkeypatch, capsys):
    torch.manual_seed(7)
    data = v4_inputs()
    monkeypatch.setattr(v4, "ROOT", tmp_path)
    monkeypatch.setattr(v4, "teacher_targets", lambda rows, *_: (torch.full((len(rows),), .5), "teacher"))
    run = v4.train(variant, epochs=1, batch_size=7, sample=3, inputs=data)
    row = read_history(run).iloc[0]
    state = torch.load(run / "best_model.pt", weights_only=True)
    count = sum(p.numel() for p in state["model_state_dict"].values()) - 896  # Input center and scale are buffers.
    assert console(capsys, before=[f"Run directory: {run}"]) == (
        grade_block(row, 1, count, "train_loss") + saved(run, row, GRADE_CHECKPOINTS))


@pytest.mark.parametrize("full_split", [False, True])
def test_v4_image_console(tmp_path, monkeypatch, capsys, full_split):
    cfg = v4_images.ImageConfig("split", epochs=4, sample=2, workers=0, batch_size=3, accumulation=2,
                                full_split=full_split)

    def setup(seed):
        torch.manual_seed(seed)
        return CPU

    def initialize(cfg, device):
        anchors = None if full_split else torch.randn(10, 448)
        return MiniV4(), dict(train=None, val=None), anchors, {"manifest_sha256": "test"}, {}

    monkeypatch.setattr(v4_images, "ROOT", tmp_path)
    monkeypatch.setattr(v4_images, "setup", setup)
    monkeypatch.setattr(v4_images, "initialize", initialize)
    monkeypatch.setattr(v4_images, "make_loader", FakeLoader)
    run = v4_images.train(cfg, run_id="images", until=1)
    row = read_history(run).iloc[0]
    checkpoints = GRADE_CHECKPOINTS.copy()
    if full_split:
        checkpoints += [("best_dr01_ap_model.pt", "val_pair_01_ap"), ("best_roc_auc_model.pt", "val_binary_roc_auc")]
    assert console(capsys, before=[f"Run directory: {run}"]) == (
        grade_block(row, 4, int(row.trainable_parameters), "train_loss") + saved(run, row, checkpoints))


@pytest.mark.parametrize("experiment", lesion_probe.EXPERIMENTS)
def test_frozen_lesion_probe_console(experiment, tmp_path, monkeypatch, capsys):
    torch.manual_seed(7)
    labels = np.arange(15) % 5
    rows = {key: roster(labels) for key in ("train", "val")}
    features = {key: torch.randn(15, 196) for key in rows}
    monkeypatch.setattr(lesion_probe, "read_features", lambda *a: (rows, features, {
        "segmenter": "test", "manifest_sha256": "test",
    }))
    run = lesion_probe.train(tmp_path / "cache", experiment, epochs=1, batch_size=7, sample=3)
    row = read_history(run).iloc[0]
    params = sum(p.numel() for p in lesion_probe.make_head(196).parameters())
    assert console(capsys, before=[f"Run directory: {run}"]) == (
        grade_block(row, 1, params, "train_5class_ce") + saved(run, row, GRADE_CHECKPOINTS))


def test_repool_console(tmp_path, monkeypatch, capsys):
    torch.manual_seed(7)
    data = {split: (torch.randn(10, 4, 256), torch.ones(10, 4, dtype=torch.bool), torch.arange(10) % 5)
            for split in ("train", "val")}
    monkeypatch.setattr(repool, "DEVICE", CPU)
    monkeypatch.setattr(repool, "ROOT", tmp_path)
    monkeypatch.setattr(repool, "SETTINGS", {**repool.SETTINGS, "epochs": 1})
    monkeypatch.setattr(repool, "readout", lambda *a: None)
    monkeypatch.setattr(repool, "perf_counter", lambda: 1.)
    repool.train("detail", "fixture", data, {"split_sha256": "test"}, False)
    run = tmp_path / "lens_detail_5class_repool_detail" / "fixture"
    row = read_history(run).iloc[0]
    assert console(capsys, before=[f"Run directory: {run}"], after=["detail training time 0.0s"]) == (
        grade_block(row, 1, int(row.trainable_parameters), "train_loss") + saved(
            run, row, [("best_macro_f1_model.pt", "val_5class_macro_f1"), ("best_dr01_ap_model.pt", "val_dr01_pr_auc")]))


class TwoHeads(nn.Linear):
    def __init__(self, *_):
        super().__init__(2, 2)
        self.classifier = nn.Sequential(nn.Identity(), nn.Identity(), nn.Dropout(.2))
        self.severity_kind = "mlp"

    def forward_heads(self, images, _):
        return DetailLogits(*self(images).T)


def multitask_batches(rows):
    x = torch.linspace(-1, 1, 2 * len(rows)).reshape(-1, 2)
    batches = BatchList([((x, x), torch.tensor(rows.level.to_numpy()), rows.image.to_list())])
    batches.dataset = SimpleNamespace(mean=torch.zeros(1), std=torch.ones(1))
    return batches


def multitask_predictions(model, loader, device):
    (inputs, targets, names), = loader
    with torch.no_grad():
        pair, severity = model.forward_heads(*inputs)
    return pd.DataFrame(dict(grade=targets.numpy(), dr01_logit=pair.numpy(), severity_logit=severity.numpy(),
                             p_dr1=pair.double().sigmoid().numpy(), p_severity=severity.double().sigmoid().numpy()),
                        index=names)


@pytest.mark.parametrize("branch", ["global", "detail"])
def test_oof_branch_console(branch, tmp_path, monkeypatch, capsys):
    from scripts import run_lens_hem_oof as oof

    rows = roster(np.arange(30) % 5)
    rosters = (rows.iloc[:10], rows.iloc[10:20], rows.iloc[20:])
    def loader(rows, *_args, fit=False):
        if branch == "detail":
            return multitask_batches(rows)
        x = torch.linspace(-1, 1, 2 * len(rows)).reshape(-1, 2)
        y = torch.tensor(rows.level.to_numpy())
        if fit:
            return DataLoader(TensorDataset(x, y), batch_size=8)
        return [(x, y, rows.image.to_list())]

    monkeypatch.setattr(oof, "loader", loader)
    monkeypatch.setattr(oof, "create_grade_model", lambda *a, **kw: nn.Linear(2, 5))
    monkeypatch.setattr(oof, "LensDetailMultitask", TwoHeads)
    monkeypatch.setattr(oof, "multitask_optimizer", lambda model, config: torch.optim.SGD(model.parameters(), lr=.1))
    monkeypatch.setattr(oof, "predict_heads", multitask_predictions)
    monkeypatch.setattr(multitask, "transfer_detail_inputs", lambda images, *a: images)
    settings = {f"{branch}_epochs": 1, "fold_seed": 42, "workers": 0}
    oof.run_branch(tmp_path, branch, rosters, settings, 1, device=CPU)
    row = read_history(tmp_path).iloc[0]
    if branch == "global":
        block = grade_block(row, 1, 15, "train_loss")
    else:
        block = dr01_block(row, 1, 6, row.train_loss, row.val_loss)
    assert console(capsys) == block + saved(tmp_path, {"inner_holdout_loss": row.val_loss},
                                            [("state.pt", "inner_holdout_loss")])


def test_multitask_console(tmp_path, monkeypatch, capsys):
    rows = roster(np.arange(20) % 5)
    rosters = {key: rows for key in ("train", "val")}
    archive = rows.set_index("image").rename(columns={"level": "grade"}).assign(
        global_label=0, hierarchy_1024=0, **{f"z{i}": 0. for i in range(5)})
    monkeypatch.setattr(multitask, "torch", CpuTorch())
    monkeypatch.setattr(multitask, "cohorts", lambda: (rosters, "test"))
    monkeypatch.setattr(multitask, "initialized_model", lambda *a: TwoHeads())
    monkeypatch.setattr(multitask, "validation_archive", lambda *a: archive)
    monkeypatch.setattr(multitask, "split", lambda *a: iter([(np.arange(10), np.arange(10, 20))]))
    monkeypatch.setattr(multitask, "image_loader", lambda rows, **kw: multitask_batches(rows))
    monkeypatch.setattr(multitask, "transfer_detail_inputs", lambda images, *a: images)
    monkeypatch.setattr(multitask, "predict_heads", multitask_predictions)
    monkeypatch.setattr(multitask, "multitask_optimizer", lambda model, config: torch.optim.SGD([
        {"params": model.weight}, {"params": model.bias}, {"params": []},
    ], lr=.1))
    monkeypatch.setattr(multitask, "fit_thresholds", lambda *a, **kw: (.5, .5))
    monkeypatch.setattr(multitask, "hierarchy_metrics", lambda *a, **kw: ({"macro_f1": .4, "dr1_f1": .5},))
    monkeypatch.setattr(multitask, "nested_selection", lambda *a, **kw: (
        {"deployment": {"checkpoint": "epoch_01"}, "nested_oof": {},
         "nested_heads_oof": {"dr01": {"roc_auc": .7, "pr_auc": .6}}}, pd.DataFrame(), pd.DataFrame()))
    baseline = tmp_path / "comparison_metrics.csv"
    pd.DataFrame({"protocol": ["reference"], "variant": ["test"]}).to_csv(baseline, index=False)
    monkeypatch.setattr(multitask, "ARCHIVE", tmp_path)
    cfg = replace(EXPERIMENT_CONFIGS[DETAIL_MULTITASK_1024], num_epochs=1)
    run = tmp_path / "multitask"
    multitask.run_detail_multitask(run, cfg)
    row = read_history(run).iloc[0]
    validation = row.val_unweighted_bce + .5 * row.val_severity_unweighted_bce
    result = dr01_block(row, 1, 6, row.train_total_loss, validation)
    selectors = [(filename, monitor) for monitor, filename in multitask.CHECKPOINTS.items()]
    assert console(capsys, after=[f"Results saved to {run}"]) == result + saved(run, row, selectors)
    assert (run / "epochs/epoch_01.pt").is_file()


def test_severity_probe_console(tmp_path, monkeypatch, capsys):
    torch.manual_seed(7)
    rows = roster(np.arange(20) % 5)
    archive = rows.set_index("image").rename(columns={"level": "grade"}).assign(global_label=0, fold=0,
                                                                                 ep15_probability=.5)
    cache = {split: {"embedding": torch.randn(20, 256), "dr01": torch.zeros(20)} for split in ("train", "val")}
    monkeypatch.setattr(probe_detail_severity, "PROBE_EPOCHS", 1)
    monkeypatch.setattr(probe_detail_severity, "validation_archive", lambda *a: archive)
    monkeypatch.setattr(probe_detail_severity, "nested_selection", lambda *a, **kw: (
        {"deployment": {}}, pd.DataFrame(), pd.DataFrame()))
    probe_detail_severity.run_probes(cache, {key: rows for key in cache}, "test", tmp_path)
    history = read_history(tmp_path)
    expect = ""
    for _, row in history.iterrows():
        count = sum(p.numel() for p in probe_detail_severity.severity_head(row.probe).parameters())
        binary = {key.removeprefix("val_"): value for key, value in row.items() if key.startswith("val_")}
        expect += f"Severity probe: {row.probe}\n"
        expect += expected_epoch(1, 1, count, row.train_loss, row.val_loss, binary)
        assert (tmp_path / f"severity_{row.probe}.pt").is_file()
    assert console(capsys).split("{\n", 1)[0] == expect


def test_lesion_pretraining_console(tmp_path, monkeypatch, capsys):
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD([{"params": model.parameters(), "base_lr": .1}], lr=.1)
    batches = BatchList([(torch.zeros(2, 1),)])
    monkeypatch.setattr(lesions, "ROOT", tmp_path)
    monkeypatch.setattr(lesions, "setup", lambda *a, **kw: (CPU, {"train": None, "val": None}, {
        "split_sha256": "test",
    }))
    monkeypatch.setattr(lesions, "initialize", lambda *a: (model, optimizer))
    monkeypatch.setattr(lesions, "loader", lambda *a: batches)
    monkeypatch.setattr(lesions, "finalize", lambda *a: None)
    monkeypatch.setattr(lesions, "validate", lambda *a: {"val_loss": .25, lesions.MONITOR: .75})
    monkeypatch.setattr(lesions, "step", lambda *a: torch.tensor([.5, .25, .75]))
    run = lesions.train(lesions.Config(epochs=1))
    row = read_history(run).iloc[0]
    assert console(capsys, before=[f"Run directory: {run}"]) == (
        expected_epoch(1, 1, 2, .5, .25) + saved(run, row, [(lesions.BEST, lesions.MONITOR)]))
    assert row.train_focal == .25


def test_spatial_probe_console(tmp_path, monkeypatch, capsys):
    class Spatial(nn.Module):
        def __init__(self):
            super().__init__()
            self.lateral, self.local, self.output, self.before, self.after = [nn.Linear(1, 1) for _ in range(5)]

        def forward(self, x, *_):
            result = sum(layer(x).mean() for layer in self.children())
            return result.expand(3)

    monkeypatch.setattr(detail_spatial, "ROOT", tmp_path)
    monkeypatch.setattr(detail_spatial, "DEVICE", CPU)
    monkeypatch.setattr(detail_spatial, "CFG", {**detail_spatial.CFG, "epochs": 1})
    monkeypatch.setattr(detail_spatial, "torch", SimpleNamespace(**{
        key: getattr(torch, key) for key in ("manual_seed", "tensor", "channels_last", "optim", "zeros", "nn", "bfloat16")
    }, autocast=lambda *a, **kw: torch.autocast("cpu", enabled=False)))
    monkeypatch.setattr(detail_spatial, "SpatialProbe", Spatial)
    monkeypatch.setattr(detail_spatial, "prepare_inputs", lambda *a: (torch.ones(2, 1), None, None))
    monkeypatch.setattr(detail_spatial, "encode", lambda _, x: (x, None, None))
    monkeypatch.setattr(detail_spatial, "losses", lambda output, *_: output)
    monkeypatch.setattr(detail_spatial, "evaluate", lambda *a: {"val_loss": .25, "val_ma_cell_ap": .75})
    monkeypatch.setattr(detail_spatial, "perf_counter", lambda: 1.)
    encoder = nn.Identity().eval()
    detail_spatial.train_probe("detail", encoder, "fixture", {}, BatchList([None]), None)
    run = detail_spatial.probe_dir("detail", "fixture")
    row = read_history(run).iloc[0]
    assert console(capsys, before=[f"Run directory: {run}"], after=["detail training time 0.0s"]) == (
        expected_epoch(1, 1, 10, row.train_loss, .25))
    assert (run / "final_model.pt").is_file()
    assert row.val_ma_cell_ap == .75


def test_reconstruction_console(tmp_path, monkeypatch, capsys):
    import sys

    from src.autoencoders import train_autoencoder
    from tests.autoencoders.test_inpainting_autoencoder import fixture_data

    csv, images, rows = fixture_data(tmp_path)
    train = rows.loc[rows.split.eq("train") & rows.level.eq(0)]
    val = rows.loc[rows.split.eq("val")]
    monkeypatch.setattr(train_autoencoder, "prepare_data_frames", lambda *a: (
        train, val.loc[val.level.eq(0)], val, rows.loc[rows.split.eq("test")]))
    monkeypatch.setattr(sys, "argv", ["train_autoencoder.py", "--labels-csv", str(csv), "--images-dir", str(images),
                                     "--device", "cpu", "--output-root", str(tmp_path), "--run-name", "v1",
                                     "--base-channels", "2", "--latent-channels", "8", "--num-workers", "0",
                                     "--batch-size", "2", "--epochs", "1"])
    train_autoencoder.main()
    run = tmp_path / "crop_resize/v1"
    row = read_history(run).iloc[0]
    count = sum(p.numel() for p in train_autoencoder.ConvolutionalAutoencoder(
        base_channels=2, latent_channels=8).parameters())
    block = console(capsys).split("Epoch 1/1", 1)[1].split("Reusing full validation", 1)[0]
    assert "Epoch 1/1" + block == expected_epoch(
        1, 1, count, row.train_healthy_masked_l1, row.val_healthy_masked_l1) + saved(
            run, row, [("best_model.pt", "val_healthy_masked_l1")])


def test_inpainting_console(tmp_path, monkeypatch, capsys):
    from src.autoencoders.inpainting import inpainting_experiment, train_inpainting_autoencoder
    from tests.autoencoders.test_inpainting_autoencoder import fixture_data

    csv, images, _ = fixture_data(tmp_path)
    monkeypatch.setattr(inpainting_experiment, "OUTPUT_ROOT", tmp_path)
    run = train_inpainting_autoencoder.main(["--labels-csv", str(csv), "--images-dir", str(images),
                                            "--output-dir", str(tmp_path / "inpainting"), "--device", "cpu",
                                            "--image-size", "256", "--base-channels", "2", "--batch-size", "2",
                                            "--num-workers", "0", "--epochs", "1", "--max-validation-samples", "5"])
    row = read_history(run).iloc[0]
    count = sum(p.numel() for p in train_inpainting_autoencoder.InpaintingAutoencoder(2).parameters())
    block = console(capsys).split("Epoch 1/1", 1)[1]
    assert "Epoch 1/1" + block == expected_epoch(
        1, 1, count, row.train_objective, row.val_healthy_masked_l1) + saved(
            run, row, [("best_model.pt", "val_healthy_masked_l1")])


def test_restoration_console(tmp_path, monkeypatch, capsys):
    from src.autoencoders.restoration import train_retinal_restoration as restoration

    model = nn.Linear(1, 1)
    model.wdmt = False
    optimizer = torch.optim.SGD(model.parameters(), lr=.1)
    batches = BatchList([{"original": torch.ones(2, 1)}])
    batches.dataset = SimpleNamespace(set_epoch=lambda _: None)
    monkeypatch.setattr(restoration, "_update", lambda *a: .5)
    monkeypatch.setattr(restoration, "_selection", lambda *a: dict(
        clean_mse=.2, synthetic_balanced_mse=.3, selection_mse=.25))
    restoration._train(model, optimizer, batches, None, None, SimpleNamespace(epochs=3, patience=1, amp=False),
                       CPU, "fixture", tmp_path)
    rows = read_history(tmp_path)
    expected = expected_epoch(1, 3, 2, .5, .25) + saved(
        tmp_path, rows.iloc[0], [("best_model.pt", "selection_mse")])
    expected += "\n" + expected_epoch(2, 3, 2, .5, .25)
    expected += "Early stopping at epoch 2. Best selection_mse: 0.2500\n"
    assert console(capsys) == expected


def test_restoration_comparison_console(tmp_path, monkeypatch, capsys):
    from src.autoencoders.restoration import run_retinal_restoration_comparison as compare

    for name in ("synchronize", "empty_cache", "reset_peak_memory_stats"):
        monkeypatch.setattr(torch.cuda, name, lambda *a: None)
    for name in ("max_memory_reserved", "max_memory_allocated"):
        monkeypatch.setattr(torch.cuda, name, lambda *a: 0)
    monkeypatch.setattr(compare, "EPOCHS", 1)
    monkeypatch.setattr(compare, "TRAIN_EYES", 2)
    monkeypatch.setattr(compare, "BATCH_SIZE", 1)
    monkeypatch.setattr(compare, "_evaluate_epoch", lambda *a: None)
    monkeypatch.setattr(compare, "batch_arrays", lambda *a: torch.ones(1, 1))
    monkeypatch.setattr(compare, "gpu_batch", lambda batch, device: batch)
    model = nn.Linear(1, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.)
    monkeypatch.setattr(compare, "_model", lambda *a: (model, optimizer))

    def update(model, optimizer, batch, device):
        optimizer.zero_grad()
        model(batch).sum().backward()
        optimizer.step()
        return .25

    monkeypatch.setattr(compare, "_update", update)
    plan = SimpleNamespace(order=[0, 1], edits=None, digest="test")
    compare._run_model("A", tmp_path, None, None, [plan], None, None, "test", CPU)
    output = capsys.readouterr()
    assert "\rTraining:" in output.err and "2/2" in output.err
    assert output.out == ("Epoch 1/1\nTrainable parameters: 2\nTrain loss: 0.2500\n"
                          "A complete, all 1 bounded training epochs and all five snapshots.\n")
    assert (tmp_path / "A/checkpoints/epoch_01.pt").is_file()


def test_metric_update_console(tmp_path, monkeypatch, capsys):
    from src.classification.retinal_metric import train_retinal_metric as metric

    name = next(key for key, (_, objective) in metric.ARMS.items()
                if key not in metric.TUNE_ENCODER and objective != "cross_entropy" and key != "A")
    schedule = pd.DataFrame({"update": [1, 2]})
    model = nn.Linear(1, 1)
    model.encoder = SimpleNamespace(frozen_blocks=5)
    (tmp_path / "arms").mkdir()
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a: None)
    monkeypatch.setattr(metric, "EyeCache", lambda *a: None)
    monkeypatch.setattr(metric, "read_frame", lambda *a: schedule)
    monkeypatch.setattr(metric, "sha256_file", lambda *a: "fixture")
    monkeypatch.setattr(metric, "_make_model", lambda *a: model)
    monkeypatch.setattr(metric, "_optimizer", lambda *a: torch.optim.SGD(model.parameters(), lr=0.))
    hashes = iter([{"projection": "initial"}, {"projection": "trained"}])
    monkeypatch.setattr(metric, "_model_hashes", lambda model: next(hashes))
    monkeypatch.setattr(metric, "_batch", lambda *a: (torch.ones(2, 1),))
    monkeypatch.setattr(metric, "_update", lambda *a: {"loss": .375, "encoder_grad_l2": 0.})
    monkeypatch.setattr(metric, "_cuda_memory", lambda *_: {})
    metric._arm(tmp_path, name, {"warmup_updates": 1, "runtime": {"workers": 1}, "checkpoint_sha256": "fixture"},
                {"artifacts": {"batch_schedule.csv": "fixture"}, "updates": 2, "scope": "test"},
                CPU, {"selected_views": 2, "activation_checkpointing": False})
    assert capsys.readouterr().out == f"{name} | Update 1/2 | Train loss: 0.3750\n{name} | Update 2/2 | Train loss: 0.3750\n"
    assert (tmp_path / "arms" / name / "metric_model.pt").is_file()


def test_metric_long_and_locked_update_console(tmp_path, monkeypatch, capsys):
    from src.classification.retinal_metric import retinal_metric_long_training as long

    model = nn.Linear(1, 1)
    model.encoder = SimpleNamespace(frozen_blocks=5, freeze=lambda *_: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a: None)
    monkeypatch.setattr(long, "latest_checkpoint", lambda *a: None)
    monkeypatch.setattr(long, "_make_model", lambda *a: model)
    monkeypatch.setattr(long, "_optimizer", lambda *a: torch.optim.SGD(model.parameters(), lr=0.))
    monkeypatch.setattr(long, "make_scheduler", lambda optimizer, *_: torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda _: 1.))
    monkeypatch.setattr(long, "_model_hashes", lambda *a: {})
    monkeypatch.setattr(long, "_cuda_memory", lambda *a: {})
    monkeypatch.setattr(long, "verify_gradient_path", lambda *a, **kw: None)

    def update(model, optimizer, *a):
        optimizer.step()
        return {"loss": .625}

    monkeypatch.setattr(long, "_update_with_embedding_stats", update)
    monkeypatch.setattr(long, "_snapshot", lambda *_: {})
    settings = dict(checkpoint_every=1, head_only_updates=2, loss_ema_decay=.9, updates=2,
                    monitor_every=1, evaluate_at=[])
    arm = next(iter(long.ARMS))
    long._advance(tmp_path, arm, 2, settings, {"seed": 1}, None, None, None, None, None, "test", CPU,
                  stream=lambda *a: iter([(1, (torch.ones(2, 1),), 0.), (2, (torch.ones(2, 1),), 0.)]))
    assert capsys.readouterr().out == f"{arm} | Update 1/2 | Train loss: 0.6250\n{arm} | Update 2/2 | Train loss: 0.6250\n"


@pytest.mark.parametrize("experiment", [
    "lens_dual_tiny_5class_f2", "lens_dual_tiny_5class_kd_f2", "lens_dual_tiny_dr01_specialist",
])
def test_dual_and_routed_console(experiment, tmp_path, monkeypatch, capsys):
    from tests.classification.test_lens_dual import SmallDual

    class SmallSpecialist(grades.LensDR01Specialist):
        def __init__(self):
            nn.Module.__init__(self)
            self.global_branch = nn.Linear(4, 5).requires_grad_(False)
            self.detail_encoder = nn.Identity()
            self.correction = nn.Linear(4, 1)
            nn.init.zeros_(self.correction.bias)
            nn.init.zeros_(self.correction.weight)

        def _local(self, images, support):
            return self.correction(images).flatten(), None

    specialist = experiment == "lens_dual_tiny_dr01_specialist"
    cfg = replace(grades.FIVE_CLASS_CONFIGS[experiment], num_epochs=1, require_bf16=False)
    y = torch.arange(20) % 5
    x = torch.linspace(-1, 1, 80).reshape(20, 4)

    def loader(rows, split, config, **kw):
        if specialist:
            features = x if split == "train" else 3 * torch.eye(5)[y]
            items = [((a, b, torch.ones(1)), label)
                     for a, b, label in zip(features, x, y, strict=True)
                     if split != "train" or label < 2]
        else:
            features = x[:, :3]
            items = [((a, a), label) for a, label in zip(features, y, strict=True)]
        return DataLoader(items, batch_size=config.batch_size)

    monkeypatch.setattr(grades, "read_dataset", lambda *a, **kw: (roster(y).assign(split="train"), "test"))
    monkeypatch.setattr(grades, "create_dataloader", loader)
    monkeypatch.setattr(grades, "create_grade_model", lambda *a, **kw: SmallSpecialist() if specialist else SmallDual())
    monkeypatch.setattr(grades, "LENSDualNet", SmallDual)
    monkeypatch.setattr(grades, "load_specialist_source", lambda *a: {})
    monkeypatch.setattr(grades, "cache_specialist_validation", lambda *a: None)
    monkeypatch.setattr(grades, "load_distillation_teacher", lambda *a: (
        GradeDistillationLoss(nn.Linear(3, 5), cfg.kd_temperature, cfg.kd_weight), {"epoch": 1}))
    run = tmp_path / "routed"
    grades.run_five_class(run, experiment, config=cfg, pretrained=False)
    row = read_history(run).iloc[0]
    selectors = [("best_model.pt", cfg.checkpoint_monitor)]
    if specialist:
        count = 5
        loss = "train_dr01_bce"
        selectors.extend([("best_macro_f1_model.pt", "val_5class_macro_f1"),
                          ("best_tuned_f2_model.pt", "val_binary_tuned_f2"),
                          ("best_dr01_bce_model.pt", "val_dr01_bce"),
                          ("recommended_model.pt", "val_dr01_roc_auc")])
    else:
        count = 40
        loss = "train_total_loss"
        selectors.extend([("best_val_ce_model.pt", "val_5class_ce"), ("best_macro_f1_model.pt", "val_5class_macro_f1")])
    assert console(capsys, before=[f"Run directory: {run}"], after=["Training completed."]) == (
        grade_block(row, 1, count, loss) + saved(run, row, selectors))


def test_save_failure_never_reports_a_best_checkpoint(tmp_path, monkeypatch, capsys):
    from src.classification import grade_resume

    def fail(*args):
        raise OSError("test write failure")

    monkeypatch.setattr(grade_resume, "save_checkpoint", fail)
    with pytest.raises(OSError, match="test write failure"):
        grade_resume.publish_epoch(tmp_path, {"metrics": {"val_5class_macro_f1": .5}},
                                   {"best_model.pt": "val_5class_macro_f1"})
    assert capsys.readouterr().out == ""
