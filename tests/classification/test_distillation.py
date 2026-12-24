from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.classification import grade_resume, train_convnext_tiny_5class as training
from src.classification.checkpoint_selection import F2_MONITOR, GRADE_CE_MONITOR, MACRO_F1_MONITOR, TUNED_THRESHOLD
from src.classification.distillation import GradeDistillationLoss
from src.classification.evaluation import verify_checkpoint
from src.classification.lens_losses import LENSGradeLoss
from src.classification.presets import FIVE_CLASS_CONFIGS, LENS_V2_KD_EXPERIMENT, LENS_V2_KD_SNAPSHOT_EPOCHS
from src.classification.saved_run import evaluate_saved_run
from src.classification.training import train_one_epoch


class DistillationTest(unittest.TestCase):
    def test_loss_matches_kl_teacher_to_student_scaled_by_temperature_squared(self):
        labels = torch.tensor([1, 4])
        student = torch.tensor([[2., 1., 0., -1., -2.], [1., 2., 0., 1., 0.]], requires_grad=True)
        teacher = torch.tensor([[0., 3., 1., -1., -2.], [2., .5, 0., 1., 2.]], requires_grad=True)
        target = (teacher / 3).softmax(1)
        reference = (target * (target.log() - (student / 3).log_softmax(1))).sum(1).mean() * 9
        criterion = GradeDistillationLoss(nn.Identity(), 3, .5)
        total, ce, kd = criterion(student, labels, teacher)
        torch.testing.assert_close(kd, reference)
        torch.testing.assert_close(ce, F.cross_entropy(student, labels))
        torch.testing.assert_close(total, .5 * (ce + reference))
        total.backward()
        self.assertTrue(student.grad.isfinite().all() and student.grad.abs().sum() > 0)
        self.assertIsNone(teacher.grad)

    def test_accumulation_shares_normalized_images_and_leaves_teacher_frozen(self):
        device = torch.device("cpu")
        images = torch.arange(20, dtype=torch.float32).reshape(5, 4) / 20
        labels = torch.arange(5)
        teacher = nn.Sequential(nn.BatchNorm1d(4), nn.Dropout(.9), nn.Linear(4, 5))
        student = nn.Linear(4, 5)
        criterion = GradeDistillationLoss(teacher, 3, .5, ordinal_weight=.1).train()
        self.assertFalse(any(module.training for module in teacher.modules()))
        before_teacher = {key: value.clone() for key, value in teacher.state_dict().items()}
        before_student = student.weight.detach().clone()
        with torch.no_grad():
            logits = student(images)
            total, ce, kd, ordinal = criterion(logits, labels, teacher(images))
            torch.testing.assert_close(total, .5 * ce + .5 * kd + .1 * ordinal)
            torch.testing.assert_close(LENSGradeLoss(.1, 0, None)(logits, labels), ce + .1 * ordinal)
        seen_teacher, seen_student = [], []
        teacher.register_forward_pre_hook(lambda module, args: seen_teacher.append((args[0], torch.is_grad_enabled())))
        student.register_forward_pre_hook(lambda module, args: seen_student.append(args[0]))
        optimizer = torch.optim.AdamW(student.parameters(), lr=.01)
        stats = train_one_epoch(
            student, DataLoader(TensorDataset(images, labels), batch_size=3),
            criterion, optimizer, torch.amp.GradScaler(enabled=False), device, accumulation_steps=2,
        )
        self.assertEqual(len(seen_teacher), 2)
        for (teacher_input, grad_enabled), student_input in zip(seen_teacher, seen_student, strict=True):
            self.assertIs(teacher_input, student_input)
            self.assertFalse(grad_enabled)
        for key, expected in (
            ("train_ce_loss", ce), ("train_kd_loss", kd), ("train_ordinal_loss", ordinal), ("train_total_loss", total),
        ):
            self.assertAlmostEqual(stats[key], expected.item(), places=6)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in teacher.parameters()))
        for key, value in teacher.state_dict().items():
            torch.testing.assert_close(value, before_teacher[key], rtol=0, atol=0)
        self.assertTrue(all(p.grad.isfinite().all() for p in student.parameters()))
        self.assertFalse(torch.equal(before_student, student.weight))
        self.assertEqual({state["step"].item() for state in optimizer.state.values()}, {1})

    def test_kd_preset_inherits_training_baseline_and_disables_auxiliary_losses(self):
        baseline = FIVE_CLASS_CONFIGS["lens_tiny_5class_f2"]
        distillation = FIVE_CLASS_CONFIGS["lens_tiny_5class_kd_f2"]
        self.assertIsNone(baseline.kd_teacher_run)
        self.assertTrue(distillation.kd_teacher_run)
        self.assertEqual(replace(distillation, kd_teacher_run=None), baseline)
        self.assertEqual((distillation.kd_temperature, distillation.kd_weight), (3, .5))
        self.assertEqual((distillation.dr01_loss_weight, distillation.ordinal_loss_weight), (0, 0))
        ordinal = FIVE_CLASS_CONFIGS["lens_tiny_5class_kd_ordinal_f2"]
        self.assertEqual(ordinal.ordinal_loss_weight, .1)
        self.assertEqual(replace(ordinal, ordinal_loss_weight=0), distillation)

    def test_v2_kd_changes_only_the_reference_objective_and_adds_fixed_snapshots(self):
        baseline = FIVE_CLASS_CONFIGS["lens_v2_tiny_5class"]
        new = FIVE_CLASS_CONFIGS[LENS_V2_KD_EXPERIMENT]
        reference = FIVE_CLASS_CONFIGS["lens_tiny_5class_kd_f2"]
        self.assertEqual(new, replace(baseline, kd_teacher_run=reference.kd_teacher_run,
                                      kd_temperature=reference.kd_temperature, kd_weight=reference.kd_weight))
        self.assertEqual((new.batch_size, new.effective_batch_size, new.checkpoint_monitor), (16, 32, MACRO_F1_MONITOR))
        self.assertEqual(LENS_V2_KD_SNAPSHOT_EPOCHS, (20, 40, 60))

    def test_v2_kd_rejects_an_unpinned_teacher_checkpoint(self):
        with TemporaryDirectory() as work:
            directory = Path(work)
            metadata = {
                "training": {"model_name": "convnext_tiny", "training_mode": "full_finetune",
                             "preprocessing": "crop_clahe_resize", "image_size": 512, "batch_size": 15,
                             "classifier_dropout": .3},
                "target": "level", "classes": list(range(5)),
                "data": {"dataset": "clean_dataset", "split_sha256": "audit"},
            }
            (directory / "config.json").write_text(json.dumps(metadata), encoding="utf-8")
            (directory / "best_model.pt").write_bytes(b"unexpected checkpoint")
            config = replace(FIVE_CLASS_CONFIGS[LENS_V2_KD_EXPERIMENT], kd_teacher_run=str(directory))
            with patch.object(training.torch, "load") as deserialize:
                with self.assertRaisesRegex(ValueError, "pinned ConvNeXt-Tiny"):
                    training.load_distillation_teacher(config, "clean_dataset", "audit", torch.device("cpu"))
                deserialize.assert_not_called()

    def test_v2_kd_snapshot_is_repaired_and_survives_later_epochs(self):
        experiment = LENS_V2_KD_EXPERIMENT
        config = replace(FIVE_CLASS_CONFIGS[experiment], num_epochs=3, require_bf16=False, num_workers=0)
        dataset = TensorDataset(torch.linspace(-1, 1, 140).view(35, 4), torch.arange(35) % 5)
        manifest = pd.DataFrame({"split": ["train", "val"], "level": [0, 0]})

        def fake_loader(_rows, split, config, **kwargs):
            return DataLoader(dataset, batch_size=config.batch_size, shuffle=split == "train",
                              generator=torch.Generator().manual_seed(config.dataloader_seed))

        def fake_teacher(*args):
            return GradeDistillationLoss(nn.Linear(4, 5), config.kd_temperature, config.kd_weight), {"epoch": 4}

        with (TemporaryDirectory() as work, redirect_stdout(StringIO()) as stdout, redirect_stderr(StringIO()),
              patch.object(training, "read_dataset", return_value=(manifest, "audit")),
              patch.object(training, "create_dataloader", side_effect=fake_loader),
              patch.object(training, "create_grade_model", side_effect=lambda *a, **k: nn.Linear(4, 5)),
              patch.object(training, "load_distillation_teacher", side_effect=fake_teacher),
              patch.object(training, "LENS_V2_KD_SNAPSHOT_EPOCHS", (1, 3)),
              patch.object(training.torch.cuda, "is_available", return_value=False)):
            full, continued = (Path(work) / name for name in ("full", "continued"))
            training.run_five_class(full, experiment, config=config)
            with patch.object(grade_resume, "publish_snapshot", side_effect=InterruptedError):
                with self.assertRaises(InterruptedError):
                    training.run_five_class(continued, experiment, config=config)
            self.assertFalse((continued / "epoch_01.pt").exists())
            self.assertTrue(grade_resume.load_committed_epoch(continued)["snapshot"])
            training.run_five_class(continued, resume=True)
            self.assertNotIn("Train CE:", stdout.getvalue())
            self.assertNotIn(" | Train KD:", stdout.getvalue())
            self.assertNotIn("Saved epoch_02.pt", stdout.getvalue())
            self.assertEqual(sorted(p.name for p in continued.glob("epoch_*.pt")), ["epoch_01.pt", "epoch_03.pt"])
            history = pd.read_csv(continued / "history.csv", float_precision="round_trip")
            pd.testing.assert_frame_equal(history, pd.read_csv(full / "history.csv", float_precision="round_trip"))
            self.assertTrue(history.train_5class_ce.equals(history.train_ce_loss))
            self.assertTrue(history.train_kd_loss.notna().all())
            for epoch in (1, 3):
                first, second = [torch.load(root / f"epoch_{epoch:02d}.pt", weights_only=True) for root in (full, continued)]
                self.assertEqual(second["epoch"], epoch)
                self.assertNotIn("optimizer_state_dict", second)
                for key, tensor in first["model_state_dict"].items():
                    torch.testing.assert_close(tensor, second["model_state_dict"][key], rtol=0, atol=0)
            with patch.object(grade_resume, "save_checkpoint") as save:
                grade_resume.repair_epoch(continued, grade_resume.load_committed_epoch(continued))
                save.assert_not_called()

    def test_saved_standalone_student_can_select_the_distinct_f2_and_ce_epochs(self):
        experiment = "lens_tiny_5class_kd_f2"
        config = replace(FIVE_CLASS_CONFIGS[experiment], require_bf16=False, kd_teacher_run="absent_teacher")
        training = {
            "model_name": config.model_name, "training_mode": config.training_mode, "image_size": config.image_size,
            "preprocessing": config.preprocessing, "checkpoint_monitor": F2_MONITOR,
            "kd_teacher_run": config.kd_teacher_run,
        }
        meta = {
            "experiment": experiment, "run_id": "student", "training": training, "classes": list(range(5)),
            "target": "level", "loss": "GradeDistillationLoss", "amp_dtype": "float32", "pretrained_weights": None,
            "binary_threshold": .5, "checkpoint_monitor": F2_MONITOR, "min_specificity": .9,
            "secondary_checkpoint_monitor": GRADE_CE_MONITOR,
            "data": {"dataset": "clean_dataset", "split_manifest": "manifest.csv", "split_sha256": "hash"},
        }
        history = pd.DataFrame([
            {"epoch": 1, F2_MONITOR: .8, GRADE_CE_MONITOR: .5, TUNED_THRESHOLD: .7, "val_binary_tuned_specificity": .9},
            {"epoch": 2, F2_MONITOR: .7, GRADE_CE_MONITOR: .4, TUNED_THRESHOLD: .8, "val_binary_tuned_specificity": .95},
        ])
        rows = pd.DataFrame({"image": ["a", "b"], "level": [0, 1], "split": ["test", "test"]})
        logits = torch.tensor([[1., 0, 0, 0, 0], [1., 2., 0, 0, 0]])
        loader = DataLoader(TensorDataset(logits, torch.tensor([0, 1])))
        with TemporaryDirectory() as folder:
            path = Path(folder)
            images = path / "images"
            images.mkdir()
            for name in rows.image:
                (images / f"{name}.jpeg").touch()
            rows.to_csv(path / "trainLabels.csv", index=False)
            (path / "config.json").write_text(json.dumps(meta), encoding="utf-8")
            history.to_csv(path / "history.csv", index=False)
            for index, (monitor, filename) in enumerate(((F2_MONITOR, "best_model.pt"),
                                                        (GRADE_CE_MONITOR, "best_val_ce_model.pt"))):
                metrics = history.drop(columns="epoch").iloc[index].to_dict()
                ck = {
                    "experiment": experiment, "run_id": "student", "epoch": index + 1,
                    "checkpoint_monitor": monitor, f"best_{monitor}": metrics[monitor],
                    "metrics": metrics, "binary_decision_threshold": metrics[TUNED_THRESHOLD],
                    "model_state_dict": {}, "lens_model_settings": {},
                }
                torch.save(ck, path / filename)
                verify_checkpoint(ck, meta, config, history, "hash", True, use_best_val_ce=bool(index))
                with self.assertRaisesRegex(ValueError, "selection metric"):
                    verify_checkpoint(ck, meta, config, history, "hash", True, use_best_val_ce=not bool(index))
            with (patch("torch.cuda.is_available", return_value=False),
                  patch("src.classification.saved_run.read_run_split", return_value=(rows, "hash")),
                  patch("src.classification.saved_run.create_dataloader", return_value=loader),
                  patch("src.classification.train_convnext_tiny_5class.create_grade_model", return_value=nn.Identity()),
                  patch("src.classification.train_convnext_tiny_5class.load_distillation_teacher",
                        side_effect=AssertionError("Evaluation must not load a teacher."))):
                evaluate_saved_run(path, images_dir=images)
                evaluate_saved_run(path, images_dir=images, use_best_val_ce=True)
            primary = pd.read_csv(path / "test_results.csv").iloc[0]
            secondary = pd.read_csv(path / "test_results_best_val_ce.csv").iloc[0]
        self.assertEqual((primary["checkpoint_epoch"], secondary["checkpoint_epoch"]), (1, 2))
        self.assertEqual((primary["test_binary_tuned_threshold"], secondary["test_binary_tuned_threshold"]), (.7, .8))
        self.assertEqual((primary["test_binary_tuned_tp"], secondary["test_binary_tuned_tp"]), (1, 0))
