import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import fbeta_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.classification.binary_operating_points import (
    MAX_BINARY_THRESHOLD, binary_operating_metrics, f2_from_counts, optimize_binary_threshold,
)
from src.classification.checkpoint_selection import BCE_MONITOR, F2_MONITOR, TUNED_THRESHOLD, CheckpointSelection
from src.classification.evaluation import verify_checkpoint
from src.classification.presets import FIVE_CLASS_CONFIGS, LENS_F2_CONFIGS
from src.classification.saved_run import evaluate_saved_run
from src.classification.train_convnext_tiny_5class import evaluate_grades, warmup_cosine
from src.classification.train_transfer_learning import main
from src.classification.training_config import TrainingConfig


class OperatingPointTest(unittest.TestCase):
    def test_f2_formula_and_zero_denominator(self):
        labels = [1, 1, 1, 0, 0, 0, 0]
        decisions = [1, 1, 0, 1, 1, 0, 0]
        self.assertAlmostEqual(f2_from_counts(2, 2, 1), fbeta_score(labels, decisions, beta=2))
        self.assertEqual(f2_from_counts(0, 0, 0), 0)
        self.assertEqual(f2_from_counts(0, 0, 3), 0)

    def test_optimizer_matches_exhaustive_search_with_ties(self):
        labels = np.array([0, 0, 0, 1, 1, 1, 0, 0, 1, 0])
        scores = np.array([1., .6, .6, .92, .6, .51, .51, .51, .49, .31])
        candidates = [*np.unique(scores), MAX_BINARY_THRESHOLD]
        points = [binary_operating_metrics(labels, scores, threshold) for threshold in candidates]
        order = np.random.default_rng(42).permutation(len(scores))
        for objective in ("f1", "f2", "recall"):
            for minimum in (0, .5, .9, 1):
                with self.subTest(objective=objective, minimum=minimum):
                    expected = max(
                        (m for m in points if m["specificity"] >= minimum),
                        key=lambda m: (m[objective], m["specificity"], m["recall"], m["threshold"]),
                    )
                    actual = optimize_binary_threshold(labels[order], scores[order],
                                                       objective=objective, min_specificity=minimum)
                    self.assertEqual(actual, expected)

    def test_exact_specificity_boundary_and_all_negative_candidate(self):
        point = optimize_binary_threshold([0] * 10 + [1], [.8] + [.3] * 9 + [.7], min_specificity=.9)
        self.assertEqual((point["threshold"], point["specificity"], point["recall"]), (.7, .9, 1))
        labels = np.array([0, 1])
        scores = np.array([1., 1.], dtype=np.float32)
        point = optimize_binary_threshold(labels, scores, min_specificity=1)
        self.assertEqual((point["threshold"], point["f2"]), (MAX_BINARY_THRESHOLD, 0))
        self.assertEqual(binary_operating_metrics(labels, scores, point["threshold"]), point)
        with self.assertRaisesRegex(ValueError, "both DR-negative and DR-positive"):
            optimize_binary_threshold([0, 0], [.2, .5])

    def test_tied_f2_prefers_higher_specificity(self):
        point = optimize_binary_threshold([1, 1] + [0] * 8, [.9, .5] + [.5] * 8)
        self.assertEqual((point["threshold"], point["specificity"], point["recall"]), (.9, 1, .5))


class CheckpointSelectionTest(unittest.TestCase):
    def test_checkpoint_retains_first_tie_and_saves_real_improvements_below_min_delta(self):
        selector = CheckpointSelection(F2_MONITOR, .001, 12, 5)
        self.assertEqual(selector.update(.7, 1), (True, False))
        self.assertEqual(selector.update(.7, 2), (False, False))
        self.assertEqual(selector.update(.7004, 6), (True, False))
        self.assertEqual(selector.stale_epochs, 1)
        self.assertEqual(selector.update(.7011, 7), (True, False))
        self.assertEqual(selector.stale_epochs, 0)
        self.assertEqual(selector.best, .7011)

    def test_early_stopping_waits_until_warmup_and_stops_on_twelfth_stale_epoch(self):
        selector = CheckpointSelection(F2_MONITOR, .001, 12, 5)
        self.assertEqual(selector.update(.7, 1), (True, False))
        for epoch in range(2, 17):
            self.assertEqual(selector.update(.7, epoch), (False, False))
            self.assertEqual(selector.stale_epochs, max(0, epoch - 5))
        self.assertEqual(selector.update(.7001, 17), (True, True))

    def test_legacy_config_and_checkpoint_keep_bce_minimization(self):
        old = TrainingConfig(**{"model_name": "convnext_tiny", "early_stopping_patience": 4})
        self.assertEqual(old.checkpoint_monitor, BCE_MONITOR)
        for experiment in ("convnext_tiny_5class", "convnextv2_pico_5class", "lens_tiny_5class"):
            self.assertEqual(FIVE_CLASS_CONFIGS[experiment].checkpoint_monitor, BCE_MONITOR)
        selector = CheckpointSelection(BCE_MONITOR, .001, 4, 0)
        self.assertEqual(selector.update(.4, 1), (True, False))
        self.assertEqual(selector.update(.3995, 2), (True, False))
        self.assertEqual(selector.update(.41, 3), (False, False))
        verify_checkpoint(
            {"run_id": "id", "experiment": "old", "epoch": 1, "best_val_binary_bce": .4,
             "metrics": {"val_binary_bce": .4}},
            {"run_id": "id", "experiment": "old"}, old, pd.DataFrame([{"epoch": 1, "val_binary_bce": .4}]),
            "hash", True,
        )

    def test_f2_presets_horizon_and_independent_overrides(self):
        baseline = LENS_F2_CONFIGS["lens_tiny_5class_f2"]
        self.assertEqual((baseline.num_epochs, baseline.batch_size, baseline.effective_batch_size), (120, 16, 32))
        self.assertEqual((baseline.warmup_epochs, baseline.early_stopping_patience), (5, 12))
        self.assertTrue(baseline.require_bf16)
        self.assertEqual(warmup_cosine(120, 5, 120), 0)
        self.assertGreater(warmup_cosine(60, 5, 120), .5)
        args = ["train", "--experiment", "lens_tiny_5class_both_losses_f2", "--no-clahe",
                "--dr01-loss-weight", "0", "--min-specificity", ".95", "--early-stopping-min-delta", ".002"]
        with patch("sys.argv", args), patch("src.classification.train_convnext_tiny_5class.run_five_class") as train:
            main()
        config = train.call_args.kwargs["config"]
        self.assertEqual((config.preprocessing, config.dr01_loss_weight, config.ordinal_loss_weight),
                         ("crop_resize", 0, .1))
        self.assertEqual((config.checkpoint_monitor, config.min_specificity, config.min_delta_f2),
                         (F2_MONITOR, .95, .002))
        with patch("sys.argv", args + ["--batch-size", "32"]), patch("sys.stderr"), self.assertRaises(SystemExit):
            main()

    def test_saved_run_reuses_validation_threshold_on_separate_inputs(self):
        device = torch.device("cpu")
        val_loader = DataLoader(TensorDataset(torch.tensor([[1., 0, 0, 0, 0], [1., 3., 0, 0, 0]]),
                                             torch.tensor([0, 1])))
        evaluation_loader = DataLoader(TensorDataset(torch.tensor([[1., 5., 0, 0, 0], [1., 2., 0, 0, 0]]),
                                                    torch.tensor([0, 1])))
        val = evaluate_grades(nn.Identity(), val_loader, device, min_specificity=.9)
        self.assertEqual(val[F2_MONITOR], 1)
        experiment = "lens_tiny_5class_f2"
        training = {
            "model_name": "lens_tiny", "training_mode": "from_scratch", "checkpoint_monitor": F2_MONITOR,
            "image_size": 512, "preprocessing": "crop_clahe_resize",
        }
        config = TrainingConfig(**training)
        history = pd.DataFrame([{"epoch": 1, **val}])
        metadata = {
            "experiment": experiment, "run_id": "run", "training": training, "classes": list(range(5)),
            "target": "level", "loss": "CrossEntropyLoss", "amp_dtype": "float32", "pretrained_weights": None,
            "binary_threshold": .5, "checkpoint_monitor": F2_MONITOR, "min_specificity": .9,
            "data": {"dataset": "clean_dataset", "split_manifest": "manifest.csv", "split_sha256": "hash"},
        }
        checkpoint = {
            "experiment": experiment, "run_id": "run", "epoch": 1, "metrics": val, "lens_model_settings": {},
            "binary_decision_threshold": val[TUNED_THRESHOLD], "best_val_binary_tuned_f2": val[F2_MONITOR],
            "model_state_dict": {},
        }
        for wrong in (.5, float("nan")):
            with self.assertRaisesRegex(ValueError, "saved binary operating point"):
                verify_checkpoint({**checkpoint, "binary_decision_threshold": wrong}, metadata, config,
                                  history, "hash", True)
        with TemporaryDirectory() as folder:
            path = Path(folder)
            images = path / "images"
            images.mkdir()
            rows = pd.DataFrame({"image": ["a", "b"], "level": [0, 1], "split": ["test", "test"]})
            for image in rows.image:
                (images / f"{image}.jpeg").touch()
            rows.to_csv(path / "trainLabels.csv", index=False)
            (path / "config.json").write_text(json.dumps(metadata), encoding="utf-8")
            history.to_csv(path / "history.csv", index=False)
            torch.save(checkpoint, path / "best_model.pt")
            with (patch("torch.cuda.is_available", return_value=False),
                  patch("src.classification.saved_run.read_run_split", return_value=(rows, "hash")),
                  patch("src.classification.saved_run.create_dataloader", return_value=evaluation_loader),
                  patch("src.classification.train_convnext_tiny_5class.create_grade_model", return_value=nn.Identity())):
                evaluate_saved_run(path, images_dir=images)
            result = pd.read_csv(path / "test_results.csv", float_precision="round_trip").iloc[0]
        self.assertEqual(result["test_binary_tuned_threshold"], val[TUNED_THRESHOLD])
        self.assertEqual((result["test_binary_tp"], result["test_binary_tuned_tp"]), (1, 0))
        self.assertEqual(result["test_binary_tuned_fp"], 1)
        with self.assertRaisesRegex(ValueError, "only allowed on validation"):
            evaluate_grades(nn.Identity(), evaluation_loader, device, split="test", min_specificity=.9)
