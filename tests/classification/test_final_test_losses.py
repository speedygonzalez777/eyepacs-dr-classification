import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from src.classification.final_test_backfill import validation_values
from src.classification.final_test_evaluation import COLUMNS
from src.classification import final_test_inventory
from src.classification.final_test_replay import endpoint_loss, grading_report
from src.classification.training_config import DR2PLUS_TARGET


def test_legacy_inventory_does_not_replay_dr2plus_runs(tmp_path, monkeypatch):
    registry = tmp_path / "registry.csv"
    registry.write_text("run_path\n", encoding="utf-8")
    monkeypatch.setattr(final_test_inventory, "REGISTRY", registry)
    run = "results/classification/from_scratch/lens_tiny/lens_v1_tiny_dr2plus/fixture"
    files = SimpleNamespace(files={f"{run}/config.json"},
                            json=lambda path: ({"target": DR2PLUS_TARGET}, str(path)))
    assert final_test_inventory.discover(files) == ([], [run])


class FinalTestLosses(unittest.TestCase):
    def test_grade_report_includes_unweighted_losses(self):
        labels = np.array([0, 1, 2, 3, 4, 0])
        logits = torch.tensor([[2., 1., 0., -1., -2.],
                               [0., 2., 1., -1., -2.],
                               [0., 1., 2., -2., -1.],
                               [0., -1., 1., 2., -2.],
                               [2., -1., 1., -2., 0.],
                               [-1., 2., 1., -2., 0.]], dtype=torch.float64)
        operating = {"binary": .3, "pair": {90: .25, 95: .5}}
        report = grading_report(logits, labels, operating)
        expected = endpoint_loss(logits, labels, True)
        for key, value in expected.items():
            self.assertIn(key, COLUMNS)
            self.assertEqual(value, report[key])
        y = torch.tensor(labels)
        self.assertAlmostEqual(report["loss"], F.cross_entropy(logits, y).item())
        binary_probability = logits.softmax(1)[:, 1:].sum(1)
        self.assertAlmostEqual(report["binary_bce"], F.binary_cross_entropy(binary_probability, (y > 0).double()).item())

    def test_binary_endpoint_has_only_unweighted_bce(self):
        logits = torch.tensor([-4., 1., -1., 3.], dtype=torch.float64)
        labels = np.array([0, 1, 2, 4])
        report = endpoint_loss(logits, labels, False)
        self.assertEqual(report["loss"], report["binary_bce"])
        self.assertNotIn("5class_ce", report)
        self.assertAlmostEqual(report["loss"], F.binary_cross_entropy_with_logits(
            logits, torch.tensor([0., 1., 1., 1.], dtype=logits.dtype)).item())

    def test_validation_retains_operating_points_separately(self):
        history = {"val_dr01_roc_auc": ".85", "val_unweighted_bce": ".42", "val_weighted_bce": ".71",
                   "val_binary_fixed_tn": "11", "val_binary_fixed_fp": "1",
                   "val_binary_fixed_fn": "3", "val_binary_fixed_tp": "5",
                   "val_binary_tuned_threshold": ".32", "val_binary_tuned_tn": "10",
                   "val_binary_tuned_fp": "2", "val_binary_tuned_fn": "2", "val_binary_tuned_tp": "6"}
        scores = validation_values(history, False)
        self.assertEqual(scores["val_binary_threshold"], .5)
        self.assertEqual(scores["val_binary_tuned_threshold"], ".32")
        self.assertEqual(scores["val_binary_bce"], ".42")
        self.assertAlmostEqual(scores["val_binary_accuracy"], .8)
        self.assertAlmostEqual(scores["val_binary_tuned_f2"], 30 / 40)
