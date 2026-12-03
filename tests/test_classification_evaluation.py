import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts.train_convnext_tiny_5class import evaluate_grades
from scripts.train_transfer_learning import TrainingConfig, evaluate, evaluate_saved_run
from src.evaluation import TEST_SIZE, verify_checkpoint, verify_split
from src.eyepacs_paths import REFERENCE_SPLIT, REFERENCE_SPLIT_SHA256


class ClassificationEvaluationTest(unittest.TestCase):
    def test_grade_metrics_and_aggregated_binary_metrics(self):
        labels = torch.arange(5)
        logits = torch.eye(5) * 8
        loader = DataLoader(TensorDataset(logits, labels), batch_size=3)
        scores = evaluate_grades(nn.Identity(), loader, torch.device("cpu"), split="test")
        for key in ("test_5class_accuracy", "test_5class_macro_f1", "test_binary_roc_auc", "test_binary_f1"):
            self.assertEqual(scores[key], 1)
        self.assertAlmostEqual(scores["test_5class_ce"], nn.functional.cross_entropy(logits, labels).item(), places=6)
        probabilities = logits.softmax(1)[:, 1:].sum(1)
        expected = nn.functional.binary_cross_entropy(probabilities, labels.gt(0).float())
        self.assertAlmostEqual(scores["test_binary_bce"], expected.item(), places=6)
        self.assertEqual(scores["test_grade_4_pred_4"], 1)

    def test_binary_metrics_weight_the_last_batch_correctly(self):
        logits = torch.tensor([[-2.0], [1.0], [4.0]])
        labels = torch.tensor([0.0, 0.0, 1.0])
        loader = DataLoader(TensorDataset(logits, labels), batch_size=2)
        loss, scores = evaluate(nn.Identity(), loader, nn.BCEWithLogitsLoss(), torch.device("cpu"))
        self.assertAlmostEqual(loss, nn.functional.binary_cross_entropy_with_logits(logits[:, 0], labels).item())
        self.assertEqual((scores["tn"], scores["fp"], scores["fn"], scores["tp"]), (1, 1, 0, 1))

    def test_grade_argmax_and_aggregated_dr_can_disagree(self):
        probs = torch.tensor([[0.40, 0.20, 0.15, 0.15, 0.10], [0.70, 0.10, 0.08, 0.07, 0.05]])
        loader = DataLoader(TensorDataset(probs.log(), torch.tensor([1, 0])), batch_size=2)
        scores = evaluate_grades(nn.Identity(), loader, torch.device("cpu"), split="test")
        self.assertEqual(scores["test_grade_1_pred_0"], 1)
        self.assertEqual(scores["test_binary_tp"], 1)
        self.assertEqual(scores["test_binary_tn"], 1)

    def test_holdout_and_manifest_integrity(self):
        rows, _ = verify_split(REFERENCE_SPLIT, REFERENCE_SPLIT_SHA256)
        self.assertEqual(rows["split"].eq("test").sum(), TEST_SIZE)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "split.csv"
            rows.drop(index=rows.index[rows["split"].eq("test")][0]).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "checksum"):
                verify_split(path, REFERENCE_SPLIT_SHA256)
            with self.assertRaisesRegex(ValueError, "cohort"):
                verify_split(path)

    def test_bad_checkpoint_is_rejected(self):
        config = TrainingConfig()
        checkpoint = {
            "epoch": 1, "best_val_roc_auc": 0.9, "run_id": "id", "experiment": "name",
            "model_name": config.model_name, "training_mode": config.training_mode,
            "preprocessing": config.preprocessing, "image_size": config.image_size,
            "batch_size": config.batch_size,
        }
        metadata = {"run_id": "id", "experiment": "name"}
        history = pd.DataFrame([{"epoch": 1, "val_roc_auc": 0.9}])
        verify_checkpoint(checkpoint, metadata, config, history, "hash", False)
        for key, value in (("preprocessing", "crop_resize"), ("epoch", 2), ("run_id", "other")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_checkpoint({**checkpoint, key: value}, metadata, config, history, "hash", False)

    def test_existing_result_is_never_overwritten(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test_results.csv"
            path.write_text("existing", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                evaluate_saved_run(Path(directory))
            self.assertEqual(path.read_text(encoding="utf-8"), "existing")
