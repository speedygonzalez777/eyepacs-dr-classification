import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from src.classification import training_progress
from src.classification.detail_multitask import DetailLogits, MultitaskLoss
from src.classification.train_detail_multitask import train_multitask_epoch
from src.classification.training import train_one_epoch


class SharedProgressTests(unittest.TestCase):
    def test_both_training_paths_report_each_physical_batch(self):
        torch.manual_seed(42)
        device = torch.device("cpu")
        x = torch.randn(5, 2)
        standard = nn.Linear(2, 2)
        standard_loader = DataLoader(TensorDataset(x, torch.arange(5) % 2), batch_size=2)

        class TwoHeads(nn.Linear):
            def forward_heads(self, images, _):
                return DetailLogits(*self(images).T)

        multitask = TwoHeads(2, 2)
        multitask_loader = [((x[i:i+2], x[i:i+2]), torch.arange(i, min(i + 2, 5)), ())
                            for i in range(0, 5, 2)]
        bars = []
        output = io.StringIO()

        def capture_bar(**kwargs):
            bar = tqdm(file=output, mininterval=0, **kwargs)
            bars.append(bar)
            return bar

        with patch.object(training_progress, "tqdm", side_effect=capture_bar):
            old_loss = train_one_epoch(
                standard, standard_loader, nn.CrossEntropyLoss(), torch.optim.SGD(standard.parameters(), lr=.01),
                torch.amp.GradScaler(enabled=False), device, accumulation_steps=2,
            )
            metrics = train_multitask_epoch(
                multitask, multitask_loader, MultitaskLoss([1] * 5), torch.optim.SGD(multitask.parameters(), lr=.01),
                device, None, None, accumulation=2,
            )
        self.assertEqual([(bar.n, bar.total, bar.desc) for bar in bars], [(3, 3, "Training")] * 2)
        for bar, loss in zip(bars, (old_loss, metrics[1] + .5 * metrics[3]), strict=True):
            self.assertEqual(bar.postfix, f"train_loss={loss:.4f}")
        self.assertTrue(np.isfinite(metrics).all())
        self.assertIn("it/s", output.getvalue())
        self.assertIn("<00:00", output.getvalue())

    def test_five_class_kd_reference_console(self):
        # First epoch of the archived lens_tiny_5class_kd_f2 history.
        scores = {
            "train_total_loss": 1.0270387, "train_ce_loss": .9023974, "train_kd_loss": 1.1516800,
            "val_5class_ce": .8850098, "val_binary_bce": .5776830, "val_binary_roc_auc": .6224091,
            "val_binary_pr_auc": .3845239, "val_binary_balanced_accuracy": .5108231, "val_binary_precision": .7380952,
            "val_binary_recall": .0248996, "val_binary_specificity": .9967465, "val_binary_f1": .0481740,
            "val_binary_f2": .0308642, "val_5class_accuracy": .7321660, "val_5class_macro_f1": .1759438,
            "val_binary_tn": 3370, "val_binary_fp": 11, "val_binary_fn": 1214, "val_binary_tp": 31,
            "val_binary_tuned_threshold": .2732490599155426, "val_binary_tuned_f2": .2381805,
            "val_binary_tuned_recall": .2136546, "val_binary_tuned_specificity": .9000296,
            "val_5class_qwk": .0163936,
        }
        expected = [
            "Train loss: 1.0270", "Val loss: 0.8850", "Binary val loss: 0.5777",
            "ROC-AUC: 0.6224 | PR-AUC: 0.3845 | Balanced acc: 0.5108 | Precision: 0.7381 | "
            "Recall: 0.0249 | Specificity: 0.9967 | F1: 0.0482 | F2: 0.0309",
            "5-class accuracy: 0.7322 | Macro F1: 0.1759",
            "TN: 3370.0000 | FP: 11.0000 | FN: 1214.0000 | TP: 31.0000",
            "Tuned threshold: 0.27324906 | F2: 0.2382 | Recall: 0.2137 | Specificity: 0.9000",
        ]
        output = io.StringIO()
        with redirect_stdout(output):
            training_progress.report_epoch_start(1, 120, 4_874_625)
            training_progress.report_five_class_metrics(scores)
            training_progress.report_checkpoint("run/best_model.pt", "val_binary_tuned_f2", .2381805)
            training_progress.report_early_stopping("val_binary_tuned_f2", epoch=77, best=.2381805)
        self.assertEqual(output.getvalue().splitlines(), [
            "Epoch 1/120", "Trainable parameters: 4,874,625", *expected,
            "Saved best checkpoint (val_binary_tuned_f2: 0.2382): run/best_model.pt",
            "Early stopping at epoch 77. Best val_binary_tuned_f2: 0.2382",
        ])
        ce_scores = {key: value for key, value in scores.items() if not key.startswith("train_")}
        output = io.StringIO()
        with redirect_stdout(output):
            training_progress.report_five_class_metrics({**ce_scores, "train_5class_ce": .9023974})
        self.assertEqual(output.getvalue().splitlines(), ["Train loss: 0.9024", *expected[1:]])
