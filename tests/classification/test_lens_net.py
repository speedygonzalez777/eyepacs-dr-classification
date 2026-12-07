import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.classification.grade_metrics import dr01_metrics
from src.classification.lens_losses import LENSGradeLoss
from src.classification.train_convnext_tiny_5class import create_grade_model
from src.classification.presets import LENS_CONFIGS
from src.classification.training import train_one_epoch


class LENSNetTest(unittest.TestCase):
    def test_variant_and_ablation_shapes(self):
        for experiment, config in LENS_CONFIGS.items():
            with self.subTest(experiment=experiment), torch.device("meta"):
                model = create_grade_model(False, model_name=config.model_name, config=config).eval()
                self.assertEqual(model(torch.empty(1, 3, 512, 512)).shape, (1, 5))
                self.assertEqual(len(model.stages[0][0].depthwise), len(config.lens_kernel_sizes))
                self.assertEqual(model.fusion is not None, config.lens_nested_fusion)
                if model.fusion is not None:
                    self.assertEqual(len(model.fusion.attention), 2 if config.lens_spatial_attention else 0)

    def test_optional_objectives_match_probability_definitions(self):
        logits = torch.tensor([[2., 1., 0., -1., -2.], [1., 2., 0., 1., 0.], [0., 0., 1., 0., 2.]])
        grades = torch.tensor([0, 1, 4])
        counts = [15, 2, 1, 1, 1]
        ce = F.cross_entropy(logits, grades)
        probs = logits.softmax(1)
        ordinal = F.binary_cross_entropy(
            torch.stack([probs[:, k:].sum(1) for k in range(1, 5)], dim=1),
            (grades[:, None] >= torch.arange(1, 5)).float(),
        )
        balanced = F.binary_cross_entropy_with_logits(
            logits[:2, 1] - logits[:2, 0], grades[:2].float(),
            weight=torch.tensor([20 / 30, 20 / 4]), reduction="sum",
        ) / len(grades)
        for ordinal_weight, dr01_weight in ((0, 0), (0.2, 0), (0, 0.3), (0.2, 0.3)):
            criterion = LENSGradeLoss(ordinal_weight, dr01_weight, counts)
            torch.testing.assert_close(criterion(logits, grades), ce + ordinal_weight * ordinal + dr01_weight * balanced)

        extreme = torch.tensor([[1000., -1000., -1000., -1000., 1000.]], requires_grad=True)
        grade4 = torch.tensor([4])
        torch.testing.assert_close(LENSGradeLoss(0, 1, counts)(extreme, grade4), F.cross_entropy(extreme, grade4))
        loss = LENSGradeLoss(1, 1, counts)(extreme, grade4)
        loss.backward()
        self.assertTrue(loss.isfinite() and extreme.grad.isfinite().all())
        with self.assertRaisesRegex(ValueError, "both DR0 and DR1"):
            LENSGradeLoss(0, 1, [5, 0, 0, 0, 0])

    def test_thresholds_exclude_validation_ties_and_stay_fixed_on_test(self):
        targets = np.array([0] * 20 + [1, 1, 4])
        margins = np.array([0.] * 17 + [1., 1., 2., 1., 3., 10.])
        val = dr01_metrics(targets, margins, "val")
        for specificity in (90, 95):
            suffix = f"at_specificity_{specificity}"
            threshold = val[f"val_dr01_threshold_{suffix}"]
            self.assertEqual(threshold, 1)
            self.assertEqual(val[f"val_dr0_specificity_{suffix}"], 0.95)
            self.assertEqual(val[f"val_dr1_recall_{suffix}"], 0.5)
        test = dr01_metrics(np.array([0, 1]), np.array([5., 4.]), "test", {90: 1., 95: 1.})
        self.assertEqual(test["test_dr0_specificity_at_specificity_90"], 0)
        self.assertEqual(test["test_dr1_recall_at_specificity_90"], 1)
        self.assertIsNone(dr01_metrics(np.array([0]), np.array([1.]), "val")["val_dr01_roc_auc"])

    def test_accumulation_matches_large_batches_including_short_update(self):
        device = torch.device("cpu")
        generator = torch.Generator().manual_seed(7)
        dataset = TensorDataset(torch.randn(11, 3, generator=generator), torch.arange(11) % 5)
        reference = nn.Linear(3, 5)
        accumulated = nn.Linear(3, 5)
        accumulated.load_state_dict(reference.state_dict())
        criterion = LENSGradeLoss(0.1, 0.1, [3, 2, 2, 2, 2])
        for model, batch, steps in ((reference, 8, 1), (accumulated, 2, 4)):
            train_one_epoch(model, DataLoader(dataset, batch_size=batch), criterion,
                            torch.optim.SGD(model.parameters(), lr=0.1), torch.amp.GradScaler(enabled=False),
                            device, accumulation_steps=steps)
        for left, right in zip(reference.parameters(), accumulated.parameters(), strict=True):
            torch.testing.assert_close(left, right)
