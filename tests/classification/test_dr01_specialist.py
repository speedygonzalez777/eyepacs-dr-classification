from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from src.classification.checkpoint_selection import DR01_AUC_MONITOR, DR01_BCE_MONITOR, F2_MONITOR, MACRO_F1_MONITOR
from src.classification.dr01_specialist import (
    DR01SpecialistLoss, LensDR01Specialist, SPECIALIST_EXPERIMENT, fuse_dr01,
)
from src.classification.dual_data import SpecialistEyePACSDataset, augment_pair, specialist_normalize
from src.classification.evaluation import verify_checkpoint
from src.classification.presets import FIVE_CLASS_CONFIGS


class DR01SpecialistTest(TestCase):
    def test_log_space_fusion_only_changes_dr01_mass(self):
        logits = torch.tensor([[2., 1., 0., -1., -2.], [1000., -1000., 500., 200., -10.]])
        initial = logits.softmax(1)
        fused = fuse_dr01(logits, torch.tensor([.9, -2000.])).exp()
        torch.testing.assert_close(fused.sum(1), torch.ones(2))
        torch.testing.assert_close(fused[:, :2].sum(1), initial[:, :2].sum(1))
        torch.testing.assert_close(fused[:, 2:], initial[:, 2:])
        torch.testing.assert_close(fuse_dr01(logits, torch.zeros(2)).exp(), initial)
        self.assertTrue(fuse_dr01(logits, torch.zeros(2)).isfinite().all())

    def test_conditional_routing_skips_local_and_strict_can_differ_from_argmax(self):
        model = LensDR01Specialist(nn.Identity()).eval()
        logits = torch.tensor([[.41, .20, .38, .005, .005], [.10, .15, .65, .05, .05]]).log()
        detail = torch.tensor([[0.], [1.]])
        delta = (logits[0, 0] - logits[0, 1]).reshape(1)
        with patch.object(model, "_local", return_value=(delta, None)) as local:
            untouched = model(logits[1:], detail[1:], mode="conditional")
            local.assert_not_called()
            torch.testing.assert_close(untouched.exp(), logits[1:].exp())
            conditional = model(logits, detail, mode="conditional")
            self.assertEqual(local.call_args.args[0].tolist(), [[0.]])
            self.assertEqual(conditional.argmax(1).tolist(), [2, 2])
            strict = model(logits, detail, mode="strict")
            self.assertTrue(strict[0] < 2)
            self.assertEqual(strict[1].item(), 2)
        with patch.object(model, "_local", return_value=(torch.cat((delta, delta)), torch.ones(2, 1))):
            full = model.forward_heads(logits, detail)
            self.assertEqual(full.routed.tolist(), [True, False])
            torch.testing.assert_close(full.conditional, conditional)
            self.assertEqual(full.strict_labels.tolist(), strict.tolist())
            with patch.object(model, "global_logits", side_effect=AssertionError("cache ran global model")):
                cached = model.heads_from_logits(logits, detail)
            for result, expected in zip(cached, full, strict=True):
                torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_packed_views_and_photometry_match_the_previous_loader(self):
        rng = np.random.default_rng(42)
        views = (rng.integers(0, 256, (32, 32, 3), dtype=np.uint8),
                 rng.integers(0, 256, (48, 48, 3), dtype=np.uint8),
                 rng.random((48, 48)) > .2)
        for seed in range(10):
            rand_state = np.random.get_state()
            np.random.seed(seed)
            usual = augment_pair(*views)
            np.random.seed(seed)
            packed = augment_pair(*views, use_lut=True)
            np.random.set_state(rand_state)
            for legacy, optimized in zip(usual, packed, strict=True):
                np.testing.assert_array_equal(legacy, optimized)
        mean = torch.tensor([.485, .456, .406]).reshape(3, 1, 1)
        std = torch.tensor([.229, .224, .225]).reshape(3, 1, 1)
        data = torch.from_numpy(views[0]).unsqueeze(0)
        torch.testing.assert_close(specialist_normalize(data, mean, std),
                                   (data.permute(0, 3, 1, 2).float() / 255 - mean) / std, rtol=0, atol=0)

    def test_cache_aligns_by_id_and_leaves_global_images_unread(self):
        rows = pd.DataFrame({"image": ["b", "a"], "split": ["val", "val"], "level": [1, 0]})
        scores = {"a": torch.ones(5), "b": torch.zeros(5)}
        kwargs = dict(labels_df=rows, images_dir=".", use_grade_labels=True, detail_size=768,
                      frozen_logits=scores, include_names=True)
        loader = SpecialistEyePACSDataset(**kwargs)
        detail = np.zeros((768, 768, 3), dtype=np.uint8)
        support = np.ones((768, 768), dtype=bool)
        with (patch.object(loader, "_read_detail", return_value=(detail, support)),
              patch("cv2.imread", side_effect=AssertionError("decoded a cached global view"))):
            (buffer, local, _), label, name = loader[0]
            self.assertTrue(torch.equal(buffer, scores["b"]))
            self.assertEqual((local.dtype, label.item(), name), (torch.uint8, 1, "b.jpeg"))
        with self.assertRaisesRegex(ValueError, "deterministic validation"):
            SpecialistEyePACSDataset(**kwargs, use_augmentations=True)

    def test_frozen_batchnorm_and_detail_gradients_after_zero_head_update(self):
        torch.manual_seed(8)
        global_branch = nn.Sequential(nn.BatchNorm1d(5), nn.Linear(5, 5))
        model = LensDR01Specialist(global_branch, dropout=0).train()
        before = {key: tensor.clone() for key, tensor in global_branch.state_dict().items()}
        self.assertFalse(any(module.training for module in global_branch.modules()))
        inputs = torch.randn(2, 5), torch.randn(2, 3, 288, 288)
        targets = torch.tensor([0., 1.])
        criterion = DR01SpecialistLoss((64, 4))
        optimizer = torch.optim.AdamW(p for p in model.parameters() if p.requires_grad)
        for step in (0, 1):
            optimizer.zero_grad(set_to_none=True)
            margins = model.training_margin(*inputs)
            loss = criterion(margins, targets)
            torch.testing.assert_close(loss, F.binary_cross_entropy_with_logits(
                margins, targets, pos_weight=torch.tensor(4.),
            ))
            loss.backward()
            gradient = model.detail_encoder.stem[1].weight.grad
            self.assertTrue(gradient.isfinite().all())
            self.assertEqual(bool(gradient.abs().any()), step == 1)
            optimizer.step()
        for key, tensor in global_branch.state_dict().items():
            self.assertTrue(torch.equal(before[key], tensor))
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in global_branch.parameters()))

    def test_preset_has_only_the_specialist_objective(self):
        config = FIVE_CLASS_CONFIGS[SPECIALIST_EXPERIMENT]
        self.assertIsNone(config.kd_teacher_run)
        self.assertEqual((config.ordinal_loss_weight, config.dr01_loss_weight, config.local_loss_weight), (0, 0, 0))
        self.assertEqual((config.num_epochs, config.warmup_epochs, config.effective_batch_size,
                          config.early_stopping_patience), (60, 3, 32, 8))
        self.assertEqual(DR01SpecialistLoss((64, 4), 2.).pos_weight.item(), 2.)

    def test_independent_checkpoint_selection_and_guarded_recommendation(self):
        config = FIVE_CLASS_CONFIGS[SPECIALIST_EXPERIMENT]
        history = pd.DataFrame({
            "epoch": [1, 2, 3, 4],
            DR01_AUC_MONITOR: [.86, .84, .82, .81],
            MACRO_F1_MONITOR: [.53, .59, .54, .55],
            F2_MONITOR: [.77, .78, .79, .76],
            DR01_BCE_MONITOR: [.38, .36, .35, .34],
            "val_specialist_eligible": [0, 1, 1, 1],
            "val_binary_tuned_threshold": [.21, .22, .23, .24],
            "val_binary_tuned_specificity": [.91] * 4,
        })
        metadata = {"experiment": SPECIALIST_EXPERIMENT, "run_id": "id", "training": {},
                    "checkpoint_monitor": DR01_AUC_MONITOR, "min_specificity": .9,
                    "macro_checkpoint_monitor": MACRO_F1_MONITOR}
        cases = (
            (1, DR01_AUC_MONITOR, {}),
            (2, MACRO_F1_MONITOR, {"use_best_macro_f1": True}),
            (3, F2_MONITOR, {"specialist_checkpoint": "f2"}),
            (4, DR01_BCE_MONITOR, {"specialist_checkpoint": "dr01_bce"}),
            (2, DR01_AUC_MONITOR, {"specialist_checkpoint": "recommended"}),
        )
        for epoch, monitor, options in cases:
            row = history.iloc[epoch - 1].drop("epoch").to_dict()
            state = {"experiment": SPECIALIST_EXPERIMENT, "run_id": "id", "epoch": epoch, "metrics": row,
                     f"best_{monitor}": row[monitor], "lens_model_settings": {}, "checkpoint_monitor": monitor,
                     "binary_decision_threshold": row["val_binary_tuned_threshold"]}
            verify_checkpoint(state, metadata, config, history, "split", True, **options)
