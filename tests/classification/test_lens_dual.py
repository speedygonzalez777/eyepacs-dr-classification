from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.classification.checkpoint_selection import (
    F2_MONITOR, GRADE_CE_MONITOR, MACRO_F1_MONITOR, TUNED_THRESHOLD, CheckpointSelection,
)
from src.classification.dual_data import augment_pair
from src.classification.distillation import GradeDistillationLoss
from src.classification.dual_loss import DualGradeLoss
from src.classification.evaluation import verify_checkpoint
from src.classification.lens_dual import DUAL_MODEL, DetailEncoder, DetailPooling, DualOutputs, patch_boxes
from src.classification.presets import FIVE_CLASS_CONFIGS
from src.classification.train_convnext_tiny_5class import create_grade_model
from src.classification.training import train_one_epoch
from src.data.preprocessing import resize_image


class SmallDual(nn.Module):
    def __init__(self, local_features=3):
        super().__init__()
        self.global_head = nn.Linear(3, 5)
        self.local_head = nn.Linear(local_features, 5)

    def forward_heads(self, global_input, local_input):
        full, local = self.global_head(global_input), self.local_head(local_input)
        return DualOutputs(full, full, local, None)


class DualArchitectureTest(TestCase):
    def test_patch_grid_covers_default_and_alternate_resolutions(self):
        boxes = patch_boxes(768, 768)
        self.assertEqual(len(boxes), 9)
        self.assertEqual(boxes[-1], (480, 480, 768, 768))
        larger = patch_boxes(1024, 1024)
        self.assertEqual(len(larger), 16)
        self.assertEqual(sorted({box[0] for box in larger}), [0, 245, 491, 736])
        self.assertEqual(sorted({box[1] for box in larger}), [0, 245, 491, 736])
        for height, width in ((768, 768), (1024, 1024), (713, 911), (212, 343)):
            covered = np.zeros((height, width), dtype=bool)
            for y, x, y2, x2 in patch_boxes(height, width):
                covered[y:y2, x:x2] = True
            self.assertTrue(covered.all())

    def test_pixel_unshuffle_preserves_pixels_and_stage_shapes(self):
        encoder = DetailEncoder()
        image = torch.arange(3 * 6 * 6).reshape(1, 3, 6, 6)
        torch.testing.assert_close(F.pixel_shuffle(encoder.stem[0](image), 2), image)
        stages = []
        with torch.device("meta"):
            encoder = DetailEncoder()
            for stage in encoder.stages:
                stage.register_forward_hook(lambda m, i, output: stages.append(tuple(output.shape)))
            self.assertEqual(encoder(torch.empty(9, 3, 288, 288)).shape, (9, 256))
        self.assertEqual(stages, [(9, 24, 144, 144), (9, 48, 72, 72), (9, 96, 36, 36),
                                  (9, 192, 18, 18), (9, 256, 9, 9)])

    def test_attention_max_and_mean_ignore_masked_patches_and_empty_bags(self):
        pool = DetailPooling()
        emb = torch.rand(2, 4, 256, requires_grad=True)
        valid = torch.tensor([[True, False, True, False], [False] * 4])
        values, weights = pool(emb, valid)
        expected, expected_weights = pool(emb[:1, [0, 2]], torch.ones(1, 2, dtype=torch.bool))
        torch.testing.assert_close(values[:1], expected)
        torch.testing.assert_close(weights[0, [0, 2]], expected_weights[0])
        self.assertTrue((weights[~valid] == 0).all() and (values[1] == 0).all())
        values.square().sum().backward()
        self.assertTrue(emb.grad.isfinite().all() and (emb.grad[~valid] == 0).all())

    def test_augmentations_preserve_the_normalized_coordinate_system(self):
        yy, xx = np.mgrid[:768, :768]
        mask = ((xx - 275)**2 + (yy - 400)**2 < 140**2)
        image = np.stack((xx // 4, yy // 4, 128 * mask), axis=-1).astype(np.uint8)
        with (patch("numpy.random.rand", side_effect=[.1, .1]),
              patch("numpy.random.uniform", side_effect=[11, 1.04, np.array([.01, .03]), 1.03, -3])):
            small, large, support = augment_pair(resize_image(image), image, mask)
        residual = np.abs(small.astype(float) - resize_image(large).astype(float))
        self.assertLess(float(residual.mean()), .5)
        self.assertGreater(float(((large[:, :, 2] > 64) == support).mean()), .99)

    def test_zero_correction_and_legacy_global_state_dict(self):
        model = create_grade_model(False, model_name=DUAL_MODEL).eval()
        legacy = create_grade_model(False, model_name="lens_tiny").eval()
        legacy.load_state_dict(model.global_branch.state_dict(), strict=True)
        with torch.no_grad():
            images = torch.randn(1, 3, 32, 32), torch.randn(1, 3, 288, 288)
            output = model.forward_heads(*images)
            self.assertEqual(output.attention.shape, (1, 1))
            self.assertEqual(output.final.shape, (1, 5))
            self.assertTrue(torch.equal(output.final, output.global_logits))
            self.assertTrue(torch.equal(output.final, legacy(images[0])))
        self.assertLess(sum(p.numel() for p in model.parameters()), 8_000_000)


class DualTrainingTest(TestCase):
    def test_kd_uses_only_global_input_and_keeps_local_supervision(self):
        teacher = nn.Linear(3, 5)
        student = SmallDual(local_features=4)
        distillation = GradeDistillationLoss(teacher, 3, .5)
        criterion = DualGradeLoss([16, 8, 4, 2, 1], .2, distillation)
        global_input, local_input, labels = torch.randn(5, 3), torch.randn(5, 4), torch.arange(5)
        loader = DataLoader(TensorDataset(global_input, local_input, labels), batch_size=3, collate_fn=lambda samples: (
            (torch.stack([x for x, _, _ in samples]), torch.stack([x for _, x, _ in samples])),
            torch.stack([label for _, _, label in samples]),
        ))
        with torch.no_grad():
            outputs = student.forward_heads(global_input, local_input)
            soft_targets = distillation.teacher_logits(global_input)
            total, ce, kd, local_ce = criterion(outputs.final, outputs.local_logits, labels, soft_targets)
            torch.testing.assert_close(total, .5 * ce + .5 * kd + .2 * local_ce)
        stats = train_one_epoch(
            student, loader, criterion, torch.optim.AdamW(student.parameters()),
            torch.amp.GradScaler(enabled=False), torch.device("cpu"), accumulation_steps=2,
        )
        self.assertAlmostEqual(stats["train_total_loss"], total.item(), places=6)
        self.assertAlmostEqual(stats["train_kd_loss"], kd.item(), places=6)
        self.assertAlmostEqual(stats["train_local_ce_loss"], local_ce.item(), places=6)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in teacher.parameters()))
        self.assertTrue((student.local_head.weight.grad != 0).any())

    def test_weighted_local_ce_accumulates_with_the_effective_batch_denominator(self):
        dataset = TensorDataset(torch.randn(5, 3), torch.arange(5))
        loader = DataLoader(dataset, batch_size=3, collate_fn=lambda samples: (
            (torch.stack([x for x, _ in samples]),) * 2, torch.stack([label for _, label in samples]),
        ))
        loss = DualGradeLoss([64, 16, 8, 2, 1], .2)
        torch.testing.assert_close(loss.class_weights, torch.tensor([1., 2., np.sqrt(8), 3., 3.]).float())
        accumulated, reference = SmallDual(), SmallDual()
        reference.load_state_dict(accumulated.state_dict(), strict=True)
        x, y = dataset.tensors
        out = reference.forward_heads(x, x)
        full = F.cross_entropy(out.final, y) + .2 * F.cross_entropy(out.local_logits, y, weight=loss.class_weights)
        full.backward()
        torch.optim.SGD(reference.parameters(), lr=.1).step()
        stats = train_one_epoch(
            accumulated, loader, loss, torch.optim.SGD(accumulated.parameters(), lr=.1),
            torch.amp.GradScaler(enabled=False), torch.device("cpu"), accumulation_steps=2,
        )
        self.assertAlmostEqual(stats["train_total_loss"], full.item(), places=6)
        for actual, expected in zip(accumulated.parameters(), reference.parameters(), strict=True):
            torch.testing.assert_close(actual, expected)

    def test_dual_presets_and_independent_patience_references(self):
        default = FIVE_CLASS_CONFIGS["lens_dual_tiny_5class_f2"]
        kd = FIVE_CLASS_CONFIGS["lens_dual_tiny_5class_kd_f2"]
        self.assertIsNone(default.kd_teacher_run)
        self.assertEqual(kd.kd_teacher_run, FIVE_CLASS_CONFIGS["lens_tiny_5class_kd_f2"].kd_teacher_run)
        self.assertEqual((default.effective_batch_size, default.lens_detail_size, default.local_loss_weight), (32, 768, .2))
        f2 = CheckpointSelection(F2_MONITOR, .001, 2, 1)
        macro = CheckpointSelection(MACRO_F1_MONITOR, .001, 2, 1)
        for epoch, (a, b) in enumerate(((.5, .4), (.49, .4), (.50, .41), (.501, .4), (.49, .4)), 1):
            f2_saved, stop_f2 = f2.update(a, epoch)
            _, stop_macro = macro.update(b, epoch)
            self.assertEqual(stop_f2 and stop_macro, epoch == 5)
            if epoch == 4:
                self.assertTrue(f2_saved)

    def test_checkpoints_verify_three_distinct_epochs_and_their_own_cutoffs(self):
        config = FIVE_CLASS_CONFIGS["lens_dual_tiny_5class_f2"]
        metrics = pd.DataFrame([
            {F2_MONITOR: .84, GRADE_CE_MONITOR: .52, MACRO_F1_MONITOR: .53, TUNED_THRESHOLD: .3},
            {F2_MONITOR: .81, GRADE_CE_MONITOR: .50, MACRO_F1_MONITOR: .51, TUNED_THRESHOLD: .4},
            {F2_MONITOR: .83, GRADE_CE_MONITOR: .51, MACRO_F1_MONITOR: .55, TUNED_THRESHOLD: .35},
        ])
        metrics["val_binary_tuned_specificity"] = .9
        history = metrics.assign(epoch=[1, 2, 3])
        meta = {"experiment": "dual", "run_id": "id", "training": {}, "checkpoint_monitor": F2_MONITOR,
                "min_specificity": .9, "macro_checkpoint_monitor": MACRO_F1_MONITOR,
                "secondary_checkpoint_monitor": GRADE_CE_MONITOR}
        for index, monitor in enumerate((F2_MONITOR, GRADE_CE_MONITOR, MACRO_F1_MONITOR)):
            row = metrics.iloc[index].to_dict()
            state = {"experiment": "dual", "run_id": "id", "epoch": index + 1, "metrics": row,
                     f"best_{monitor}": row[monitor], "lens_model_settings": {}, "checkpoint_monitor": monitor,
                     "binary_decision_threshold": row[TUNED_THRESHOLD]}
            selections = {"use_best_val_ce": index == 1, "use_best_macro_f1": index == 2}
            verify_checkpoint(state, meta, config, history, "split", True, **selections)
            with self.assertRaisesRegex(ValueError, "saved binary operating point"):
                verify_checkpoint({**state, "binary_decision_threshold": .5}, meta, config,
                                  history, "split", True, **selections)
