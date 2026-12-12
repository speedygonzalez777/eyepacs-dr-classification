import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from src.classification.checkpoint_selection import DR01_AUC_MONITOR
from src.classification.detail_data import DETAIL_1024_AUGMENTATION, DetailAugmentation, DetailEyePACSDataset, augment_detail
from src.classification.detail_dr01 import DETAIL_DR01, DetailDR01Loss, LensDetailDR01, load_detail_dr01
from src.classification.lens_dual import patch_boxes
from src.classification.presets import EXPERIMENT_CONFIGS
from src.classification.train_detail_dr01 import detail_metrics


class DetailDR01Tests(unittest.TestCase):
    def test_extended_profile_keeps_transformed_support_corresponding(self):
        image = np.zeros((96, 96, 3), dtype=np.uint8)
        image[20:76, 20:76] = (120, 80, 60)
        support = image.any(axis=-1)
        for seed in range(12):
            output, mask, transform = augment_detail(image, support, DETAIL_1024_AUGMENTATION,
                                                      np.random.default_rng(seed), return_transform=True)
            x, y = np.rint(transform @ (48, 48, 1)).astype(int)
            self.assertTrue(mask[y, x])
            self.assertEqual(output.dtype, np.uint8)
            self.assertEqual(output.shape, image.shape)
            self.assertTrue(output[y, x].any())

    def test_tightly_cropped_field_retains_scale_and_translation_limits(self):
        image = np.full((96, 96, 3), (120, 80, 60), dtype=np.uint8)
        cfg = DETAIL_1024_AUGMENTATION
        for seed in range(12):
            _, _, matrix = augment_detail(image, image.any(axis=-1), cfg, np.random.default_rng(seed),
                                          return_transform=True)
            center = np.full(2, 47.5)
            scale = np.linalg.norm(matrix[0, :2])
            offset = matrix[:, :2] @ center + matrix[:, 2] - center
            self.assertGreaterEqual(scale + 1e-12, cfg.min_scale)
            self.assertLessEqual(np.abs(offset).max(), 96 * cfg.translation_fraction + 1e-12)
            corners = np.array([[0, 0, 1], [95, 0, 1], [95, 95, 1], [0, 95, 1]]) @ matrix.T
            self.assertGreaterEqual(corners.min(), -1e-12)
            self.assertLessEqual(corners.max(), 95 + 1e-12)

    def test_flip_keeps_image_and_support_aligned_without_interpolation(self):
        image = np.zeros((32, 32, 3), dtype=np.uint8)
        image[3:27, 1:15] = (117, 53, 201)
        support = image.any(axis=-1)
        settings = DetailAugmentation(
            flip_probability=1, rotation_probability=0, affine_probability=0,
            brightness=0, contrast=0, saturation=0, min_gamma=1, max_gamma=1,
        )
        output, mask = augment_detail(image, support, settings, np.random.default_rng(42))
        np.testing.assert_array_equal(output, image[:, ::-1])
        np.testing.assert_array_equal(mask, support[:, ::-1])

    def test_default_augmentation_is_dynamic_and_validation_decodes_once(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "1_left.png").touch()
            rows = pd.DataFrame({"image": ["1_left"], "split": ["val"], "level": [1]})
            image = np.zeros((48, 48, 3), dtype=np.uint8)
            image[3:45, 1:47] = (170, 123, 80)
            support = image.any(axis=-1)
            config = DetailAugmentation()
            variants = [augment_detail(image, support, config, np.random.default_rng(seed)) for seed in range(6)]
            self.assertTrue(all(im.shape == image.shape and mask.any() for im, mask in variants))
            self.assertFalse(np.array_equal(variants[0][0], variants[1][0]))
            with (patch("src.classification.detail_data.detail_cache", return_value=path),
                  patch("src.classification.detail_data.read_detail", return_value=(image, support)) as read,
                  patch("src.classification.detail_data.augment_detail", side_effect=AssertionError("augmented val"))):
                dataset = DetailEyePACSDataset(rows, path, image_size=768, augmentation=None, include_names=True)
                (pixels, mask), label, image_id = dataset[0]
                self.assertEqual((pixels.dtype, mask.dtype, label.item(), image_id), (torch.uint8, torch.bool, 1, "1_left"))
                read.assert_called_once_with(path / "1_left.png", 768)

    def test_binary_loss_and_validation_thresholds(self):
        loss = DetailDR01Loss([100, 25])
        logits = torch.tensor([-1.0, 3.0, 0.1, -0.3], requires_grad=True)
        labels = torch.tensor([1., 0., 1., 0.])
        weighted, (_, unweighted) = loss(logits, labels)
        torch.testing.assert_close(weighted, F.binary_cross_entropy_with_logits(logits, labels, pos_weight=torch.tensor(2.)))
        torch.testing.assert_close(unweighted, F.binary_cross_entropy_with_logits(logits, labels))
        self.assertFalse(unweighted.requires_grad)
        weighted.backward()
        self.assertTrue(logits.grad.isfinite().all())
        predictions = pd.DataFrame({"grade": labels.int(), "dr01_logit": logits.detach(),
                                    "p_dr1": logits.detach().double().sigmoid()})
        scores = detail_metrics(predictions, 2)
        self.assertAlmostEqual(scores["val_unweighted_bce"], unweighted.item(), places=6)
        self.assertEqual(scores["val_binary_fixed_fp"], 1)
        self.assertGreaterEqual(scores["val_binary_tuned_specificity"], .9)
        thresholds = {name: scores[f"val_binary_{name}_threshold"]
                      for name in ("fixed", "tuned_f1", "tuned", "spec90", "spec95")}
        self.assertEqual(scores, detail_metrics(predictions, 2, thresholds=thresholds))

    def test_model_round_trip_and_first_backward(self):
        self.assertEqual(len(patch_boxes(768, 768)), 9)
        config = EXPERIMENT_CONFIGS[DETAIL_DR01]
        self.assertEqual((config.image_size, config.effective_batch_size, config.checkpoint_monitor),
                         (768, 32, DR01_AUC_MONITOR))
        self.assertIsNone(config.kd_teacher_run)
        model = LensDetailDR01(dropout=0)
        self.assertNotEqual(model.classifier[-1].weight.count_nonzero().item(), 0)
        images = torch.randn(2, 3, 288, 288)
        logits = model(images)
        self.assertEqual(tuple(logits.shape), (2, 1))
        logits.square().mean().backward()
        for module in (model.encoder, model.pool, model.classifier):
            self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in module.parameters()))
            self.assertTrue(any(p.grad.count_nonzero().item() for p in module.parameters()))
        with TemporaryDirectory() as folder:
            path = Path(folder) / "best_model.pt"
            torch.save({"model_name": DETAIL_DR01, "classifier_dropout": 0, "model_state_dict": model.state_dict()}, path)
            loaded, _ = load_detail_dr01(path)
            model.eval()
            with torch.no_grad():
                torch.testing.assert_close(loaded(images), model(images), atol=2e-6, rtol=2e-5)
                self.assertEqual(tuple(loaded.forward_embedding(images).shape), (2, 256))
