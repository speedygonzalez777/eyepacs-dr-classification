from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from src.classification.grade_resume import save_checkpoint
from src.classification.lesion_cache import FEATURES, SIZE, autofit, lesion_features, load_shard
from src.classification.train_lesion_probe import BASE, FUSION, make_head, normalize_features


class LesionProbeTests(unittest.TestCase):
    def test_autofit_preserves_rgb_and_pads_support(self):
        image = np.zeros((60, 120, 3), dtype=np.uint8)
        image[10:50, 10:110] = (120, 80, 40)
        fitting, support = autofit(image)
        self.assertEqual(fitting.shape, (SIZE, SIZE, 3))
        np.testing.assert_array_equal(fitting[SIZE // 2, SIZE // 2], (120, 80, 40))
        self.assertTrue(support[SIZE // 2, SIZE // 2])
        self.assertFalse(support[0].any())
        with self.assertRaises(ValueError):
            autofit(np.zeros_like(image))

    def test_counts_area_quadrants_and_padding(self):
        support = np.zeros((8, 8), dtype=bool)
        support[1:7, 1:7] = True
        probabilities = np.zeros((5, 8, 8), dtype=np.float32)
        probabilities[-1, 0, 0] = 1.0  # Removed by the field of view.
        probabilities[-1, 1, 1] = 0.8
        probabilities[-1, 2, 2] = 0.7  # Same component at 8-connectivity.
        probabilities[-1, 6, 6] = 0.3
        features = dict(zip(FEATURES, lesion_features(probabilities, support).tolist(), strict=True))
        self.assertEqual(features["HE_log_components_0.20"], 0)
        self.assertAlmostEqual(features["MA_log_components_0.20"], np.log(3))
        self.assertAlmostEqual(features["MA_log_components_0.50"], np.log(2))
        self.assertAlmostEqual(features["MA_area_fraction_0.20"], 3 / 36)
        self.assertAlmostEqual(features["MA_area_fraction_upper_left_0.50"], 2 / 9)
        self.assertAlmostEqual(features["MA_area_fraction_lower_right_0.20"], 1 / 9)
        self.assertAlmostEqual(features["MA_peak_probability"], 0.8)

    def test_cache_identity_and_values(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "train-00000.pt"
            key = {"images": ["12_left"], "manifest_sha256": "example"}
            data = {"key": key, "embedding": torch.zeros(1, 192), "lesion": torch.zeros(1, len(FEATURES))}
            save_checkpoint(path, data)
            self.assertEqual(load_shard(path, key)["key"], key)
            with self.assertRaises(ValueError):
                load_shard(path, {**key, "images": ["12_right"]})
            data["lesion"][0, 0] = float("nan")
            save_checkpoint(path, data)
            with self.assertRaises(ValueError):
                load_shard(path, key)

    def test_matched_head_and_train_only_standardization(self):
        width = 192 + len(FEATURES)
        data = {"train": torch.stack((torch.zeros(width), torch.ones(width) * 2)),
                "val": torch.ones(1, width) * 3}
        baseline, center, scale = normalize_features(data, BASE)
        fusion, _, _ = normalize_features(data, FUSION)
        torch.testing.assert_close(center, torch.ones_like(center))
        torch.testing.assert_close(scale, torch.ones_like(scale))
        torch.testing.assert_close(baseline["val"][:, :192], fusion["val"][:, :192])
        self.assertTrue(baseline["val"][:, 192:].eq(0).all())
        self.assertTrue(fusion["val"][:, 192:].eq(2).all())
        head = make_head(width)
        self.assertEqual(tuple(head(baseline["train"]).shape), (2, 5))

