"""Check PNG inputs through the same normalization and augmentation path."""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from src.classification.dataset import EyePACSDataset
from src.data.preprocessing import PREPROCESSING_FUNCTIONS


class PreprocessedImageTests(unittest.TestCase):
    def test_png_matches_online_with_augmentations(self):
        rows = pd.DataFrame([{"image": "1_left", "level": 3}])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image = np.random.default_rng(42).integers(0, 256, (600, 700, 3), dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(root / "1_left.jpeg"), image))
            for variant in ("crop_resize", "crop_clahe_resize"):
                with self.subTest(variant=variant):
                    rgb = PREPROCESSING_FUNCTIONS[variant](root / "1_left.jpeg", size=512)
                    self.assertTrue(cv2.imwrite(str(root / "1_left.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)))
                    options = dict(preprocessing=variant, use_augmentations=True,
                                   use_grade_labels=True, include_names=True)
                    online = EyePACSDataset(rows, root, **options)
                    cached = EyePACSDataset(rows, root, preprocessed_dir=root, **options)
                    state = np.random.get_state()
                    try:
                        left = online[0]
                        np.random.set_state(state)
                        right = cached[0]
                    finally:
                        np.random.set_state(state)
                    self.assertTrue(torch.equal(left[0], right[0]))
                    self.assertEqual(left[1].item(), right[1].item())
                    self.assertEqual(left[2], right[2])
