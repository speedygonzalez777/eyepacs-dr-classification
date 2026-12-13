import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from sklearn.metrics import average_precision_score
import torch

from src.classification.detail_lesion_data import (
    LABELS, EpochIndices, annotation, fingerprint, screen, shrink, supervision, tile,
)
from src.classification.lens_detail_lesions import LesionPretext, masked_loss
from src.classification.lens_dual import DetailEncoder
from src.classification.train_detail_lesions import accumulate, localization_scores


class LesionTests(unittest.TestCase):
    def test_partial_labels_and_intensity(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "MA.tif"
            mask = np.zeros((8, 8), np.uint8)
            self.assertEqual(annotation(path, mask.shape), (None, "missing"))
            cv2.imwrite(str(path), mask)
            self.assertEqual(annotation(path, mask.shape), (None, "empty"))
            for value in [76, 255]:
                mask[3, 5] = value
                cv2.imwrite(str(path), mask)
                binary, state = annotation(path, mask.shape)
                self.assertEqual(state, "positive")
                np.testing.assert_array_equal(binary, mask > 0)
                with self.assertRaises(ValueError):
                    annotation(path, (7, 8))
        known = supervision(dict(states=["positive", "missing", "empty", "positive"]))
        self.assertEqual(known.tolist(), [True, False, False, True])

    def test_single_pixel_and_overlap(self):
        raw = np.zeros((33, 39), np.uint8)
        raw[-1, -1], raw[-2, -2], raw[0, 0] = 1, 2, 12
        compact = shrink(raw, 8)
        self.assertEqual((compact[-1, -1], compact[0, 0]), (3, 12))
        truth, valid = LesionPretext(DetailEncoder()).labels(
            torch.from_numpy(compact)[None], torch.ones(1, 4, dtype=torch.bool))
        self.assertEqual(truth[0, :, 1, 1].tolist(), [1., 1., 0., 0.])
        self.assertEqual(valid.sum().item(), 4)

    def test_unlabelled_channels_have_zero_gradient(self):
        logits = torch.zeros(2, 4, 3, 3, requires_grad=True)
        presence = torch.zeros(2, 4, requires_grad=True)
        valid = torch.zeros_like(logits, dtype=torch.bool)
        valid[0, 0, 0, :] = True
        truth = torch.ones_like(logits)
        masked_loss(logits, presence, truth, valid)[0].backward()
        self.assertEqual(logits.grad[~valid].count_nonzero(), 0)
        self.assertEqual(presence.grad.count_nonzero(), 1)
        self.assertTrue((logits.grad[valid] < 0).all())
        valid.zero_()
        self.assertEqual(float(masked_loss(logits, presence, truth, valid)[0].detach()), 0.)

    def test_full_field_counted_once(self):
        image = np.random.default_rng(42).integers(256, size=(1024, 1024, 4), dtype=np.uint8)
        tiles = [tile(image, i)[16:-16, 16:-16] for i in range(16)]
        restored = np.vstack([np.hstack(tiles[i:i+4]) for i in range(0, 16, 4)])
        np.testing.assert_array_equal(image, restored)

    def test_cell_ap_ties_sign_and_mask(self):
        logits = torch.tensor([-5., -0., .5, 0., -1., 15., .5]).repeat(1, 4, 1, 1)
        truth = torch.tensor([1., 0., 1., 1., 0., 0., 0.]).repeat(1, 4, 1, 1)
        valid = torch.ones_like(logits, dtype=torch.bool)
        valid[..., 5] = False
        histogram = np.zeros((4, 2, 65536), np.int64)
        accumulate(histogram, logits, truth, valid)
        scores = localization_scores(histogram, "val")
        expected = average_precision_score(truth[valid], logits[valid])
        for key in LABELS:
            self.assertAlmostEqual(scores[f"val_{key}_ap"], expected)

    def test_reflection_and_external_duplicates_are_quarantined(self):
        rng = np.random.default_rng(42)
        image, other = rng.integers(256, size=(2, 128, 128, 3), dtype=np.uint8)
        items = [dict(key=i, sha256=i, areas=[1], phash=fingerprint(x))
                 for i, x in enumerate((image[:, ::-1], other, other[:, ::-1]))]
        accepted, excluded = screen(items, ["dev"], np.array([fingerprint(image)[0]], dtype=np.uint8))
        self.assertEqual([r["key"] for r in accepted], [1])
        self.assertEqual([key for key, reason in excluded], [0, 2])

    def test_native_inference_equivalence_and_bn(self):
        encoder = DetailEncoder().eval()
        model = LesionPretext(encoder).train()
        self.assertFalse(any(m.training for m in encoder.modules() if isinstance(m, torch.nn.BatchNorm2d)))
        self.assertTrue(model.spatial.training)
        with torch.no_grad():
            x = torch.randn(2, 3, 64, 64)
            stage = encoder.stem(x)
            pooled = []
            for block in encoder.stages:
                stage = block(stage)
                pooled.extend([stage.mean((2, 3)), stage.amax((2, 3))])
            torch.testing.assert_close(encoder(x), encoder.projection(torch.cat(pooled, 1)), atol=0, rtol=0)
        indices = EpochIndices(3)
        indices.epoch = 2
        self.assertEqual(list(indices), [6, 7, 8])
