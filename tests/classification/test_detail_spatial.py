import unittest

import numpy as np
import torch

from src.classification.detail_spatial import SpatialProbe, encode
from src.classification.detail_spatial_cache import ownership, summarize
from src.classification.eval_detail_spatial import KEYS, conditional, metric, peak_context, resample, top_means
from src.classification.lens_dual import DetailEncoder


class SpatialControlTests(unittest.TestCase):
    def test_alignment_and_freezing(self):
        encoder = DetailEncoder().eval().requires_grad_(False)
        x = torch.randn(2, 3, 64, 64)
        maps, raw, projected = encode(encoder, x)
        torch.testing.assert_close(projected, encoder(x), atol=0, rtol=0)
        self.assertEqual(raw.shape, (2, 1232))
        probe = SpatialProbe().train()
        field, hidden, _, _ = probe(maps, raw, projected)
        self.assertEqual(field.shape, (2, 1, 16, 16))
        field.mean().backward()
        self.assertTrue(all(layer[0].weight.grad is not None for layer in probe.lateral))
        self.assertTrue(all(p.grad is None for p in encoder.parameters()))
        self.assertIsNone(probe.after[1].weight.grad)

    def test_mask_and_local_peak(self):
        valid = ownership("cpu")
        self.assertTrue(valid.flatten(1).any(1).all())
        self.assertFalse(valid[0, -1, -1])
        valid[1] = False
        field = torch.zeros(16, 1, 72, 72)
        field[0, 0, -1, -1] = 100
        field[0, 0, 3, 4] = 5
        hidden = field.repeat(1, 3, 1, 1) * 2
        out = summarize(field, hidden, valid, torch.zeros(16, 1))
        self.assertEqual(out[0, 0, 0], 5)
        self.assertEqual(out[0, 0, 3], 10)
        self.assertFalse(out[0, 1].any())

    def test_topk_ignores_invalid_tiles(self):
        x = torch.full((1, 16), 9.)
        x[0, :3] = torch.tensor([2., 4., -3.])
        keep = torch.arange(16)[None] < 3
        torch.testing.assert_close(top_means(x, keep), torch.tensor([[4., 3., 1., 1., 1.]]))

    def test_fixed_v4_groups(self):
        base = np.log(np.array([[.4, .2, .15, .1, .15], [.05, .01, .5, .2, .24]]))
        pred, margins = conditional(base, np.array([3., 3.]))
        np.testing.assert_array_equal(pred, [1, 2])
        np.testing.assert_array_equal(margins[1], base[:, 3]-base[:, 2])
        np.testing.assert_allclose(margins[0], base[:, 1]-base[:, 0]+3.)

    def test_selected_context_is_local_and_valid(self):
        x = torch.arange(16, dtype=torch.float32)[None]
        valid = torch.arange(16)[None] < 6
        h = torch.zeros(1, 16, 2)
        h[0, 5] = 1.
        h[0, 0] = 100.
        h[0, 15] = 100.
        result = peak_context(x, valid, h)
        torch.testing.assert_close(result[:, :5], top_means(x, valid))
        expected = torch.arange(4, dtype=torch.float32).softmax(0)[-1]
        torch.testing.assert_close(result[0, 5:], expected.expand(2))

    def test_cluster_bootstrap_matches_repeated_rows_with_ties(self):
        y = np.arange(100) % 5
        patients = np.arange(100)//2
        scores = np.stack((np.arange(100) % 7, np.arange(100) % 3)).astype(float)
        pred = np.arange(100) % 4
        weights = (np.arange(50)%3)[None]
        observed = resample(y, patients, weights, (pred, scores))[0]
        ids = np.repeat(np.arange(len(y)), weights[0, patients])
        ref = metric(y[ids], (pred[ids], scores[:, ids]))
        np.testing.assert_allclose(observed, [ref[k] for k in KEYS])
