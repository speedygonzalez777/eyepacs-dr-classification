import unittest

import torch
import torch.nn.functional as F

from src.classification.detail_patch_cache import BOXES, verify
from src.classification.train_detail_repool import PoolClassifier, objective


class PoolControlTests(unittest.TestCase):
    def test_patch_cache_rejects_order_change_or_empty_support(self):
        key = {"ids": ["left", "right"]}
        shape = (2, len(BOXES), 256)
        block = dict(key=key, detail=torch.randn(shape), pretrained=torch.randn(shape),
                     valid=torch.ones(shape[:2], dtype=torch.bool))
        verify(block, key)
        with self.assertRaises(ValueError):
            verify(block, {"ids": key["ids"][::-1]})
        block["valid"][0].zero_()
        with self.assertRaises(ValueError):
            verify(block, key)

    def test_masked_patches_and_readout_gradients(self):
        model = PoolClassifier().eval()
        x = torch.randn(10, len(BOXES), 256)
        valid = torch.ones(x.shape[:2], dtype=torch.bool)
        valid[:, -1] = False
        logits, _ = model(x, valid)
        changed = x.clone()
        changed[:, -1] = 1000.
        torch.testing.assert_close(logits, model(changed, valid)[0])
        loss, _ = objective(logits, torch.arange(10) % 5)
        loss.backward()
        self.assertFalse(x.requires_grad)
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters()))
        self.assertFalse(any("encoder" in name for name, _ in model.named_parameters()))

    def test_conditional_ce_including_batches_with_missing_pairs(self):
        z = torch.randn(11, 5)
        for y in (torch.full((11,), 4), torch.arange(11) % 5):
            expected = F.cross_entropy(z, y)
            for i, weight in ((0, .5), (2, .25)):
                mask = (y == i) | (y == i+1)
                if mask.any():
                    expected += weight * F.cross_entropy(z[mask, i:i+2], y[mask]-i)
            torch.testing.assert_close(objective(z, y)[0], expected)
