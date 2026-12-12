import unittest

import numpy as np
import torch
from torch import nn

from scripts.compare_lens_dr01_hierarchy import confusion, decisions, fit_threshold, metrics
from src.classification.lens_dr01_hierarchy import LensDR01Hierarchy


class RecordingDetail(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, image, support):
        self.calls.append((image, support))
        return image


class LensDR01HierarchyTests(unittest.TestCase):
    def test_only_routed_images_and_masks_reach_the_frozen_specialist(self):
        logits = torch.eye(5)[[2, 0, 3, 1, 4]] * 9
        image = torch.tensor([[10.], [0.], [20.], [-1.], [30.]])
        masks = torch.tensor([False, True, True, False, True])
        detail = RecordingDetail()
        model = LensDR01Hierarchy(nn.Identity(), detail, .5)
        model.train()
        self.assertFalse(any(module.training for module in model.modules()))
        self.assertEqual(model(logits, image, masks).tolist(), [2, 1, 3, 0, 4])
        torch.testing.assert_close(detail.calls[0][0], image[[1, 3]])
        torch.testing.assert_close(detail.calls[0][1], masks[[1, 3]])
        self.assertEqual(model(logits[[0, 2, 4]]).tolist(), [2, 3, 4])
        self.assertEqual(len(detail.calls), 1)

    def test_original_five_logit_head_uses_only_dr1_minus_dr0(self):
        detail = RecordingDetail()
        model = LensDR01Hierarchy(nn.Identity(), detail, .5)
        original = torch.eye(5)[[0, 1]] * 9
        local = torch.tensor([[1., 2., 800., 0., 0.], [2., 1., 800., 0., 0.]])
        self.assertEqual(model(original, local).tolist(), [1, 0])

    def test_tied_thresholds_match_a_brute_force_search(self):
        y = np.array([0] * 20 + [1, 1, 2, 3, 4])
        global_labels = np.array([0] * 20 + [0, 0, 2, 3, 4])
        scores = np.array([.92, .4, .4] + [.12] * 17 + [.92, .4, .99, .99, .99])
        for policy in ("macro_f1", "dr1_f1", "binary_f2_at_90"):
            candidates = {}
            for value in [np.nextafter(1., np.inf), *np.unique(scores[global_labels < 2])]:
                m = metrics(confusion(y, decisions(global_labels, scores, value)))
                if policy == "binary_f2_at_90" and m["specificity"] < .90:
                    continue
                score = m["f1"][1] if policy == "dr1_f1" else m["binary_f2"] if policy == "binary_f2_at_90" else m["macro_f1"]
                candidates[value] = (score, m["specificity"], value)
            self.assertEqual(fit_threshold(y, global_labels, scores, policy), max(candidates, key=candidates.get))
