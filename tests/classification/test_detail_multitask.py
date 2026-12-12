import unittest

import numpy as np
from scipy.special import log_softmax, logsumexp
import torch
from torch import nn
from torch.nn import functional as F

from src.classification.detail_multitask import DetailLogits, LensMultitaskHierarchy, MultitaskLoss
from src.classification.detail_multitask_eval import (
    continuous_metrics, decisions, fit_thresholds, hierarchy_log_probabilities, hierarchy_metrics,
)


class MultitaskLossTests(unittest.TestCase):
    def setUp(self):
        self.loss = MultitaskLoss([100, 25, 16, 5, 4])
        self.grade = torch.tensor([2, 0, 3, 1, 4, 0, 1])
        self.pair = torch.linspace(-1, 2, 7, requires_grad=True)
        self.severity = torch.linspace(2, -1, 7, requires_grad=True)

    def test_mask_and_independent_normalization(self):
        early = self.grade < 2
        expected_pair = F.binary_cross_entropy_with_logits(
            self.pair[early], self.grade[early].float(), pos_weight=torch.tensor(2.),
        )
        expected_severity = F.binary_cross_entropy_with_logits(
            self.severity, (~early).float(), pos_weight=self.loss.severity_pos_weight,
        )
        result = self.loss(DetailLogits(self.pair, self.severity), self.grade)
        torch.testing.assert_close(result, expected_pair + .5 * expected_severity)
        result.backward()
        self.assertTrue((self.pair.grad[~early] == 0).all())
        self.assertTrue((self.pair.grad[early] != 0).all())
        self.assertTrue((self.severity.grad != 0).all())

    def test_all_advanced_batch_ignores_pair_head(self):
        advanced = self.grade >= 2
        logits = DetailLogits(self.pair[advanced], self.severity[advanced])
        loss = self.loss(logits, self.grade[advanced])
        expected = .5 * F.binary_cross_entropy_with_logits(
            logits.severity, torch.ones_like(logits.severity), pos_weight=self.loss.severity_pos_weight,
        )
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue((self.pair.grad == 0).all())
        self.assertTrue((self.severity.grad[advanced] != 0).all())

    def test_unequal_microbatches_have_full_batch_gradients(self):
        logits = DetailLogits(self.pair, self.severity)
        full = self.loss(logits, self.grade)
        reference = torch.autograd.grad(full, logits)
        micro = (slice(0, 1), slice(1, 3), slice(3, None))
        pair_count = int((self.grade < 2).sum())
        for used in micro:
            sums = self.loss.sums(DetailLogits(*(x[used] for x in logits)), self.grade[used])
            self.loss.combine(sums, pair_count, len(self.grade)).backward()
        torch.testing.assert_close(self.pair.grad, reference[0])
        torch.testing.assert_close(self.severity.grad, reference[1])


class RoutingTests(unittest.TestCase):
    def test_log_distribution_is_normalized_and_independent_of_hard_thresholds(self):
        logits = np.array([[3., 1., 0., -1., -2.], [2., 1., 0., -1., -2.], [1., 0., 4., 3., 2.], [3., 0., 1., 2., 0.]])
        grades = np.array([0, 1, 2, 3])
        pair, severity = np.array([.25, .75, .5, .2]), np.array([.3, .7, .5, .9])
        baseline = logits.argmax(axis=1)
        a = hierarchy_metrics(grades, logits, pair, severity, (.5, .5), baseline)
        b = hierarchy_metrics(grades, logits, pair, severity, (.5, .8), baseline)
        self.assertNotEqual(a[0][1], b[0][1])
        np.testing.assert_array_equal(a[2], b[2])
        probabilities = np.exp(a[2])
        np.testing.assert_allclose(probabilities.sum(axis=1), 1.)
        np.testing.assert_allclose(probabilities[:2, :2].sum(axis=1), 1 - severity[:2])
        np.testing.assert_allclose(probabilities[:2, 1] / probabilities[:2, :2].sum(axis=1), pair[:2])
        np.testing.assert_array_equal(a[2][2], log_softmax(logits[2]))
        for metric in ("val_nll", "roc_auc", "pr_auc"):
            self.assertEqual(a[-1][metric], b[-1][metric])

    def test_extreme_finite_logits_keep_nll_without_clipping(self):
        logits = np.tile([5., 4., 3., 2., 1.], (3, 1))
        y = np.array([0, 1, 2])
        logp = hierarchy_log_probabilities(logits, [1000., -1000., 0.], [0., 0., -10000.])
        np.testing.assert_allclose(logsumexp(logp, axis=1), 0., atol=1e-12)
        nll = continuous_metrics(y, logp)["val_nll"]
        self.assertGreater(nll, 4000.)
        self.assertAlmostEqual(nll, -logp[np.arange(3), y].mean())

    def test_legacy_dr01_scores_preserve_global_advanced_probabilities(self):
        logits = np.array([[4., 1., 3., -2., -3.], [0., 1., 4., 3., 2.]])
        logp = hierarchy_log_probabilities(logits, [0., np.nan])
        prior = log_softmax(logits, axis=1)
        np.testing.assert_array_equal(logp[:, 2:], prior[:, 2:])
        np.testing.assert_allclose(logsumexp(logp[:, :2], axis=1), logsumexp(prior[:, :2], axis=1))

    def test_forward_matches_numpy_replay_and_skips_global_advanced(self):
        class FakeDetail(nn.Module):
            def forward_heads(self, images, support):
                self.routed = images.shape[0]
                self.assert_mask = support is not None
                return DetailLogits(*images.T)

        logits = torch.tensor([[2., 1., 0., -1., -.5], [0., 2., .1, .2, .3], [0., 0., 4., 1., 2.]])
        scores = torch.tensor([[1., -1.], [-1., 1.], [-1., 1.]])
        local = FakeDetail()
        model = LensMultitaskHierarchy(nn.Identity(), local, .5, .6)
        actual = model(logits, scores, torch.ones(3, 1))
        expected, _ = decisions(logits.numpy(), *scores.double().sigmoid().numpy().T, (.5, .6))
        np.testing.assert_array_equal(actual.numpy(), expected)
        self.assertEqual(actual.tolist(), [1, 4, 2])
        self.assertEqual(local.routed, 2)
        self.assertTrue(local.assert_mask)
        self.assertEqual(model(logits[-1:]).tolist(), [2])

    def test_threshold_uses_routed_specificity_and_handles_ties(self):
        grades = np.array([0] * 38 + [1] * 2 + [2, 3, 4])
        logits = np.repeat([[3., 2., 1., 0., -1.]], len(grades), axis=0)
        pair = np.array([.1] * 38 + [.9] * 2 + [.1] * 3)
        severity = np.array([.9] * 3 + [.1] * 37 + [.95, .7, .7])
        thresholds = fit_thresholds(grades, logits, pair, severity, fixed_pair=.5)
        outcome, promoted = decisions(logits, pair, severity, thresholds)
        self.assertEqual(thresholds, (.5, .95))
        self.assertEqual(int(promoted.sum()), 1)
        self.assertEqual(outcome[40], 2)
