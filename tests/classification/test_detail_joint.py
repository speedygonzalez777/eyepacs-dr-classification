import unittest

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from src.classification import detail_joint as task
from src.classification.compare_detail_joint import binary_scores, matched_epochs
from src.classification.grade_metrics import dr01_metrics
from src.classification.lens_detail_lesions import LesionPretext, masked_focal
from src.classification.train_detail_repool import objective
from src.classification.train_detail_joint import stopping_epoch


class JointDetailTests(unittest.TestCase):
    def test_domain_batch_norm_updates_only_active_buffers_and_restores_mode(self):
        encoder = torch.nn.Sequential(torch.nn.BatchNorm2d(3))
        layer = encoder[0]
        domain = task.DomainBatchNorm(encoder)
        eye = layer.running_mean
        layer(torch.full((2, 3, 5, 5), 4.)).sum().backward()
        with domain.use(True):
            layer(torch.full((2, 3, 5, 5), -6.)).sum().backward()
            torch.testing.assert_close(layer.running_mean, torch.full((3,), -.6))
        self.assertIs(layer.running_mean, eye)
        torch.testing.assert_close(eye, torch.full((3,), .4))
        with domain.use(False):
            layer(torch.zeros(2, 3, 5, 5))
            self.assertEqual(int(layer.num_batches_tracked), 1)
        self.assertTrue(layer.training)
        replica = task.DomainBatchNorm(encoder)
        replica.restore(domain.buffers)
        torch.testing.assert_close(replica.buffers, domain.buffers)

    def test_stopping_and_matched_epochs_use_shared_exposure(self):
        cfg = task.ScratchProtocol(minimum_epochs=4, patience=2)
        rows = [dict(epoch=i, val_dr01_pr_auc=ap, optimizer_steps=5, eye_images=160,
                     val_grade_1_f1=.2, val_dr1_recall_at_specificity_90=.2,
                     val_dr1_recall_at_specificity_95=.1, val_pair_23_ap=.3, val_5class_macro_f1=.4)
                for i, ap in enumerate((.1, .2, .2001, .19, .23), 1)]
        self.assertIsNone(stopping_epoch(rows[:3], cfg))
        self.assertEqual(stopping_epoch(rows, cfg), 4)
        other = pd.DataFrame(rows)
        other[task.MONITOR] += .02
        paired = matched_epochs(dict(classification=pd.DataFrame(rows[:4]), multitask=other))
        self.assertEqual(paired.epoch.tolist(), [1, 2, 3, 4])
        self.assertEqual(paired.images.tolist(), [160, 320, 480, 640])
        np.testing.assert_allclose(paired.delta_ap01, .02)

    def test_accumulation_matches_effective_batch_including_missing_pairs(self):
        for labels in (torch.arange(19) % 5, torch.tensor([4, 4, 1, 0]), torch.tensor([4, 4])):
            logits = torch.randn(len(labels), 5, requires_grad=True)
            reference = objective(logits, labels)[0]
            counts = (len(labels), max(1, int((labels < 2).sum())),
                      max(1, int(((labels >= 2) & (labels <= 3)).sum())))
            total = sum(task.conditional_loss(x, y, counts)[0] for x, y in
                        zip(logits.split(3), labels.split(3), strict=True))
            torch.testing.assert_close(total, reference)
            torch.testing.assert_close(torch.autograd.grad(total, logits)[0],
                                       torch.autograd.grad(reference, logits)[0])

    def test_dr01_accumulation_uses_only_the_first_two_logits(self):
        labels = torch.tensor([0, 0, 1, 0, 1])
        logits = torch.randn(len(labels), 5, requires_grad=True)
        reference = F.cross_entropy(logits[:, :2], labels)
        loss = sum(task.conditional_loss(z[:, :2], y, (len(labels),))[0]
                   for z, y in zip(logits.split(2), labels.split(2), strict=True))
        torch.testing.assert_close(loss, reference)
        gradient = torch.autograd.grad(loss, logits)[0]
        torch.testing.assert_close(gradient, torch.autograd.grad(reference, logits)[0])
        self.assertEqual(torch.count_nonzero(gradient[:, 2:]).item(), 0)

    def test_dr01_matched_epochs_require_equal_exposure_to_each_grade(self):
        history = pd.DataFrame([dict(epoch=1, val_dr01_pr_auc=.5, val_dr1_f1=.3,
                                     val_dr1_recall_at_specificity_90=.25, val_dr1_recall_at_specificity_95=.2,
                                     optimizer_steps=2, eye_images=50, eye_dr0=45, eye_dr1=5)])
        histories = dict(classification=history, multitask=history.copy())
        report = matched_epochs(histories, dr01=True)
        self.assertEqual(report.dr1_images.tolist(), [5])
        self.assertEqual(report.dr0_images.tolist(), [45])
        self.assertNotIn("classification_ap23", report)
        histories["multitask"].loc[0, ["eye_dr0", "eye_dr1"]] = [46, 4]
        with self.assertRaises(AssertionError):
            matched_epochs(histories, dr01=True)

    def test_shared_gradient_caps_and_conflict(self):
        for c, d in (([2., 3.], [-10., -15.]), ([1., 10.], [100., 1.]), ([1., 3.], [0., 0.]),
                     ([0., 0.], [7., 4.])):
            cls, loc = torch.tensor(c), torch.tensor(d)
            groups = [[torch.nn.Parameter(torch.zeros(1))] for _ in cls]
            for group, value in zip(groups, loc, strict=True):
                group[0].grad = value.reshape(1).clone()
            stats = task.blend(groups, [[v.view(1)] for v in cls], .2, .3)
            combined = torch.cat([group[0].grad for group in groups])
            torch.testing.assert_close(combined, cls + stats[2]*loc)
            self.assertTrue(torch.isfinite(stats).all())
            self.assertLessEqual(stats[3], .200001)
            self.assertLessEqual(stats[4], .300001)
            if cls.norm() > 0:
                self.assertGreater(torch.dot(combined, cls), 0)

    def test_trainable_shared_trunk_but_no_path_to_grade_head_from_masks(self):
        model = task.DetailGrades().train()
        aux = LesionPretext(model.encoder).train()
        aux.presence = torch.nn.Identity()
        opt = task.optimizer_for(model, aux, task.Protocol())
        params = [p for group in opt.param_groups for p in group["params"]]
        self.assertEqual(len(params), len(set(map(id, params))))
        self.assertEqual(set(params), set(model.parameters()) | set(aux.parameters()))
        self.assertFalse(any(m.training for m in model.encoder.modules() if isinstance(m, torch.nn.BatchNorm2d)))
        x = torch.randn(2, 3, 64, 64)
        maps = list(aux.encoder.spatial_features(x))
        logits = aux.localize(maps)
        truth = torch.zeros_like(logits)
        truth[:, :, 3, 4] = 1.
        masked_focal(logits, truth, torch.ones_like(logits, dtype=torch.bool)).backward()
        for group in task.groups_of(model.encoder):
            self.assertTrue(any(p.grad is not None and p.grad.norm() > 0 for p in group))
        self.assertTrue(all(p.grad is None for p in model.encoder.projection.parameters()))
        self.assertTrue(all(p.grad is None for p in model.readout.parameters()))
        self.assertEqual(set(task.head_state(aux)), {"spatial", "lateral"})
        self.assertFalse(any(k.startswith(("spatial.", "lateral.")) for k in model.state_dict()))
        opt.zero_grad(set_to_none=True)
        for_class = model.readout.head(model.encoder(x))
        F.cross_entropy(for_class, torch.tensor([0, 1])).backward()
        for group in task.groups_of(model.encoder):
            self.assertTrue(any(p.grad is not None and p.grad.norm() > 0 for p in group))
        self.assertTrue(all(p.grad is None for p in aux.spatial.parameters()))

    def test_binary_reference_uses_only_pair_and_clusters_patients(self):
        y = np.arange(60) % 5
        patient = np.arange(60)//2
        margin = (np.arange(60) % 7).astype(float)
        weights = ((np.arange(30)+1) % 3)[None]
        ids = np.repeat(np.arange(len(y)), weights[0, patient])
        expected = dr01_metrics(y[ids], margin[ids], "val")
        keys = (task.MONITOR, "val_dr1_recall_at_specificity_90", "val_dr1_recall_at_specificity_95")
        np.testing.assert_allclose(binary_scores(y, margin, patient, weights)[0], [expected[k] for k in keys])
