from contextlib import redirect_stdout, redirect_stderr
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from src.classification import train_lens_v4_images as t
from src.classification.dual_data import augment_pair
from src.classification.lens_dual import DetailEncoder, DetailPooling
from src.classification.lens_net_v2 import LENSGenerationNet, LENS_V2
from src.classification.lens_v4 import BoundaryHead, LensV4
from src.classification.lens_v4_images import ImagePairs, EpochOrder


class MiniGlobal(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(3, 5)
        self.downsamples = nn.ModuleList(nn.Linear(5, 5) for _ in range(4))
        self.stages = nn.ModuleList(nn.Linear(5, 5) for _ in range(4))
        self.fusion = nn.Linear(5, 5)
        self.classifier = nn.Linear(5, 192)

    def forward_embedding(self, x):
        x = self.stem(x.mean((2, 3)))
        for ds, stage in zip(self.downsamples, self.stages):
            x = stage(ds(x))
        return self.classifier(self.fusion(x))


class MiniLocal(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Linear(3, 5)
        self.stages = nn.Sequential(*(nn.Linear(5, 5) for _ in range(5)))
        self.projection = nn.Linear(5, 256)


class MiniV4(LensV4):
    def __init__(self):
        super().__init__(MiniGlobal(), MiniLocal(), nn.Linear(256, 256),
                         BoundaryHead("split", torch.zeros(448), torch.ones(448)))

    def features(self, g, local, mask):
        enc = self.local_encoder
        vec = self.local_pool(enc.projection(enc.stages(enc.stem(local.mean((2, 3))))))
        return torch.cat((self.global_encoder.forward_embedding(g), vec), 1)


def batches(size):
    gen = torch.Generator().manual_seed(7)
    values = (torch.randn(10, 3, 2, 2, generator=gen), torch.randn(10, 3, 4, 4, generator=gen),
              torch.ones(10, 1, 4, 4), torch.arange(10) % 5, torch.arange(10))
    return [tuple(x[i:i+size] for x in values) for i in range(0, 10, size)]


class FakeLoader(list):
    def __init__(self, *args, **kwargs):
        super().__init__(batches(3))
        self.sampler = EpochOrder(self)


class ImageTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(42)

    def test_real_encoders_ce_only_and_bn_state(self):
        for variant in ("flat_both", "split"):
            g = LENSGenerationNet(LENS_V2)
            g.classifier[-1] = nn.Identity()
            model = LensV4(g, DetailEncoder(), DetailPooling(),
                           BoundaryHead(variant, torch.zeros(448), torch.ones(448)))
            opt = t.build_optimizer(model)
            cfg = t.ImageConfig(variant)
            for epoch in (1, 10):
                t.configure_epoch(opt, cfg, epoch)
                model.train()
                self.assertTrue(model.head.training)
                self.assertFalse(any(m.training for m in model.modules() if isinstance(m, nn.BatchNorm2d)))
                x = torch.randn(2, 3, 64, 64)
                detail = torch.randn(2, 3, 384, 384)
                mask = torch.ones(2, 1, 384, 384, dtype=torch.bool)
                y = model(x, detail, mask)
                F.cross_entropy(y, torch.tensor([1, 3])).backward()
                t.check_gradients(opt)
                self.assertEqual(next(g.stem.parameters()).grad is None, epoch == 1)
                self.assertEqual(next(model.local_encoder.stem.parameters()).grad is None, epoch == 1)
                self.assertTrue(torch.isfinite(y).all())

    def test_release_plan_and_weight_updates(self):
        model = MiniV4()
        cfg = t.ImageConfig("split")
        opt = t.build_optimizer(model)
        for phase, epoch in enumerate(t.OPEN):
            old = {id(p): p.detach().clone() for p in model.parameters()}
            rates = t.configure_epoch(opt, cfg, epoch)
            self.assertGreater(rates["lr_global_readout"], rates["lr_detail_readout"])
            with redirect_stderr(StringIO()):
                t.train_batches(model, batches(10), torch.randn(10,448), opt, torch.device("cpu"), 1,
                                audit=t.check_gradients)
            for group in opt.param_groups:
                self.assertEqual(group["phase"] <= phase, group["lr"] > 0)
                self.assertEqual(group["phase"] <= phase,
                                 any(not torch.equal(p, old[id(p)]) for p in group["params"]))

    def test_full_split_release_counts_rates_and_gradients(self):
        cfg = t.ImageConfig("split", full_split=True, epochs=40)
        g = LENSGenerationNet(LENS_V2)
        g.classifier[-1] = nn.Identity()
        model = LensV4(g, DetailEncoder(), DetailPooling(),
                       BoundaryHead("split", torch.zeros(448), torch.ones(448)))
        opt = t.build_optimizer(model, cfg.plan)
        self.assertEqual(cfg.openings, (1, 6, 11))
        for epoch, count, peak in [(1, 86917, 3e-4), (6, 8622153, 6e-5), (11, 13711613, 3e-5)]:
            ramp = t.configure_epoch(opt, cfg, epoch)
            rates = t.configure_epoch(opt, cfg, epoch + 1)
            self.assertAlmostEqual(rates["lr_head"], peak)
            self.assertEqual(ramp["lr_head"], rates["lr_head"] / 2)
            self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad), count)
            self.assertEqual(model.local_pool.gate.weight.requires_grad, epoch >= 6)
            for encoder in (g, model.local_encoder):
                self.assertEqual(next(encoder.stem.parameters()).requires_grad, epoch == 11)
                self.assertEqual(next(encoder.stages[-1].parameters()).requires_grad, epoch >= 6)
            model.train()
            z = model(torch.randn(2, 3, 64, 64), torch.randn(2, 3, 384, 384),
                      torch.ones(2, 1, 384, 384, dtype=torch.bool))
            F.cross_entropy(z, torch.tensor([1, 3])).backward()
            t.check_gradients(opt)
            self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))
        end = t.configure_epoch(opt, cfg, 40)
        for name, rate in rates.items():
            self.assertAlmostEqual(end[name], rate * .05)

    def test_full_split_independent_selection_and_patience(self):
        cfg = t.ImageConfig("split", full_split=True, epochs=40)
        selection, best = t.new_selection(cfg), {}
        scores = {t.MACRO_F1_MONITOR: .62, t.F2_MONITOR: .7, t.GRADE_CE_MONITOR: .6,
                  "val_pair_01_ap": .5, "val_binary_roc_auc": .9}
        for epoch in range(1, 26):
            if epoch == 2:
                scores.update(val_pair_01_ap=.51, val_5class_macro_f1=.61)
            if epoch == 3:
                scores["val_binary_roc_auc"] = .91
            paths, stop = t.select_epoch(cfg, selection, best, scores, epoch)
            self.assertEqual(stop, epoch == 25)
            if epoch == 2:
                self.assertEqual(paths, {"best_dr01_ap_model.pt": "val_pair_01_ap"})
            if epoch == 3:
                self.assertEqual(paths, {"best_roc_auc_model.pt": "val_binary_roc_auc"})
        self.assertEqual(selection.best, .62)

    def test_full_split_resume_both_releases(self):
        cfg = t.ImageConfig("split", epochs=4, sample=2, workers=0, batch_size=3, accumulation=2, full_split=True)
        rows, data = dict(train=None, val=None), {"manifest_sha256": "synthetic"}

        def setup(seed):
            torch.manual_seed(seed)
            return torch.device("cpu")

        def initialize(cfg, device):
            return MiniV4(), rows, None, data, t.FULL_SOURCE

        with (TemporaryDirectory() as tmp, patch.object(t, "ROOT", Path(tmp)),
              patch.object(t, "setup", setup), patch.object(t, "initialize", initialize),
              patch.object(t, "make_loader", FakeLoader), patch.object(t, "full_roster", return_value=(rows, data)),
              patch.object(t, "model_from_checkpoint", side_effect=lambda *_: MiniV4()),
              patch.object(t, "TrainingProgress") as progress, redirect_stdout(StringIO())):
            reference = t.train(cfg, run_id="reference")
            self.assertEqual(progress.return_value.__enter__.return_value.update.call_count, 4 * len(batches(3)))
            part = t.train(cfg, run_id="partial", until=1)
            (part / "best_dr01_ap_model.pt").unlink()
            with patch.object(t, "fit_normalization", side_effect=AssertionError("Refit on resume")):
                t.train(run=part, until=2)
                self.assertTrue((part / "best_dr01_ap_model.pt").exists())
                t.train(run=part)
            a, b = [t.load_run(run)[1] for run in (reference, part)]
            for field in ("history", "early_stopping", "best", "selectors"):
                self.assertEqual(a[field], b[field])
            self.assertTrue(torch.equal(a["rng"].pop("torch"), b["rng"].pop("torch")))
            self.assertEqual(a["rng"], b["rng"])
            left, right = a["checkpoint"], b["checkpoint"]
            torch.testing.assert_close(left["model_state_dict"], right["model_state_dict"], rtol=0, atol=0)
            opt_a, opt_b = left["optimizer_state_dict"], right["optimizer_state_dict"]
            self.assertEqual(opt_a["param_groups"], opt_b["param_groups"])
            torch.testing.assert_close(opt_a["state"], opt_b["state"], rtol=0, atol=0)

    def test_uneven_accumulation_and_physical_progress(self):
        a = MiniV4()
        for module in a.head.modules():
            if isinstance(module, nn.Dropout):
                module.p = 0.
        b = deepcopy(a)
        anchors = torch.randn(10,448)
        for net, physical, accum in [(a, 3, 2), (b, 6, 1)]:
            opt = t.build_optimizer(net)
            t.configure_epoch(opt, t.ImageConfig("split"), 10)
            with patch.object(t, "TrainingProgress") as progress:
                res = t.train_batches(net, batches(physical), anchors, opt, torch.device("cpu"), accum)
                self.assertEqual(res["optimizer_steps"], 2)
                self.assertEqual(res["train_images"], 10)
                self.assertEqual(progress.return_value.__enter__.return_value.update.call_count,
                                 len(batches(physical)))
        for x,y in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(x, y, atol=1e-6, rtol=1e-5)

    def test_augmentation_random_state_and_alignment(self):
        im = np.zeros((512,512,3), np.uint8)
        im[145:255, 78:210] = 230
        big = im.repeat(2,0).repeat(2,1)
        support = big[...,0] > 0
        def views():
            return augment_pair(im, big, support, use_lut=True, rng=np.random.RandomState([42, 4, 2]))
        g,l,m = views()
        for a,b in zip((g,l,m),views()):
            np.testing.assert_array_equal(a,b)
        scaled = (g[...,0] > 100).repeat(2,0).repeat(2,1)
        for other in (m, l[...,0] > 100):
            self.assertGreater((scaled & other).sum()/(scaled | other).sum(), .97)
        self.assertFalse(np.array_equal(im,g))

    def test_only_development_and_repeatable_order(self):
        df = pd.DataFrame(dict(image=[f"{i}_left" for i in range(10)], level=np.arange(10)%5, split="train"))
        for bad in ("val", "other"):
            with self.assertRaises(ValueError):
                ImagePairs(df, bad, 42)
        sampler = EpochOrder(ImagePairs(df, "train", 42))
        sampler.epoch = 6
        expected = list(sampler)
        sampler.epoch = 7
        self.assertNotEqual(list(sampler), expected)
        sampler.epoch = 6
        self.assertEqual(list(sampler), expected)
        self.assertEqual(sorted(i for _, i in expected), list(range(10)))
        with self.assertRaises(ValueError):
            t.ImageConfig("split_kd23")

    def test_stopping_waits_for_unfreezing_and_keeps_old_maximum(self):
        cfg = t.ImageConfig("flat_both")
        selection = t.new_selection(cfg)
        best = {}
        for epoch in range(1,25):
            scores = {t.MACRO_F1_MONITOR: .62 if epoch == 1 else .61,
                      t.F2_MONITOR: .51, t.GRADE_CE_MONITOR: .6}
            paths,stop = t.select_epoch(cfg, selection, best, scores, epoch)
            self.assertEqual(stop, epoch == 24)
            if epoch == 10:
                self.assertIn("best_unfrozen_macro_f1_model.pt", paths)
                self.assertNotIn("best_model.pt", paths)
        self.assertEqual(selection.best,.62)

    def test_resume_across_phase_boundary_restores_rng_and_adam(self):
        cfg = t.ImageConfig("split", epochs=4, sample=2, workers=0, batch_size=3, accumulation=2)
        def setup(seed):
            torch.manual_seed(seed)
            return torch.device("cpu")
        def initialize(cfg, device):
            return MiniV4(), dict(train=None,val=None), torch.randn(10,448), {"manifest_sha256":"synthetic"}, {}
        with (TemporaryDirectory() as tmp, patch.object(t,"ROOT",Path(tmp)),
              patch.object(t,"setup",setup), patch.object(t,"initialize",initialize),
              patch.object(t,"make_loader",FakeLoader), redirect_stdout(StringIO()), redirect_stderr(StringIO())):
            full = t.train(cfg, run_id="full")
            part = t.train(cfg, run_id="part", until=2)
            (part/"history.csv").unlink()
            torch.rand(12)
            t.train(run=part)
            _, reference,_ = t.load_run(full)
            _, resumed,_ = t.load_run(part)
            self.assertEqual(reference["history"],resumed["history"])
            self.assertEqual(reference["early_stopping"],resumed["early_stopping"])
            for name, value in reference["checkpoint"]["model_state_dict"].items():
                torch.testing.assert_close(value, resumed["checkpoint"]["model_state_dict"][name], rtol=0, atol=0)
            for field in ("val_pair_01_ap","val_pair_23_ap","val_grade_1_ap","val_grade_3_f1",
                          "val_dr1_recall_at_specificity_90","val_dr1_recall_at_specificity_95"):
                self.assertIn(field,resumed["history"][-1])
            self.assertTrue((part/"best_unfrozen_macro_f1_model.pt").is_file())
            t.train(run=part)
            self.assertEqual(len(pd.read_csv(part/"history.csv")),4)
            resumed["checkpoint"]["run_id"] = "alien"
            torch.save(resumed,part/"last_checkpoint.pt")
            with self.assertRaises(ValueError):
                t.train(run=part)
