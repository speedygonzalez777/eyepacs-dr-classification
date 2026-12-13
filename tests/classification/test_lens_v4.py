from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch, Mock

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from torch.utils.data import TensorDataset

from src.classification import train_lens_v4 as trainer
from src.classification.grade_resume import _publish_file
from src.classification.lens_v4 import BoundaryHead, VARIANTS, compose, objective
from src.classification.lens_v4_data import check_patients, load_head, teacher_key, teacher_targets


def inputs():
    rows, vectors = {}, {}
    for j, s in enumerate(("train", "val")):
        ids = np.arange(15) + 100*j
        rows[s] = pd.DataFrame(dict(level=np.arange(15) % 5, image=[f"{i}_left" for i in ids],
                                    split=s, patient_id=ids))
        vectors[s] = torch.randn(15, 448)
    return rows, vectors, dict(manifest_sha256="unit", sample=3)


class V4Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_exact_factorization_extreme_logits(self):
        raw = torch.randn(7, 5) * 100
        scores = compose(raw[:, :3], raw[:, 3:4], raw[:, 4:])
        self.assertTrue(scores.isfinite().all())
        p = scores.exp()
        torch.testing.assert_close(torch.stack([p[:, :2].sum(1), p[:, 2:4].sum(1), p[:, 4]], 1),
                                   raw[:, :3].softmax(1), atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(scores[:, 1]-scores[:, 0], raw[:, 3], atol=5e-5, rtol=1e-5)
        torch.testing.assert_close(scores[:, 3]-scores[:, 2], raw[:, 4], atol=5e-5, rtol=1e-5)

    def test_masks_and_initialization(self):
        x = torch.randn(12, 448)
        y = x.clone()
        y[:, 192:] *= -1
        z = x.clone()
        z[:, :192] *= -1
        heads = {}
        for variant in VARIANTS:
            torch.manual_seed(10)
            heads[variant] = trainer.make_head(variant, x).eval()
        torch.testing.assert_close(heads["split"](x), heads["split_kd23"](x))
        for variant in ("flat_g", "factor_g"):
            torch.testing.assert_close(heads[variant](x), heads[variant](y))
        a, b, c = (heads["split"](t) for t in (x, y, z))
        torch.testing.assert_close(a[:, 2:], b[:, 2:])
        torch.testing.assert_close(a[:, 1]-a[:, 0], c[:, 1]-c[:, 0])
        self.assertGreater((a[:, 1]-b[:, 1]).abs().max(), .01)
        torch.testing.assert_close(heads["factor_g"](x)[:, 2:], a[:, 2:])
        with self.assertRaises(ValueError):
            BoundaryHead("split", torch.zeros(448), torch.zeros(448))

    def test_kd_only_changes_the_23_branch(self):
        x = torch.randn(10, 448)
        y = torch.arange(10) % 5
        head = trainer.make_head("split", x).eval()
        s = head(x)
        t = torch.randn(10)
        before, _ = objective(s, y)
        after, ce = objective(s, y, t)
        torch.testing.assert_close(before, ce)
        gs = list(head.groups.parameters()) + list(head.early.parameters())
        for a,b in zip(torch.autograd.grad(before, gs, retain_graph=True),
                       torch.autograd.grad(after, gs, retain_graph=True)):
            torch.testing.assert_close(a,b,rtol=1e-4,atol=1e-6)
        self.assertFalse(torch.allclose(before,after))
        outside = (y != 2) & (y != 3)
        loss, ce = objective(s[outside], y[outside], t[outside])
        torch.testing.assert_close(loss, ce)
        after.backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in head.parameters()))

    def test_ce_decomposition(self):
        x = torch.randn(15, 448)
        y = torch.arange(15) % 5
        head = trainer.make_head("split", x)
        p = head(x)
        expected = F.cross_entropy(p,y)
        groups = torch.stack((p[:, :2].logsumexp(1), p[:, 2:4].logsumexp(1), p[:, 4]), 1)
        loss = F.cross_entropy(groups, y//2)
        for low in (0, 2):
            mask = (y//2)==low//2
            loss = loss + F.cross_entropy(p[mask,low:low+2], y[mask]-low, reduction="sum")/len(y)
        torch.testing.assert_close(expected,loss)

    def test_no_validation_teacher_and_stale_cache(self):
        rows, _, _ = inputs()
        check_patients(rows)
        with self.assertRaises(ValueError):
            teacher_key(rows["val"], "abc")
        key = teacher_key(rows["train"], "abc")
        self.assertEqual(set(key["grades"]), {2,3})
        with TemporaryDirectory() as tmp, patch("src.classification.lens_v4_data.ROOT",Path(tmp)):
            file = Path(tmp)/"pico23_smoke_3.pt"
            torch.save(dict(key=key,margin=torch.ones(6)),file)
            t,_ = teacher_targets(rows["train"], "abc", 3)
            torch.testing.assert_close(t,torch.tensor([0.,0.,1.,1.,0.]*3))
            with self.assertRaises(ValueError):
                teacher_targets(rows["train"].iloc[::-1],"abc",3)
        rows["val"].loc[0,"patient_id"] = 0
        with self.assertRaises(ValueError):
            check_patients(rows)

    def test_progress_including_short_batch(self):
        x = torch.randn(15,448)
        ds = TensorDataset(x, torch.arange(15)%5, torch.zeros(15))
        head = trainer.make_head("split",x)
        with patch.object(trainer,"TrainingProgress") as progress:
            trainer.train_epoch(head,torch.optim.AdamW(head.parameters()),ds,7,42,"cpu",False)
            progress.assert_called_once_with(3)
            self.assertEqual(progress.return_value.__enter__.return_value.update.call_count,3)

    def test_resume_reproduces_uninterrupted_run_and_rejects_stale_input(self):
        data = inputs()
        params = dict(epochs=2, seed=3, sample=3, batch_size=7, inputs=data)
        def interrupt(*args, **kwargs):
            commit(*args, **kwargs)
            raise InterruptedError
        commit = trainer.commit_epoch
        with (TemporaryDirectory() as tmp, patch.object(trainer, "ROOT", Path(tmp)),
              patch.object(trainer, "new_run_id", side_effect=["complete","interrupted"]),
              redirect_stdout(StringIO()), redirect_stderr(StringIO())):
            full = trainer.train("split", **params)
            with patch.object(trainer,"commit_epoch",interrupt), self.assertRaises(InterruptedError):
                trainer.train("split", **params)
            interrupted = full.with_name("interrupted")
            trainer.train(run=interrupted,inputs=data)
            for k,v in load_head(full,True)[0].state_dict().items():
                torch.testing.assert_close(v,load_head(interrupted,True)[0].state_dict()[k])
            self.assertTrue((interrupted/"best_macro_f1_model.pt").is_file())
            data[2]["manifest_sha256"]="changed"
            with self.assertRaises(ValueError):
                trainer.train(run=interrupted,inputs=data)

    def test_bootstrap_paired_and_grouped(self):
        y = np.arange(10)%5
        a = (y+1)%5
        cm, metric, samples = trainer.paired_stats(y,np.arange(10)//2,[a,a,y],50)
        self.assertEqual(cm[2].trace(),len(y))
        np.testing.assert_array_equal(samples[:,0],samples[:,1])
        np.testing.assert_array_equal(metric[:,0],[0.,0.,1.])

    def test_retry_only_transient_windows_locks(self):
        locked = PermissionError()
        locked.winerror = 32
        tmp=Mock()
        tmp.replace.side_effect=[locked,None]
        with patch("src.classification.grade_resume.time.sleep") as sleep:
            _publish_file(tmp,Path("history.csv"))
            sleep.assert_called_once()
        tmp.replace.side_effect = PermissionError("permanent")
        with self.assertRaises(PermissionError):
            _publish_file(tmp,Path("history.csv"))
