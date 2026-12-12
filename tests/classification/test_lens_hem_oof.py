import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts import run_lens_hem_oof as queue
from scripts.run_lens_hem_oof import fold_rosters, plan_folds


class PatientOOFTests(unittest.TestCase):
    def test_outer_and_inner_folds_keep_whole_patients_apart(self):
        labels = pd.DataFrame([
            {"image": f"{patient}_{eye}", "patient_id": str(patient), "level": (patient + eye) % 5}
            for patient in range(250) for eye in (0, 1)
        ])
        for n in (3, 5):
            with self.subTest(folds=n):
                assignments, seed = plan_folds(labels, n)
                self.assertEqual(set(assignments), set(range(1, n + 1)))
                held_out = []
                for fold in range(1, n + 1):
                    fit, patience, scored = fold_rosters(labels, assignments, fold, seed)
                    for part in (fit, patience, scored):
                        self.assertEqual(set(part.level), set(range(5)))
                    for a, b in ((fit, patience), (fit, scored), (patience, scored)):
                        self.assertTrue(set(a.patient_id).isdisjoint(b.patient_id))
                    held_out.extend(scored.index)
                np.testing.assert_array_equal(np.sort(held_out), labels.index.to_numpy())

    def test_interruption_resumes_from_last_epoch_and_scores_only_held_out(self):
        labels = pd.DataFrame([
            {"image": f"image_{i}", "patient_id": str(i), "level": i % 5} for i in range(15)
        ])
        rosters = (labels.iloc[:5], labels.iloc[5:10], labels.iloc[10:])
        settings = {"fold_seed": 42, "global_epochs": 2, "workers": 0}
        x = torch.linspace(-1, 1, 30).reshape(15, 2)

        def fake_loader(rows, _, branch, *, fit=False):
            position = rows.index.to_list()
            y = torch.tensor(rows.level.to_list())
            if fit:
                return DataLoader(TensorDataset(x[position], y), batch_size=3)
            return [(x[position], y, rows.image.to_list())]

        train = queue.train_one_epoch
        interrupted = False

        def interrupt_second_epoch(*args, **kwargs):
            nonlocal interrupted
            if interrupted:
                raise InterruptedError("synthetic interruption")
            interrupted = True
            return train(*args, **kwargs)

        with (TemporaryDirectory() as directory,
              patch.object(queue, "create_grade_model", side_effect=lambda *a, **k: nn.Linear(2, 5)),
              patch.object(queue, "loader", side_effect=fake_loader)):
            path = Path(directory)
            with patch.object(queue, "train_one_epoch", side_effect=interrupt_second_epoch):
                with self.assertRaises(InterruptedError):
                    queue.run_branch(path, "global", rosters, settings, 1, device="cpu")
            first = torch.load(path / "state.pt", weights_only=True)
            self.assertEqual(len(first["history"]), 1)
            with patch.object(queue, "train_one_epoch", wraps=train) as step:
                scores = queue.run_branch(path, "global", rosters, settings, 1, device="cpu")
                self.assertEqual(step.call_count, 1)
            complete = torch.load(path / "state.pt", weights_only=True)
            self.assertEqual([item["epoch"] for item in complete["history"]], [1, 2])
            self.assertEqual(scores.index.tolist(), rosters[2].image.tolist())
            self.assertTrue(set(scores.index).isdisjoint(complete["identity"]["fit_ids"]))
