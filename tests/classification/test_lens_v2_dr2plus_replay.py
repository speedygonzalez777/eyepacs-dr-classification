import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.classification import evaluate_lens_v2_dr2plus as replay


def test_archived_probability_uses_softmax_and_exact_roster(tmp_path):
    rows = pd.DataFrame({"image": ["1_left", "2_right"]})
    logits = np.log([[1., 1., 2., 2., 2.], [3., 1., 1., 1., 2.]])
    path = tmp_path / "val.npz"
    np.savez(path, logits=logits, images=rows.image.to_numpy(dtype=str),
             checkpoint_sha256=replay.CHECKPOINT_SHA256, manifest_sha256="fixture")
    np.testing.assert_allclose(replay.archived_validation(rows, "fixture", path), [.75, .5])
    with pytest.raises(ValueError, match="manifest order"):
        replay.archived_validation(rows.iloc[::-1], "fixture", path)
    with pytest.raises(ValueError, match="manifest order"):
        replay.archived_validation(rows, "different_split", path)


def test_test_report_carries_validation_threshold_and_original_grades(tmp_path, monkeypatch):
    validation = pd.DataFrame({"image": ["v0", "v1"], "patient_id": ["1", "2"],
                               "split": ["val"] * 2, "level": [1, 2]})
    validation_scores = np.array([.1, .2])
    report = replay.metrics(validation.level.to_numpy(), validation_scores, .2)
    # Refitting on test could achieve perfect specificity at 0.6.
    test = pd.DataFrame({"image": ["t0", "t1"], "patient_id": ["3", "4"],
                         "split": ["test"] * 2, "level": [1, 4]})
    test = pd.concat([test] * 2304, ignore_index=True).assign(image=[f"eye{i}" for i in range(4608)])
    rows = pd.concat([validation, test], ignore_index=True)
    monkeypatch.setattr(replay, "read_dataset", lambda name: (rows, "fixture"))
    monkeypatch.setattr(replay, "infer", lambda *args: np.tile([.3, .6], 2304))
    monkeypatch.setattr(replay, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(replay, "grade_training_device", lambda *a, **kw: (torch.device("cpu"), torch.bfloat16))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "fixture")
    destination = replay.evaluate_test(None, Path("checkpoint.pt"), validation, validation_scores, report, "fixture")
    result = json.loads((destination / "report.json").read_text(encoding="utf-8"))
    test_point = result["test"]["validation_threshold"]
    assert test_point["threshold"] == .2
    assert test_point["specificity"] == 0
    assert test_point["grade_1_pred_1"] == 2304
    assert test_point["grade_4_pred_1"] == 2304
    predictions = pd.read_csv(destination / "test_predictions.csv")
    assert predictions.level.iloc[:2].tolist() == [1, 4]
    assert predictions.prediction_validation_threshold.iloc[:2].tolist() == [1, 1]
