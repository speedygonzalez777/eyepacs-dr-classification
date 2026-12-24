from dataclasses import replace
import json

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.classification import augmentation_ablation, train_convnext_tiny_5class as grades
from src.classification.class_balanced_sampler import BalancedSamplingWindow, ClassBalancedSampler
from src.classification.fundus_augmentation import HeavyFundusAugmentation, HeavyTransform
from src.classification.presets import FIVE_CLASS_CONFIGS, LENS_V1_AUGMENTATION_ABLATIONS, LENS_V1_AUGMENTATION_REFERENCE


PCA = {"eigenvectors": np.eye(3).tolist(), "eigenvalues": [0.2, 0.1, 0.05]}
LABELS = np.repeat(np.arange(5), [17, 7, 11, 3, 2])


def test_balanced_epoch_cycles_and_validation_windows():
    sampler = ClassBalancedSampler(LABELS)
    first = np.array(list(sampler))
    assert len(first) == len(sampler) == 85
    assert np.bincount(LABELS[first]).tolist() == [17] * 5
    assert len(set(LABELS[first[:16]])) > 1
    for grade, original in enumerate(sampler.indices):
        grade_draws = first[LABELS[first] == grade]
        assert set(grade_draws) == set(original)
        for offset in range(0, len(grade_draws), len(original)):
            cycle = grade_draws[offset:offset + len(original)]
            assert len(set(cycle)) == len(cycle)
    assert list(ClassBalancedSampler(LABELS)) == first.tolist()
    sampler.set_epoch(1)
    second = list(sampler)
    assert second != first.tolist()
    both = np.concatenate((first, second))
    for grade, original in enumerate(sampler.indices):
        grade_draws = both[LABELS[both] == grade]
        for offset in range(0, len(grade_draws), len(original)):
            cycle = grade_draws[offset:offset + len(original)]
            assert len(set(cycle)) == len(cycle)
    windows = BalancedSamplingWindow(sampler, len(LABELS))
    actual = []
    for index in range(4):
        windows.set_window(index)
        actual.extend(windows)
    assert actual == (first.tolist() + second)[:len(actual)]
    resumed = BalancedSamplingWindow(ClassBalancedSampler(LABELS), len(LABELS))
    resumed.set_window(2)
    assert list(resumed) == actual[2 * len(LABELS):3 * len(LABELS)]


def test_presets_and_budgets_are_matched(monkeypatch):
    monkeypatch.setattr(augmentation_ablation, "load_rgb_pca", lambda _: PCA)
    rows = pd.DataFrame({"level": LABELS})
    reference = FIVE_CLASS_CONFIGS[LENS_V1_AUGMENTATION_REFERENCE]
    plans = []
    for name in LENS_V1_AUGMENTATION_ABLATIONS:
        cfg = FIVE_CLASS_CONFIGS[name]
        assert cfg == replace(reference, preprocessed=True, prefetch_factor=1)
        plans.append(augmentation_ablation.ablation_plan(name, rows, cfg, "test"))
    assert {(p["augmentation"], p["sampling"]) for p in plans} == {
        ("legacy", "natural_shuffle"), ("heavy", "natural_shuffle"),
        ("legacy", "class_balanced"), ("heavy", "class_balanced"),
    }
    for plan in plans:
        assert plan["physical_batches_per_validation_interval"] == 3
        assert plan["optimizer_steps_per_validation_interval"] == 2
        assert plan["optimizer_steps_total"] == 240
        assert plan["warmup_optimizer_steps"] == 10
        assert plan["early_stopping"] is False
        assert ("pca" in plan) == (plan["augmentation"] == "heavy")


def test_heavy_geometry_and_color():
    augment = HeavyFundusAugmentation(PCA)
    size = 21
    identity = HeavyTransform(0, 0, 1, size, 0, 0, 0, 0, False, False, np.zeros(3))
    y, x = np.indices((size, size))
    image = np.stack((10 * y, 10 * x, x + y), axis=-1).astype(np.uint8)
    np.testing.assert_array_equal(augment.apply(image, identity), image)
    np.testing.assert_array_equal(augment.apply(image, replace(identity, horizontal_flip=True)), image[:, ::-1])
    np.testing.assert_array_equal(augment.apply(image, replace(identity, vertical_flip=True)), image[::-1, :])
    np.testing.assert_array_equal(augment.apply(image, replace(identity, angle=90)), np.rot90(image))
    shifted = augment.apply(image, replace(identity, dx=2, dy=-3))
    np.testing.assert_array_equal(shifted[:-3, 2:], image[3:, :-2])
    sheared = augment.apply(image, replace(identity, shear=np.rad2deg(np.arctan(0.2))))
    np.testing.assert_array_equal(sheared[15, 11], image[15, 10])
    zoomed = augment.apply(image, replace(identity, zoom=1.25))
    np.testing.assert_array_equal(zoomed[10, 15], image[10, 14])
    cropped = augment.apply(image, replace(identity, crop_size=17, top=3, left=1))
    np.testing.assert_array_equal(cropped[10, 10], image[11, 9])
    lit = augment.apply(image, replace(identity, alpha=np.array([2.0, -1.0, 0.1])))
    expected = np.clip(image.astype(float) + [102.0, -25.5, 1.275], 0, 255)
    np.testing.assert_allclose(lit, expected, atol=1e-5)
    assert lit.dtype == np.float32


def test_heavy_parameter_sampling():
    rng = np.random.RandomState(42)
    transforms = [HeavyFundusAugmentation.sample(512, rng) for _ in range(2000)]
    assert all(0 <= t.angle <= 360 and -20 <= t.shear <= 20 and .77 <= t.zoom <= 1.3 for t in transforms)
    assert all(435 <= t.crop_size <= 486 and -25 <= t.dx <= 25 and -25 <= t.dy <= 25 for t in transforms)
    assert all(0 <= t.top <= 512 - t.crop_size and 0 <= t.left <= 512 - t.crop_size for t in transforms)
    assert len({(t.horizontal_flip, t.vertical_flip) for t in transforms}) == 4
    assert len({t.angle for t in transforms}) == len(transforms)
    assert np.std([t.alpha for t in transforms]) == pytest.approx(.1, abs=.005)


def test_ablation_lr_is_the_reference_schedule_in_optimizer_steps():
    config = FIVE_CLASS_CONFIGS[LENS_V1_AUGMENTATION_REFERENCE]
    rates = [config.learning_rate * grades.warmup_cosine(epoch, config.warmup_epochs, config.num_epochs)
             for epoch in range(config.num_epochs)]
    assert rates[0] == pytest.approx(6e-5)
    assert rates[4:6] == pytest.approx([3e-4, 3e-4])
    assert 0 < rates[-1] < rates[6]


def test_model_initialization_is_shared_across_the_four_presets():
    signatures = []
    for name in LENS_V1_AUGMENTATION_ABLATIONS:
        config = FIVE_CLASS_CONFIGS[name]
        torch.manual_seed(config.random_seed)
        model = grades.create_grade_model(False, config.classifier_dropout, config.model_name, config=config)
        signatures.append(torch.cat([parameter.detach().flatten() for parameter in model.parameters()]))
    assert all(torch.equal(signatures[0], signature) for signature in signatures[1:])


@pytest.mark.filterwarnings("ignore:Detected call of .*lr_scheduler.step")
def test_fixed_budget_resumes_without_early_exit(tmp_path, monkeypatch):
    """Exercise the epoch controller with a stub that performs zero optimizer updates."""
    experiment = "lens_tiny_5class_aug_ablation_oversampling"
    config = replace(FIVE_CLASS_CONFIGS[experiment], num_epochs=4, warmup_epochs=0, early_stopping_patience=1)
    train_rows = pd.DataFrame({"level": LABELS, "split": "train"})
    val_rows = pd.DataFrame({"level": np.arange(5), "split": "val"})
    monkeypatch.setattr(grades, "read_dataset", lambda *args, **kwargs: (pd.concat([train_rows, val_rows]), "test"))
    monkeypatch.setattr(grades, "grade_training_device", lambda *args: (torch.device("cpu"), None))
    monkeypatch.setattr(grades, "create_grade_model", lambda *args, **kwargs: nn.Linear(5, 5))

    def load(rows, split, config, *, use_grade_labels, balance_classes=False):
        labels = rows.loc[rows.split.eq(split), "level"].to_numpy(copy=True)
        sampler = BalancedSamplingWindow(ClassBalancedSampler(labels), len(labels)) if balance_classes else None
        data = TensorDataset(torch.eye(5)[labels], torch.tensor(labels))
        return DataLoader(data, batch_size=config.batch_size, sampler=sampler,
                          generator=torch.Generator().manual_seed(config.random_seed))

    monkeypatch.setattr(grades, "create_dataloader", load)
    observed_windows = {}
    interrupted = False

    def collect_draws(model, loader, *args, **kwargs):
        nonlocal interrupted
        window = loader.sampler.window
        if window == 2 and not interrupted:
            interrupted = True
            raise RuntimeError("Simulated interruption")
        observed_windows[window] = list(loader.sampler)
        return 0.5

    monkeypatch.setattr(grades, "train_one_epoch", collect_draws)
    directory = tmp_path / "oversampling"
    with pytest.raises(RuntimeError, match="Simulated interruption"):
        grades.run_five_class(directory, experiment, config=config, pretrained=False)
    assert list(observed_windows) == [0, 1]
    grades.run_five_class(directory, resume=True)
    assert list(observed_windows) == [0, 1, 2, 3]
    stream = ClassBalancedSampler(LABELS)
    expected = np.concatenate([stream.epoch_indices(0), stream.epoch_indices(1)])[:4 * len(LABELS)]
    assert sum(observed_windows.values(), []) == expected.tolist()
    history = pd.read_csv(directory / "history.csv", float_precision="round_trip")
    assert history.optimizer_steps.tolist() == [2, 4, 6, 8]
    assert history.learning_rate.tolist() == pytest.approx([
        config.learning_rate * grades.warmup_cosine(epoch, 0, 4) for epoch in range(4)
    ])
    metadata = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    assert metadata["early_stopping_monitor"] is None
    best = torch.load(directory / "best_model.pt", weights_only=True)
    assert best["epoch"] == 1
    assert best["binary_decision_threshold"] == history.val_binary_tuned_threshold.iloc[0]
