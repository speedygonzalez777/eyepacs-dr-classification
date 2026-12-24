from dataclasses import replace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from src.classification import train_lens_v2_dr2plus_finetune as finetune
from src.classification.lens_losses import GroupedDR2PlusLoss
from src.classification.lens_net_v2 import LENS_V2, LENSGenerationNet


@pytest.mark.parametrize("weight", [0.0, 0.5])
def test_grouped_loss_and_gradients_match_binary_probability_and_grade_ce(weight):
    logits = torch.tensor([[2., 1., -1., -.5, .5], [.1, 0., 2., 1., 1.]], requires_grad=True)
    grades = torch.tensor([1, 3])
    loss, (bce, ce) = GroupedDR2PlusLoss(weight)(logits, grades)
    expected_bce = F.binary_cross_entropy(logits.softmax(dim=1)[:, 2:].sum(dim=1), grades.ge(2).float())
    expected = expected_bce + weight * F.cross_entropy(logits, grades)
    torch.testing.assert_close(bce, expected_bce)
    torch.testing.assert_close(ce, F.cross_entropy(logits, grades))
    torch.testing.assert_close(loss, expected)
    grad = torch.autograd.grad(loss, logits)[0]
    torch.testing.assert_close(grad, torch.autograd.grad(expected, logits)[0])


@pytest.mark.parametrize("experiment", finetune.EXPERIMENTS)
def test_trainable_scope_preserves_checkpoint_modules(experiment):
    plan = finetune.load_plan(experiment)
    model = LENSGenerationNet(LENS_V2)
    original_head = model.classifier[-1]
    groups = finetune.configure_model(model, plan)
    finetune.set_training_modes(model, groups)
    assert not model.stem.training and not model.stages[0].training
    expected = {id(p) for modules in groups.values() for module in modules for p in module.parameters()}
    assert {id(p) for p in model.parameters() if p.requires_grad} == expected
    assert not model.stem[1].training
    if plan.frozen_backbone:
        assert model.classifier[-1] is not original_head
        assert model.classifier[-1].out_features == 1
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 193
        assert not model.fusion.training and not model.stages[-1].training
        assert not model.classifier[-2].training
    else:
        assert model.classifier[-1] is original_head
        assert model.classifier[-1].out_features == 5
        assert groups["stage4_fusion"] == (model.downsamples[-1], model.stages[-1], model.fusion)
        assert model.downsamples[-1][1].training and model.classifier[-2].training
        assert not model.downsamples[-2][1].training
    assert isinstance(model.classifier[-1], nn.Linear)


def test_partial_presets_differ_only_in_grade_weight_and_use_historical_schedule():
    pure = finetune.load_plan(finetune.EXPERIMENTS[1])
    aux = finetune.load_plan(finetune.EXPERIMENTS[2])
    assert replace(aux, grade_ce_weight=0) == pure
    assert aux.grade_ce_weight == 0.5
    schedule = [finetune.schedule_factor(i, 2, 15, .1) for i in range(15)]
    assert schedule[:2] == [.5, 1.]
    assert schedule[1:] == sorted(schedule[1:], reverse=True)
    assert schedule[-1] == pytest.approx(.1)
