from dataclasses import replace

import pytest
import torch
from torch.nn import functional as F

from scripts.benchmark_lens_v2 import profile
from src.classification.checkpoint_selection import MACRO_F1_MONITOR, CheckpointSelection
from src.classification.lens_net_v2 import LENS_V2
from src.classification.lens_net_v3a import AdaptiveMultiscaleBlock, LENS_V3A, LensV3A
from src.classification.lens_v3a_diagnostics import ScaleDiagnostics
from src.classification.presets import FIVE_CLASS_CONFIGS, LENS_V2_KD_EXPERIMENT, LENS_V3A_KD_EXPERIMENT


def test_v3a_preserves_the_v2_kd_protocol_and_stages():
    v2 = FIVE_CLASS_CONFIGS[LENS_V2_KD_EXPERIMENT]
    assert FIVE_CLASS_CONFIGS[LENS_V3A_KD_EXPERIMENT] == replace(v2, model_name=LENS_V3A)
    control, adaptive = profile(LENS_V2), profile(LENS_V3A)
    assert adaptive["params"] == 11_873_679
    assert adaptive["macs"] == 8_534_455_488
    assert adaptive["macs_including_blend"] == 8_554_116_288
    for index, shape in enumerate(((64, 128, 128), (128, 64, 64), (288, 32, 32), (512, 16, 16))):
        assert adaptive["operations"][f"stages.{index}"]["shape"] == [1, *shape]
    for group in ("stem", "downsamples.0", "downsamples.1", "downsamples.2", "downsamples.3", "fusion", "classifier"):
        assert adaptive["groups"][group] == control["groups"][group]


def test_gate_initialization_shapes_uniform_ablation_and_bf16_gradients():
    torch.manual_seed(42)
    block = AdaptiveMultiscaleBlock(8, 2, 0, False)
    inputs = torch.randn(2, 8, 11, 13).contiguous(memory_format=torch.channels_last).requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        branches = [conv(inputs) for conv in block.depthwise]
        assert all(branch.shape == inputs.shape and branch.dtype == torch.bfloat16 for branch in branches)
        assert [(conv.kernel_size[0], conv.dilation[0], conv.groups) for conv in block.depthwise] == [
            (3, 1, 8), (5, 1, 8), (5, 2, 8),
        ]
        weights = block.gate(branches)
        assert weights.dtype == torch.float32 and weights.shape == (2, 3, 11, 13)
        torch.testing.assert_close(weights, torch.full_like(weights, 1 / 3), rtol=0, atol=0)
        output = block(inputs)
        loss = output.square().mean()
    assert output.shape == inputs.shape and torch.isfinite(output).all()
    loss.backward()
    assert torch.isfinite(inputs.grad).all()
    for layer in (*block.depthwise, *block.gate.score):
        grad = layer.weight.grad
        assert torch.isfinite(grad).all() and torch.count_nonzero(grad) > 0
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        block.gate.score[0].weight.fill_(1)
        adaptive = block.gate(branches)
        torch.testing.assert_close(adaptive.sum(dim=1), torch.ones_like(adaptive[:, 0]))
        assert adaptive[:, 0].std() > 0
        block.gate.uniform = True
        torch.testing.assert_close(block.gate(branches), weights, rtol=0, atol=0)
    restored = AdaptiveMultiscaleBlock(8, 2, 0, False)
    restored.load_state_dict(block.state_dict(), strict=True)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
        torch.testing.assert_close(restored.gate(branches), adaptive, rtol=0, atol=0)


def test_scale_diagnostics_streams_weights_and_gradients():
    model = LensV3A().eval()
    labels = torch.tensor([0, 3])
    with ScaleDiagnostics(model, gradients=True) as diagnostic:
        diagnostic.start_batch(labels)
        F.cross_entropy(model(torch.randn(2, 3, 32, 32)), labels).backward()
        diagnostic.collect_parameter_gradients()
    result = diagnostic.report()
    assert {row["grade"] for row in result["scales"]} == {"all", "DR0", "DR3"}
    assert len(result["scales"]) == (17 + 4) * 3 * 3
    for row in result["scales"]:
        assert row["mean_weight"] == pytest.approx(1 / 3)
        assert row["normalized_entropy"] == pytest.approx(1)
        assert row["spatial_std"] == row["between_image_std"] == 0
        assert row["activation_rms"] > 0
        assert sum(row["weight_histogram"]) == pytest.approx(1)
    assert len(result["gradients"]) == 17 * 3 * 4
    assert all(row["rms"] > 0 for row in result["gradients"])


def test_a_sub_delta_peak_is_saved_without_resetting_patience():
    select = CheckpointSelection(MACRO_F1_MONITOR, min_delta=.001, patience=2, warmup_epochs=0)
    assert select.update(.6049354393, 61) == (True, False)
    assert select.update(.6054860440, 62) == (True, False)
    assert select.best == .6054860440
    assert select.patience_reference == .6049354393
    assert select.update(.6033619291, 63) == (False, True)
