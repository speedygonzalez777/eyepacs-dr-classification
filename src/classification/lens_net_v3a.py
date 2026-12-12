"""LensNet V3-A with spatial selection among three full-width depthwise filters."""

import torch
from torch import nn
from torchvision.ops import StochasticDepth

from src.classification.lens_net import LENSBackbone, ProgressiveStem, pointwise_layers
from src.classification.lens_net_v2 import (
    DEPTHS, EXPANSIONS, LENS_GENERATION_MODELS as EARLIER_GENERATIONS, LENS_V2,
    V2_DILATIONS, V2_KERNELS, WIDTHS, SqueezeExcitation, StemResidual, TopDownFusion,
    generation_architecture as earlier_architecture,
)


LENS_V3A = "lens_v3a_tiny"
LENS_GENERATION_MODELS = (*EARLIER_GENERATIONS, LENS_V3A)
PINNED_KD_MODELS = (LENS_V2, LENS_V3A)


def generation_architecture(model_name):
    if model_name != LENS_V3A:
        return earlier_architecture(model_name)
    return {
        **earlier_architecture(LENS_V2),
        "depthwise_branch_input": "all_channels",
        "multiscale_gate": "per_branch_pointwise_spatial_softmax",
        "multiscale_gate_initialization": "uniform",
    }


class MultiscaleGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.score = nn.ModuleList(nn.Conv2d(channels, 1, 1) for _ in V2_KERNELS)
        for projection in self.score:
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)
        self.uniform = False

    def forward(self, branches):
        if self.uniform:
            batch, _, height, width = branches[0].shape
            return branches[0].new_full((batch, len(self.score), height, width), 1 / len(self.score),
                                        dtype=torch.float32)
        logits = torch.cat([project(branch) for project, branch in zip(self.score, branches, strict=True)], dim=1)
        return logits.float().softmax(dim=1)


class AdaptiveMultiscaleBlock(nn.Module):
    def __init__(self, channels, expansion, drop_path, channel_attention):
        super().__init__()
        self.depthwise = nn.ModuleList(
            nn.Conv2d(channels, channels, kernel, padding=dilation * (kernel // 2),
                      dilation=dilation, groups=channels, bias=False)
            for kernel, dilation in zip(V2_KERNELS, V2_DILATIONS, strict=True)
        )
        self.gate = MultiscaleGate(channels)
        self.pointwise = pointwise_layers(channels, channels * expansion)
        self.channel_attention = SqueezeExcitation(channels) if channel_attention else nn.Identity()
        self.drop_path = StochasticDepth(drop_path, mode="row")

    def forward(self, x):
        branches = tuple(conv(x) for conv in self.depthwise)
        first, second, third = self.gate(branches).split(1, dim=1)
        spatial = torch.addcmul(branches[0] * first, branches[1], second)
        spatial = torch.addcmul(spatial, branches[2], third).to(branches[0].dtype)
        return x + self.drop_path(self.channel_attention(self.pointwise(spatial)))


class LensV3A(LENSBackbone):
    def __init__(self, *, dropout=0.2, drop_path=0.05):
        stem = ProgressiveStem(WIDTHS[0])
        stem.insert(3, StemResidual(WIDTHS[0] // 2))
        super().__init__(
            WIDTHS, DEPTHS, stem,
            lambda stage, width, last, rate: AdaptiveMultiscaleBlock(
                width, EXPANSIONS[stage], rate, channel_attention=stage > 0 and last,
            ),
            lambda: TopDownFusion(WIDTHS), dropout=dropout, drop_path=drop_path,
        )

    def set_uniform_scales(self, enabled=True):
        """Use fixed 1/3 weights with the same branches and checkpoint."""
        for stage in self.stages:
            for block in stage:
                block.gate.uniform = enabled
