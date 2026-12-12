"""LensNet V2 and the V1 control with the same stage widths and depths."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import StochasticDepth

from src.classification.lens_net import (
    LENSBackbone, LENSBlock, NestedSpatialFusion, ProgressiveStem, pointwise_layers,
)


LENS_V2 = "lens_v2_tiny"
LENS_V1_CONTROL = "lens_v1_capacity_matched"
LENS_GENERATION_MODELS = (LENS_V2, LENS_V1_CONTROL)
WIDTHS = (64, 128, 288, 512)
DEPTHS = (2, 3, 8, 4)
EXPANSIONS = (2, 2, 3, 3)
V2_KERNELS = (3, 5, 5)
V2_DILATIONS = (1, 1, 2)


def generation_architecture(model_name):
    v2 = model_name == LENS_V2
    return {
        "widths": list(WIDTHS), "depths": list(DEPTHS), "expansions": list(EXPANSIONS),
        "depthwise_kernels": list(V2_KERNELS) if v2 else [3, 7],
        "depthwise_dilations": list(V2_DILATIONS) if v2 else [1, 1],
        "stem_residual": v2, "se_stages": [2, 3, 4] if v2 else [],
        "fusion": "adaptive_top_down" if v2 else "nested_spatial_pooling",
        "fusion_channels": 96 if v2 else None,
    }


class StemResidual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return x + self.branch(x)


class SqueezeExcitation(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.reduce = nn.Linear(channels, channels // 8)
        self.expand = nn.Linear(channels // 8, channels)
        nn.init.zeros_(self.expand.weight)
        nn.init.zeros_(self.expand.bias)

    def forward(self, x):
        pooled = x.mean(dim=(2, 3), dtype=torch.float32)
        logits = self.expand(F.gelu(self.reduce(pooled)))
        weights = (2 * logits.float().sigmoid()).to(x.dtype)
        return x * weights[:, :, None, None]


class MultiscaleLENSBlock(nn.Module):
    def __init__(self, channels, expansion, drop_path, channel_attention):
        super().__init__()
        self.splits = (channels // 2, channels // 4, channels // 4)
        self.depthwise = nn.ModuleList(
            nn.Conv2d(width, width, kernel, padding=dilation * (kernel // 2),
                      dilation=dilation, groups=width, bias=False)
            for width, kernel, dilation in zip(self.splits, V2_KERNELS, V2_DILATIONS, strict=True)
        )
        self.pointwise = pointwise_layers(channels, channels * expansion)
        self.channel_attention = SqueezeExcitation(channels) if channel_attention else nn.Identity()
        self.drop_path = StochasticDepth(drop_path, mode="row")

    def forward(self, x):
        spatial = torch.cat([conv(part) for conv, part in zip(self.depthwise, x.split(self.splits, dim=1), strict=True)],
                            dim=1)
        return x + self.drop_path(self.channel_attention(self.pointwise(spatial)))


class SpatialFusionGate(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # Equivalent to a single 1x1 projection of the concatenation without allocating that map.
        self.lateral = nn.Conv2d(channels, 1, 1)
        self.context = nn.Conv2d(channels, 1, 1, bias=False)
        nn.init.zeros_(self.lateral.weight)
        nn.init.zeros_(self.lateral.bias)
        nn.init.zeros_(self.context.weight)

    def forward(self, lateral, context):
        logits = self.lateral(lateral).float() + self.context(context).float()
        return (2 * logits.sigmoid()).to(context.dtype)


class TopDownFusion(nn.Module):
    def __init__(self, widths, channels=96):
        super().__init__()
        self.laterals = nn.ModuleList(
            nn.Sequential(nn.Conv2d(width, channels, 1, bias=False), nn.BatchNorm2d(channels))
            for width in widths
        )
        self.refine = nn.ModuleList(
            nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
                          nn.BatchNorm2d(channels), nn.GELU())
            for _ in widths[:-1]
        )
        self.gates = nn.ModuleList(SpatialFusionGate(channels) for _ in widths[:2])
        self.attention_map = nn.Conv2d(channels, 1, 1)
        self.out_features = channels * 2

    def forward(self, features):
        x = self.laterals[-1](features[-1])
        for stage in reversed(range(len(self.refine))):
            lateral = self.laterals[stage](features[stage])
            context = F.interpolate(x, size=lateral.shape[-2:], mode="bilinear", align_corners=False)
            if stage < len(self.gates):
                context = context * self.gates[stage](lateral, context)
            x = lateral + context
            x = x + self.refine[stage](x)
        gap = x.mean(dim=(2, 3), dtype=torch.float32)
        weights = self.attention_map(x).flatten(2).float().softmax(dim=-1).to(x.dtype)
        attended = torch.bmm(weights, x.flatten(2).transpose(1, 2)).flatten(1)
        return torch.cat((gap, attended), dim=1)


class LENSGenerationNet(LENSBackbone):
    def __init__(self, model_name, *, dropout=0.2, drop_path=0.05):
        stem = ProgressiveStem(WIDTHS[0])
        if model_name == LENS_V2:
            stem.insert(3, StemResidual(WIDTHS[0] // 2))
            make_block = lambda stage, width, last, rate: MultiscaleLENSBlock(
                width, EXPANSIONS[stage], rate, channel_attention=stage > 0 and last,
            )
            make_fusion = lambda: TopDownFusion(WIDTHS)
        elif model_name == LENS_V1_CONTROL:
            make_block = lambda stage, width, last, rate: LENSBlock(width, (3, 7), EXPANSIONS[stage], rate)
            make_fusion = lambda: NestedSpatialFusion(WIDTHS, spatial_attention=True)
        else:
            raise ValueError(f"Unsupported LensNet generation model: {model_name}")
        super().__init__(WIDTHS, DEPTHS, stem, make_block, make_fusion, dropout=dropout, drop_path=drop_path)
