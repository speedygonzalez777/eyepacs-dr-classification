"""Lightweight Extraction of Nested Spatial Features for five-grade DR."""
from collections.abc import Sequence

import torch
from torch import nn
from torchvision.ops import StochasticDepth


LENS_VARIANTS = {
    "lens_nano": ((32, 64, 128, 256), (2, 2, 4, 3)),
    "lens_tiny": ((48, 96, 192, 384), (2, 3, 6, 3)),
    "lens_base": ((64, 128, 256, 512), (2, 3, 7, 3)),
}


def pointwise_layers(channels: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(
        nn.BatchNorm2d(channels),
        nn.Conv2d(channels, hidden, 1, bias=False),
        nn.BatchNorm2d(hidden),
        nn.GELU(),
        nn.Conv2d(hidden, channels, 1, bias=False),
        nn.BatchNorm2d(channels),
    )


class ProgressiveStem(nn.Sequential):
    def __init__(self, channels: int):
        super().__init__(
            nn.Conv2d(3, channels // 2, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(channels // 2),
            nn.GELU(),
            nn.Conv2d(channels // 2, channels, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.GELU(),
        )


class LENSBlock(nn.Module):
    def __init__(self, channels: int, kernel_sizes: Sequence[int] = (3, 7),
                 expansion_ratio: float = 3, drop_path: float = 0):
        super().__init__()
        if len(kernel_sizes) not in (1, 2) or any(k < 1 or k % 2 == 0 for k in kernel_sizes):
            raise ValueError("Provide one or two positive odd depthwise kernel sizes.")
        if channels % len(kernel_sizes):
            raise ValueError("Channels must divide evenly across the depthwise kernels.")
        hidden = round(channels * expansion_ratio)
        if hidden < 1:
            raise ValueError("Expansion ratio must yield at least one hidden channel.")
        branch_channels = channels // len(kernel_sizes)
        self.depthwise = nn.ModuleList(
            nn.Conv2d(branch_channels, branch_channels, k, padding=k // 2,
                      groups=branch_channels, bias=False)
            for k in kernel_sizes
        )
        self.pointwise = pointwise_layers(channels, hidden)
        self.drop_path = StochasticDepth(drop_path, mode="row")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if len(self.depthwise) == 1:
            spatial = self.depthwise[0](x)
        else:
            first, second = x.chunk(2, dim=1)
            spatial = torch.cat((self.depthwise[0](first), self.depthwise[1](second)), dim=1)
        return x + self.drop_path(self.pointwise(spatial))


class SpatialAttentionPool(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.maps = nn.Conv2d(channels, 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = self.maps(x).flatten(2).softmax(dim=-1)
        return torch.bmm(weights, x.flatten(2).transpose(1, 2)).flatten(1)


class NestedSpatialFusion(nn.Module):
    def __init__(self, widths: Sequence[int], spatial_attention: bool):
        super().__init__()
        attention_widths = widths[:2] if spatial_attention else ()
        self.attention = nn.ModuleList(SpatialAttentionPool(c) for c in attention_widths)
        self.out_features = sum(widths) + 2 * sum(attention_widths)

    def forward(self, features: Sequence[torch.Tensor]) -> torch.Tensor:
        pooled = []
        for stage, x in enumerate(features):
            pooled.append(x.mean(dim=(2, 3)))
            if stage < len(self.attention):
                pooled.append(self.attention[stage](x))
        return torch.cat(pooled, dim=1)


class LENSBackbone(nn.Module):
    def __init__(self, widths, depths, stem, make_block, make_fusion, *, dropout, drop_path):
        super().__init__()
        self.stem = stem
        self.downsamples = nn.ModuleList([nn.Identity()] + [
            nn.Sequential(nn.Conv2d(source, target, 2, stride=2, bias=False), nn.BatchNorm2d(target))
            for source, target in zip(widths, widths[1:])
        ])
        rates = iter(drop_path * i / (sum(depths) - 1) for i in range(sum(depths)))
        self.stages = nn.ModuleList(
            nn.Sequential(*(
                make_block(stage, width, index == depth - 1, next(rates)) for index in range(depth)
            ))
            for stage, (width, depth) in enumerate(zip(widths, depths, strict=True))
        )
        self.fusion = make_fusion()
        self.classifier = nn.Sequential(
            nn.Linear(self.fusion.out_features if self.fusion else widths[-1], 192),
            nn.LayerNorm(192),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(192, 5),
        )

    def _pooled_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        features = []
        for downsample, stage in zip(self.downsamples, self.stages, strict=True):
            x = stage(downsample(x))
            if self.fusion is not None:
                features.append(x)
        return self.fusion(features) if self.fusion is not None else x.mean(dim=(2, 3))

    def forward_embedding(self, x: torch.Tensor) -> torch.Tensor:
        pooled = self._pooled_features(x)
        for index in range(len(self.classifier) - 1):
            pooled = self.classifier[index](pooled)
        return pooled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self._pooled_features(x))


class LENSNet(LENSBackbone):
    def __init__(self, variant: str, *, kernel_sizes: Sequence[int] = (3, 7),
                 expansion_ratio: float = 3, nested_fusion: bool = True,
                 spatial_attention: bool = True, dropout: float = 0.2, drop_path: float = 0.05):
        if not nested_fusion and spatial_attention:
            raise ValueError("Spatial attention requires nested fusion.")
        widths, depths = LENS_VARIANTS[variant]
        super().__init__(
            widths, depths, ProgressiveStem(widths[0]),
            lambda stage, width, last, rate: LENSBlock(width, kernel_sizes, expansion_ratio, rate),
            lambda: NestedSpatialFusion(widths, spatial_attention) if nested_fusion else None,
            dropout=dropout, drop_path=drop_path,
        )
