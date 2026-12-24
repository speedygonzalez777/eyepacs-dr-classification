"""LENS global grading with a shared multi-scale encoder for local retinal patches."""
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from src.classification.lens_net import LENSNet


DUAL_MODEL = "lens_dual_tiny"


def patch_boxes(height: int, width: int, size: int = 288, stride: int = 240):
    if not 0 < stride <= size:
        raise ValueError("Patch stride must be positive and no larger than the patch.")

    def starts(length):
        edge = max(0, length - size)
        grid = list(range(0, edge, stride))
        if len(grid) > 1 and edge - grid[-2] <= size:
            grid.pop()
        if not grid:
            return (0,)
        return tuple(round(i * edge / len(grid)) for i in range(len(grid) + 1))

    return tuple((y, x, y + size, x + size) for y in starts(height) for x in starts(width))


def conv_bn(in_channels, out_channels, kernel=1, stride=1, groups=1):
    return (
        nn.Conv2d(in_channels, out_channels, kernel, stride=stride, padding=kernel // 2, groups=groups, bias=False),
        nn.BatchNorm2d(out_channels),
    )


class DetailBlock(nn.Module):
    def __init__(self, width: int, expansion: int):
        super().__init__()
        hidden = width * expansion
        self.branch = nn.Sequential(
            *conv_bn(width, width, 3, groups=width), nn.GELU(),
            *conv_bn(width, hidden), nn.GELU(),
            *conv_bn(hidden, width),
        )

    def forward(self, x):
        return x + self.branch(x)


class DetailEncoder(nn.Module):
    widths = (24, 48, 96, 192, 256)
    depths = (1, 2, 2, 2, 2)

    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(nn.PixelUnshuffle(2), *conv_bn(12, self.widths[0]), nn.GELU())
        self.stages = nn.ModuleList()
        previous = self.widths[0]
        for index, (width, depth, expansion) in enumerate(zip(self.widths, self.depths, (2, 2, 2, 3, 3), strict=True)):
            downsample = [
                *conv_bn(previous, previous, 3, stride=2, groups=previous), nn.GELU(),
                *conv_bn(previous, width), nn.GELU(),
            ] if index else []
            self.stages.append(nn.Sequential(*downsample, *(DetailBlock(width, expansion) for _ in range(depth))))
            previous = width
        self.projection = nn.Sequential(nn.Linear(2 * sum(self.widths), 256), nn.LayerNorm(256), nn.GELU())

    def spatial_features(self, x):
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
            yield x

    def project_features(self, features):
        pooled = []
        for x in features:
            pooled.extend((x.mean(dim=(2, 3)), x.amax(dim=(2, 3))))
        return self.projection(torch.cat(pooled, dim=1))

    def forward(self, x):
        return self.project_features(self.spatial_features(x))


class DetailPooling(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(256, 64)
        self.content = nn.Linear(256, 64)
        self.attention = nn.Linear(64, 1)
        self.projection = nn.Sequential(nn.Linear(768, 256), nn.LayerNorm(256), nn.GELU())

    def forward(self, patches, valid):
        included = valid.unsqueeze(-1)
        any_valid = included.any(dim=1)
        scores = self.attention(self.content(patches).tanh() * self.gate(patches).sigmoid()).squeeze(-1).float()
        scores = scores.masked_fill(~valid, -torch.inf)
        scores = torch.where(any_valid, scores, 0)
        weights = scores.softmax(dim=1).masked_fill(~valid, 0)
        attended = (patches * weights.to(patches.dtype).unsqueeze(-1)).sum(dim=1)
        maximum = patches.masked_fill(~included, -torch.inf).amax(dim=1)
        maximum = torch.where(any_valid, maximum, 0)
        mean = patches.masked_fill(~included, 0).sum(dim=1) / included.sum(dim=1).clamp_min(1)
        local = self.projection(torch.cat((attended, maximum, mean), dim=1))
        return torch.where(any_valid, local, 0), weights


class DualOutputs(NamedTuple):
    final: torch.Tensor
    global_logits: torch.Tensor
    local_logits: torch.Tensor
    attention: torch.Tensor


def encode_detail(encoder, pool, image, support):
    batch, channels, height, width = image.shape
    if torch.onnx.is_in_onnx_export():
        # The static ONNX input fixes the spatial patch grid used by Python slicing.
        height, width = int(height), int(width)
    boxes = patch_boxes(height, width)
    pad = (0, max(0, 288 - width), 0, max(0, 288 - height))
    if any(pad):
        image = F.pad(image, pad)
        if support is not None:
            support = F.pad(support, pad)
    patches = torch.stack([image[..., y:y2, x:x2] for y, x, y2, x2 in boxes], dim=1)
    valid = torch.ones((batch, len(boxes)), dtype=torch.bool, device=image.device) if support is None else torch.stack([
        support[..., y:y2, x:x2].any(dim=(1, 2, 3)) for y, x, y2, x2 in boxes
    ], dim=1)
    embeddings = encoder(
        patches.reshape(-1, channels, 288, 288).contiguous(memory_format=torch.channels_last),
    ).reshape(batch, len(boxes), 256)
    return pool(embeddings, valid)


class LENSDualNet(nn.Module):
    def __init__(self, global_branch: LENSNet, *, dropout: float = 0.2):
        super().__init__()
        self.global_branch = global_branch
        self.detail_encoder = DetailEncoder()
        self.detail_pool = DetailPooling()
        self.correction = nn.Sequential(nn.Linear(448, 128), nn.LayerNorm(128), nn.GELU(),
                                        nn.Dropout(dropout), nn.Linear(128, 5))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)
        self.local_classifier = nn.Linear(256, 5)

    def _detail(self, image, support):
        return encode_detail(self.detail_encoder, self.detail_pool, image, support)

    def _fuse(self, global_image, detail_image, support):
        global_embedding = self.global_branch.forward_embedding(global_image)
        global_logits = self.global_branch.classifier[-1](global_embedding)
        local, attention = self._detail(detail_image, support)
        correction = self.correction(torch.cat((global_embedding, local), dim=1))
        return global_logits + correction, global_logits, local, attention

    def forward(self, global_image, detail_image, support=None):
        return self._fuse(global_image, detail_image, support)[0]

    def forward_heads(self, global_image, detail_image, support=None):
        final, global_logits, local, attention = self._fuse(global_image, detail_image, support)
        return DualOutputs(final, global_logits, self.local_classifier(local), attention)
