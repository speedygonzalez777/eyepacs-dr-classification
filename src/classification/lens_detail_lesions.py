"""Temporary stride-four localization and patch presence supervision for Detail."""
import torch
from torch import nn
import torch.nn.functional as F

from src.classification.detail_lesion_data import GRID
from src.classification.dual_data import specialist_normalize


class LesionPretext(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        self.lateral = nn.ModuleList(nn.Sequential(
            nn.Conv2d(width, 32, 1, bias=False), nn.GroupNorm(8, 32)
        ) for width in encoder.widths)
        self.spatial = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.GroupNorm(8, 32),
                                     nn.GELU(), nn.Dropout2d(.1), nn.Conv2d(32, 4, 1))
        nn.init.constant_(self.spatial[-1].bias, -2.)
        self.presence = nn.Sequential(nn.Dropout(.2), nn.Linear(256, 4))
        for name, value in (("mean", [.485, .456, .406]), ("std", [.229, .224, .225])):
            self.register_buffer(name, torch.tensor(value).view(3, 1, 1), persistent=False)
        self.register_buffer("bits", torch.tensor([1, 2, 4, 8, 16], dtype=torch.uint8), persistent=False)

    def train(self, mode=True):
        super().train(mode)
        # Keep EyePACS running statistics under biased crop sampling, learn affine parameters.
        for module in self.encoder.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    def localize(self, features):
        size = features[1].shape[-2:]
        out = self.lateral[0](F.max_pool2d(features[0], 2))
        for layer, feature in zip(self.lateral[1:], features[1:], strict=True):
            out = out + F.interpolate(layer(feature), size=size, mode="bilinear", align_corners=False)
        return self.spatial(out).float()

    def forward(self, rgb):
        features = list(self.encoder.spatial_features(specialist_normalize(rgb, self.mean, self.std)))
        return self.localize(features), self.presence(self.encoder.project_features(features)).float()

    def labels(self, packed, known):
        planes = (packed.unsqueeze(-1) & self.bits).ne(0).permute(0, 3, 1, 2).float()
        occupied = F.max_pool2d(planes, GRID)
        truth = occupied[:, :4]
        valid = known[:, :, None, None] & ((occupied[:, 4:] > 0) | (truth > 0))
        return truth, valid


def masked_focal(logits, truth, valid):
    # Independent focal objectives with a floor for rare/absent positives in a batch.
    n = valid.sum((0, 2, 3))
    count = (truth * valid).sum((0, 2, 3))
    bce = F.binary_cross_entropy_with_logits(logits, truth, reduction="none")
    focal = bce * (truth - logits.sigmoid()).square()
    spatial = (focal * valid).sum((0, 2, 3)) / torch.maximum(count, n * .005).clamp_min(1)
    return spatial.sum() / (n > 0).sum().clamp_min(1)


def masked_loss(logits, presence, truth, valid):
    spatial = masked_focal(logits, truth, valid)
    patch = F.binary_cross_entropy_with_logits(presence, (truth * valid).amax((2, 3)), reduction="none")
    keep = valid.any((2, 3))
    auxiliary = (patch * keep).sum() / keep.sum().clamp_min(1)
    return spatial + .15 * auxiliary, spatial, auxiliary


def forward_batch(model, batch, device):
    packed, known = (t.to(device, non_blocking=True) for t in batch)
    truth, valid = model.labels(packed[:, :, :, 3], known)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits, presence = model(packed[:, :, :, :3].contiguous())
    losses = masked_loss(logits, presence, truth, valid)
    return torch.stack(losses), logits.detach(), truth, valid
