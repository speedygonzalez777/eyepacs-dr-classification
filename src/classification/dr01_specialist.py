"""A local specialist that only redistributes the global DR0/DR1 probability mass."""
import math
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from src.classification.lens_dual import DetailEncoder, DetailPooling, encode_detail


SPECIALIST_MODEL = "lens_dual_tiny_dr01"
SPECIALIST_EXPERIMENT = "lens_dual_tiny_dr01_specialist"
SOURCE_EXPERIMENT = "lens_tiny_5class_kd_f2"
SOURCE_RUN = "20261206T162657Z-519f1bca"
SOURCE_FILENAME = "best_val_ce_model.pt"
SOURCE_EPOCH = 72
SOURCE_SHA256 = "cff1e5048fc4d3fc6c535b9a972458cf0dced330e1f909064146f83e403657fc"


class SpecialistOutputs(NamedTuple):
    conditional: torch.Tensor
    global_log_probs: torch.Tensor
    soft: torch.Tensor
    strict_labels: torch.Tensor
    routed: torch.Tensor
    attention: torch.Tensor


def fuse_dr01(global_logits, delta):
    base = global_logits.float().log_softmax(dim=1)
    pair_mass = torch.logsumexp(base[:, :2], dim=1)
    margin = global_logits[:, 1].float() - global_logits[:, 0].float() + delta.float()
    pair = pair_mass[:, None] + F.logsigmoid(torch.stack((-margin, margin), dim=1))
    return torch.cat((pair, base[:, 2:]), dim=1)


class DR01SpecialistLoss(nn.BCEWithLogitsLoss):
    def __init__(self, counts, pos_weight=None):
        if len(counts) != 2 or min(counts) <= 0:
            raise ValueError("Specialist training requires DR0 and DR1.")
        weight = math.sqrt(counts[0] / counts[1]) if pos_weight is None else pos_weight
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("Specialist pos_weight must be positive and finite.")
        super().__init__(pos_weight=torch.tensor(weight, dtype=torch.float32))


class LensDR01Specialist(nn.Module):
    def __init__(self, global_branch, dropout=.2):
        super().__init__()
        self.global_branch = global_branch.requires_grad_(False).eval()
        self.detail_encoder = DetailEncoder()
        self.detail_pool = DetailPooling()
        self.correction = nn.Sequential(
            nn.Linear(256, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1),
        )
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def train(self, mode=True):
        super().train(mode)
        self.global_branch.eval()
        return self

    @torch.no_grad()
    def global_logits(self, image):
        return self.global_branch(image).float()

    def _local(self, image, support):
        embedding, attention = encode_detail(self.detail_encoder, self.detail_pool, image, support)
        return self.correction(embedding).squeeze(1).float(), attention

    def training_margin(self, global_image, detail_image, support=None):
        logits = self.global_logits(global_image)
        delta, _ = self._local(detail_image, support)
        return logits[:, 1] - logits[:, 0] + delta

    def forward(self, global_image, detail_image, support=None, *, mode="soft"):
        logits = self.global_logits(global_image)
        if mode == "soft":
            delta, _ = self._local(detail_image, support)
            return fuse_dr01(logits, delta)
        if mode not in ("conditional", "strict"):
            raise ValueError(f"Unknown specialist inference mode: {mode}")
        base = logits.log_softmax(dim=1)
        original = logits.argmax(dim=1)
        selected = (original < 2).nonzero(as_tuple=True)[0]
        if selected.numel() == 0:
            return original if mode == "strict" else base
        local_mask = None if support is None else support.index_select(0, selected)
        delta, _ = self._local(detail_image.index_select(0, selected), local_mask)
        fused = fuse_dr01(logits.index_select(0, selected), delta)
        if mode == "strict":
            return original.index_copy(0, selected, fused[:, :2].argmax(dim=1))
        return base.index_copy(0, selected, fused)

    def forward_heads(self, global_image, detail_image, support=None):
        return self.heads_from_logits(self.global_logits(global_image), detail_image, support)

    def heads_from_logits(self, logits, detail_image, support=None):
        # A combined evaluation shares the soft-mode local pass.
        delta, attention = self._local(detail_image, support)
        soft = fuse_dr01(logits, delta)
        base = logits.log_softmax(dim=1)
        original = logits.argmax(dim=1)
        routed = original < 2
        conditional = torch.where(routed[:, None], soft, base)
        strict = torch.where(routed, conditional[:, :2].argmax(dim=1), original)
        return SpecialistOutputs(conditional, base, soft, strict, routed, attention)
