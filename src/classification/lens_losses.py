"""Optional LENS-Net training objectives derived from the five grade logits."""
import math

import torch
from torch import nn
from torch.nn import functional as F


def ordinal_bce(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logits = logits.float()
    # Log odds for P(grade >= k) derived directly from the five logits.
    above = logits[:, 1:].flip((1,)).logcumsumexp(dim=1).flip((1,))
    below = logits[:, :-1].logcumsumexp(dim=1)
    targets = labels[:, None] >= torch.arange(1, 5, device=labels.device)
    return F.binary_cross_entropy_with_logits(above - below, targets.float())


class LENSGradeLoss(nn.Module):
    def __init__(self, ordinal_weight: float, dr01_weight: float, train_grade_counts):
        super().__init__()
        if any(not math.isfinite(weight) or weight < 0 for weight in (ordinal_weight, dr01_weight)):
            raise ValueError("Auxiliary loss weights must be finite and nonnegative.")
        self.ordinal_weight = ordinal_weight
        self.dr01_weight = dr01_weight
        weights = None
        if dr01_weight:
            counts = torch.as_tensor(train_grade_counts, dtype=torch.float32)
            if (counts[:2] <= 0).any():
                raise ValueError("The training split must contain both DR0 and DR1 for balanced BCE.")
            # Normalize by the full training cohort so both grades contribute equally
            # in expectation and each microbatch loss remains a per-image mean.
            weights = counts.sum() / (2 * counts[:2])
        self.register_buffer("dr01_class_weights", weights)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        loss = F.cross_entropy(logits, labels)
        if self.ordinal_weight:
            loss = loss + self.ordinal_weight * ordinal_bce(logits, labels)
        if self.dr01_weight:
            eligible = labels < 2
            # Masked entries make no contribution, including in an empty DR0/DR1 batch.
            pair_logits = torch.where(eligible[:, None], logits[:, :2], 0.0)
            margin = pair_logits[:, 1] - pair_logits[:, 0]
            binary_targets = labels.eq(1).long()
            weights = self.dr01_class_weights[binary_targets] * eligible
            loss = loss + self.dr01_weight * F.binary_cross_entropy_with_logits(
                margin, binary_targets.float(), weight=weights, reduction="sum",
            ) / labels.numel()
        return loss
