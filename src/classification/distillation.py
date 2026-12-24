"""Soft-target distillation for the five-grade classifier."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from src.classification.lens_losses import ordinal_bce


class GradeDistillationLoss(nn.Module):
    def __init__(self, teacher: nn.Module, temperature: float, kd_weight: float, ordinal_weight: float = 0.0):
        super().__init__()
        if not math.isfinite(temperature) or temperature <= 0 or not 0 <= kd_weight <= 1:
            raise ValueError("Distillation requires a positive finite temperature and a weight in [0, 1].")
        if not math.isfinite(ordinal_weight) or ordinal_weight < 0:
            raise ValueError("Ordinal loss weight must be finite and nonnegative.")
        self.teacher = teacher.requires_grad_(False).eval()
        self.temperature = temperature
        self.kd_weight = kd_weight
        self.ordinal_weight = ordinal_weight
        self.component_names = ("train_ce_loss", "train_kd_loss")
        if ordinal_weight:
            self.component_names += ("train_ordinal_loss",)

    def train(self, mode: bool = True):
        super().train(mode)
        self.teacher.eval()
        return self

    @torch.no_grad()
    def teacher_logits(self, images: torch.Tensor) -> torch.Tensor:
        return self.teacher(images)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor, teacher_logits: torch.Tensor
                ) -> tuple[torch.Tensor, ...]:
        logits = logits.float()
        ce = F.cross_entropy(logits, labels)
        temperature = self.temperature
        kd = F.kl_div(
            F.log_softmax(logits / temperature, dim=1),
            F.log_softmax(teacher_logits.detach().float() / temperature, dim=1),
            log_target=True,
            reduction="batchmean",
        ) * temperature**2
        total = (1 - self.kd_weight) * ce + self.kd_weight * kd
        if self.ordinal_weight:
            ordinal = ordinal_bce(logits, labels)
            return total + self.ordinal_weight * ordinal, ce, kd, ordinal
        return total, ce, kd


class CachedGradeDistillationLoss(GradeDistillationLoss):
    """Use log(mean probability) as logits for the shared temperature/KL implementation."""

    def __init__(self, names, labels, q, temperature, kd_weight):
        super().__init__(nn.Identity(), temperature, kd_weight)
        self.index = {name: i for i, name in enumerate(names)}
        self.labels = torch.as_tensor(labels, dtype=torch.long, device="cpu")
        if (len(self.index) != len(names) or len(labels) != len(names) or q.shape != (len(names), 5)
                or not torch.isfinite(q).all() or (q < 0).any()
                or not torch.allclose(q.sum(1), torch.ones_like(q[:, 0]), atol=2e-6, rtol=0)):
            raise ValueError("Invalid cached targets")
        self.register_buffer("log_q", q.detach().float().clamp_min(torch.finfo(torch.float32).tiny).log())

    def cached_logits(self, names, labels):
        indices = [self.index[name] for name in names]
        if not torch.equal(self.labels[indices], labels):
            raise ValueError("Training labels differ from cached labels")
        return self.log_q[indices]
