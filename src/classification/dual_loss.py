"""Image-level deep supervision for the global and local branches."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class DualGradeLoss(nn.Module):
    def __init__(self, train_counts, local_weight: float, distillation=None):
        super().__init__()
        counts = torch.tensor(train_counts, dtype=torch.float32)
        if counts.shape != (5,) or (counts <= 0).any():
            raise ValueError("Dual local supervision requires all five grades in the training split.")
        if not math.isfinite(local_weight) or local_weight < 0:
            raise ValueError("Local loss weight must be finite and nonnegative.")
        self.register_buffer("class_weights", (counts.max() / counts).sqrt().clamp_max(3))
        self.local_weight = local_weight
        self.distillation = distillation
        self.component_names = (*distillation.component_names, "train_local_ce_loss") if distillation else (
            "train_ce_loss", "train_local_ce_loss",
        )

    def forward(self, logits, local_logits, labels, teacher_logits=None):
        if self.distillation is None:
            main = F.cross_entropy(logits.float(), labels)
            components = (main,)
        else:
            main, *components = self.distillation(logits, labels, teacher_logits)
        local = F.cross_entropy(local_logits.float(), labels, weight=self.class_weights)
        return main + self.local_weight * local, *components, local

    def total_from_means(self, means):
        main = means["train_ce_loss"]
        if self.distillation is not None:
            weight = self.distillation.kd_weight
            main = (1 - weight) * main + weight * means["train_kd_loss"]
        return main + self.local_weight * means["train_local_ce_loss"]
