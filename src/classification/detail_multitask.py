"""Shared Detail Encoder and MIL with separate DR01 and severity heads."""
import math
from itertools import chain
from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from src.classification.detail_dr01 import LensDetailFinetune
from src.classification.dr01_specialist import DR01SpecialistLoss


DETAIL_MULTITASK_1024 = "lens_detail_dr01_multitask_1024"


def severity_head(kind):
    if kind == "linear":
        return nn.Linear(256, 1)
    if kind == "mlp":
        return nn.Sequential(nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1))
    raise ValueError(f"Unknown severity head: {kind}")


class DetailLogits(NamedTuple):
    dr01: torch.Tensor
    severity: torch.Tensor


class LensDetailMultitask(LensDetailFinetune):
    def __init__(self, dropout=.2, *, severity_kind="mlp"):
        super().__init__(dropout)
        self.severity = severity_head(severity_kind)
        self.severity_kind = severity_kind

    def freeze_for_probe(self):
        self.classifier.requires_grad_(False)
        self.set_head_only(True)

    def unfreeze_for_finetune(self):
        self.classifier.requires_grad_(True)
        self.set_head_only(False)

    def train(self, mode=True):
        super().train(mode)
        if self.head_only:
            self.classifier.eval()
        return self

    def forward_heads(self, image, support=None):
        embedding = self.forward_embedding(image, support).float()
        with torch.autocast(embedding.device.type, enabled=False):
            return DetailLogits(self.classifier(embedding).flatten(), self.severity(embedding).flatten())


class MultitaskLoss(nn.Module):
    def __init__(self, counts, severity_weight=.5):
        super().__init__()
        if len(counts) != 5 or min(counts) <= 0 or not math.isfinite(severity_weight) or severity_weight < 0:
            raise ValueError("Provide positive counts for all five grades and a nonnegative severity weight.")
        self.register_buffer("dr01_pos_weight", DR01SpecialistLoss(counts[:2]).pos_weight)
        self.register_buffer("severity_pos_weight", torch.tensor(math.sqrt(sum(counts[:2]) / sum(counts[2:]))))
        self.severity_weight = severity_weight

    def sums(self, logits, grades):
        early = grades < 2
        # Index first so advanced grades have no DR01 target, including in the all-advanced case.
        pair_loss = F.binary_cross_entropy_with_logits(
            logits.dr01[early].float(), (grades[early] == 1).float(),
            pos_weight=self.dr01_pos_weight, reduction="sum",
        )
        severity_loss = F.binary_cross_entropy_with_logits(
            logits.severity.float(), (grades >= 2).float(),
            pos_weight=self.severity_pos_weight, reduction="sum",
        )
        return DetailLogits(pair_loss, severity_loss)

    def combine(self, sums, pair_count, batch_count):
        return sums.dr01 / max(pair_count, 1) + self.severity_weight * sums.severity / batch_count

    def forward(self, logits, grades):
        sums = self.sums(logits, grades)
        return self.combine(sums, int((grades < 2).sum()), grades.numel())


def multitask_optimizer(model, config):
    return torch.optim.AdamW([
        {"params": chain(model.encoder.parameters(), model.pool.parameters()),
         "lr": config.backbone_last_stage_learning_rate},
        {"params": model.classifier.parameters(), "lr": config.classifier_learning_rate},
        {"params": model.severity.parameters(), "lr": config.learning_rate},
    ], weight_decay=config.weight_decay)


class LensMultitaskHierarchy(nn.Module):
    def __init__(self, global_branch, detail_branch, dr01_threshold, severity_threshold):
        super().__init__()
        for value in (dr01_threshold, severity_threshold):
            if not math.isfinite(value) or not 0 <= value <= math.nextafter(1., math.inf):
                raise ValueError("Invalid routing threshold.")
        self.global_branch = global_branch
        self.detail_branch = detail_branch
        self.dr01_threshold = dr01_threshold
        self.severity_threshold = severity_threshold
        self.detail_image_size = 1024
        self.requires_grad_(False).eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.inference_mode()
    def forward(self, global_image, detail_image=None, support=None):
        logits = self.global_branch(global_image)
        labels = logits.argmax(dim=1)
        routed = (labels < 2).nonzero(as_tuple=True)[0]
        if not routed.numel():
            return labels
        if detail_image is None:
            raise ValueError("The routed images require a Detail view.")
        mask = None if support is None else support.index_select(0, routed)
        local = self.detail_branch.forward_heads(detail_image.index_select(0, routed), mask)
        fallback = logits[routed, 2:].argmax(dim=1) + 2
        decisions = torch.where(
            local.severity.double().sigmoid() >= self.severity_threshold,
            fallback, (local.dr01.double().sigmoid() >= self.dr01_threshold).long(),
        )
        return labels.index_copy(0, routed, decisions)
