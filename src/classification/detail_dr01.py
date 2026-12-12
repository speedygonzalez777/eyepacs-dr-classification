"""Standalone DR0/DR1 classification from local retinal patches."""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from src.classification.dr01_specialist import DR01SpecialistLoss
from src.classification.lens_dual import DetailEncoder, DetailPooling, encode_detail
from src.classification.result_paths import resolve_result_path


DETAIL_DR01 = "lens_detail_dr01"
DETAIL_FINETUNE = "lens_detail_dr01_finetune"
DETAIL_FINETUNE_1024 = "lens_detail_dr01_finetune_1024"
DETAIL_EXPERIMENTS = (DETAIL_DR01, DETAIL_FINETUNE, DETAIL_FINETUNE_1024)


class LensDetailDR01(nn.Module):
    def __init__(self, dropout: float = 0.2, *, normalize_head: bool = True):
        super().__init__()
        self.encoder = DetailEncoder()
        self.pool = DetailPooling()
        self.classifier = nn.Sequential(
            nn.Linear(256, 64), *([nn.LayerNorm(64)] if normalize_head else []),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(64, 1),
        )

    def forward_embedding(self, image, support=None):
        return encode_detail(self.encoder, self.pool, image, support)[0]

    def forward(self, image, support=None):
        return self.classifier(self.forward_embedding(image, support))


class LensDetailFinetune(LensDetailDR01):
    def __init__(self, dropout: float = 0.2):
        super().__init__(dropout, normalize_head=False)
        self.head_only = False

    @torch.no_grad()
    def initialize_classifier(self, source: nn.Linear):
        hidden, output = self.classifier[0], self.classifier[-1]
        weight = source.weight[1] - source.weight[0]
        bias = source.bias[1] - source.bias[0]
        # GELU(x) - GELU(-x) = x, leaving the other 62 units available for fine-tuning.
        hidden.weight[0].copy_(weight)
        hidden.weight[1].copy_(-weight)
        hidden.bias[0].copy_(bias)
        hidden.bias[1].copy_(-bias)
        output.weight.zero_()
        output.weight[0, :2].copy_(output.weight.new_tensor([1, -1]))
        output.bias.zero_()

    def set_head_only(self, enabled: bool):
        self.head_only = enabled
        self.encoder.requires_grad_(not enabled)
        self.pool.requires_grad_(not enabled)
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if self.head_only:
            self.encoder.eval()
            self.pool.eval()
        return self

    def forward_embedding(self, image, support=None):
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.head_only):
            return super().forward_embedding(image, support)

    def forward(self, image, support=None):
        embedding = self.forward_embedding(image, support)
        with torch.autocast(embedding.device.type, enabled=False):
            return self.classifier(embedding.float())


class DetailDR01Loss(DR01SpecialistLoss):
    component_names = ("train_weighted_bce", "train_unweighted_bce")

    def forward(self, logits, targets):
        logits = logits.float()
        targets = targets.float()
        weighted = super().forward(logits, targets)
        unweighted = F.binary_cross_entropy_with_logits(logits.detach(), targets)
        return weighted, (weighted.detach(), unweighted)


def load_detail_dr01(path: Path, device="cpu"):
    """Load a student-only checkpoint for inference or embedding extraction."""
    checkpoint = torch.load(resolve_result_path(path), map_location="cpu", weights_only=True)
    model_name = checkpoint.get("model_name")
    if model_name not in DETAIL_EXPERIMENTS:
        raise ValueError(f"{path} is not a standalone Detail DR0/DR1 checkpoint.")
    model_class = LensDetailDR01 if model_name == DETAIL_DR01 else LensDetailFinetune
    model = model_class(checkpoint["classifier_dropout"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.encoder.to(memory_format=torch.channels_last)
    return model.to(device).eval(), checkpoint
