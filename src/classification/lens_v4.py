"""LensNet V4 boundary experiment. One five-class distribution, no routing by label."""
import torch
from torch import nn
from torch.nn import functional as F

GLOBAL_DIM, DETAIL_DIM = 192, 256
VARIANTS = ("flat_g", "flat_both", "factor_g", "factor_both", "split", "split_kd23")
EXPERIMENTS = {v: f"lens_v4_tiny_5class_{v}" for v in VARIANTS}
KD_TEMPERATURE = 2.0
KD_WEIGHT = 0.5


def compose(groups, early, severe):
    """log p(grade) = log p(group) + log p(grade | group)."""
    mass = groups.float().log_softmax(1)
    early = F.logsigmoid(torch.cat((-early, early), 1).float())
    severe = F.logsigmoid(torch.cat((-severe, severe), 1).float())
    return torch.cat((mass[:, :1] + early, mass[:, 1:2] + severe, mass[:, 2:]), dim=1)


def _branch(outputs):
    return nn.Sequential(nn.Linear(GLOBAL_DIM + DETAIL_DIM, 64), nn.LayerNorm(64),
                         nn.GELU(), nn.Dropout(.2), nn.Linear(64, outputs))


class BoundaryHead(nn.Module):
    """Identical initialized tensors in all arms. Masks disable unused input columns."""

    def __init__(self, variant, center, scale):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown V4 variant: {variant}")
        if (center.shape != (GLOBAL_DIM + DETAIL_DIM,) or center.shape != scale.shape
                or not torch.isfinite(center).all() or not torch.isfinite(scale).all() or (scale <= 0).any()):
            raise ValueError("Invalid feature normalization")
        self.variant = variant
        self.register_buffer("center", center.detach().clone())
        self.register_buffer("scale", scale.detach().clone())
        self.groups, self.early, self.severe = _branch(3), _branch(1), _branch(1)
        self.has_detail = not variant.endswith("_g")
        self.split = variant.startswith("split")
        self.flat = variant.startswith("flat")
        global_mask = torch.arange(center.numel()) < GLOBAL_DIM
        self.register_buffer("global_mask", global_mask, persistent=False)

    def forward(self, vectors):
        x = (vectors.float() - self.center) / self.scale
        common = x * self.global_mask if self.split or not self.has_detail else x
        detail = x * ~self.global_mask if self.split else common
        groups, early, severe = self.groups(common), self.early(detail), self.severe(common)
        if self.flat:
            # Unconstrained five logits. Same three networks, no mass constraint.
            return torch.cat((groups[:, :1], early, groups[:, 1:2], severe, groups[:, 2:]), 1).float()
        return compose(groups, early, severe)


def objective(scores, target, teacher_margin=None):
    """Replace half the conditional CE on 23 with soft binary KL, keeping group CE intact."""
    ce = F.cross_entropy(scores, target)
    if teacher_margin is None:
        return ce, ce.detach()
    if teacher_margin.shape != target.shape:
        raise ValueError("One teacher margin per training row required")
    mask = (target == 2) | (target == 3)
    margin = scores[:, 3] - scores[:, 2]
    hard = F.binary_cross_entropy_with_logits(margin, (target == 3).float(), reduction="none")
    t = KD_TEMPERATURE
    log_student = F.logsigmoid(torch.stack((-margin, margin), dim=1) / t)
    teacher = teacher_margin.detach()
    soft = torch.sigmoid(torch.stack((-teacher, teacher), dim=1) / t)
    kl = F.kl_div(log_student, soft, reduction="none").sum(1) * (t * t)
    return ce + KD_WEIGHT * torch.where(mask, kl - hard, 0.).mean(), ce.detach()


class LensV4(nn.Module):
    """Image model. Encoder weights start frozen and can be released for fine-tuning."""

    def __init__(self, global_encoder, local_encoder, local_pool, head):
        super().__init__()
        self.global_encoder = global_encoder.requires_grad_(False)
        self.head = head
        self.local_encoder = local_encoder if head.has_detail else None
        self.local_pool = local_pool if head.has_detail else None
        if head.has_detail:
            self.local_encoder.requires_grad_(False)
            self.local_pool.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        super().train(mode)
        # Keep the pretrained BN statistics, dropout and stochastic depth deterministic
        # even when the image trainer enables gradients for selected encoder weights.
        self.global_encoder.eval()
        if self.head.has_detail:
            self.local_encoder.eval()
            self.local_pool.eval()
        return self

    def features(self, global_image, detail_image=None, support=None):
        from src.classification.lens_dual import encode_detail
        with torch.autocast(global_image.device.type, dtype=torch.bfloat16, enabled=global_image.is_cuda):
            g = self.global_encoder.forward_embedding(global_image).float()
            if self.head.has_detail:
                if detail_image is None or support is None:
                    raise ValueError("Missing detail image or support")
                local = encode_detail(self.local_encoder, self.local_pool, detail_image, support)[0].float()
            else:
                local = g.new_zeros((g.shape[0], DETAIL_DIM))
        return torch.cat((g, local), 1)

    def forward(self, global_image, detail_image=None, support=None):
        return self.head(self.features(global_image, detail_image, support))
