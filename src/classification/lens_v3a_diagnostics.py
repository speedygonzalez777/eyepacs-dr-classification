"""Streaming scale statistics for an offline LensNet V3-A checkpoint pass."""

from contextlib import AbstractContextManager
from math import log

import torch
from torch.nn import functional as F


KERNELS = ("3x3", "5x5", "5x5_d2")
BINS = 20
FIELDS = ("centered_weight", "squared_centered_weight", "spatial_std", "win_fraction",
          "weight_below_0_01", "activation_rms", "entropy_nats")


class ScaleDiagnostics(AbstractContextManager):
    def __init__(self, model, *, gradients=False):
        self.gradients = gradients
        self.blocks = {f"S{stage_index}.{block_index}": block
                       for stage_index, stage in enumerate(model.stages, 1)
                       for block_index, block in enumerate(stage, 1)}
        self.handles = []
        self.totals = {}
        self.counts = None
        self.grade_masks = None
        self.gradient_stats = {}

    def __enter__(self):
        for name, block in self.blocks.items():
            self.handles.append(block.gate.register_forward_hook(self.observe(name)))
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.grade_masks = None

    def start_batch(self, labels):
        by_grade = F.one_hot(labels, num_classes=5).T.float()
        self.grade_masks = torch.cat((torch.ones_like(by_grade[:1]), by_grade))
        counts = self.grade_masks.sum(dim=1)
        self.counts = counts if self.counts is None else self.counts + counts

    def observe(self, name):
        def hook(_module, inputs, weights):
            branches, = inputs
            with torch.no_grad(), torch.autocast(weights.device.type, enabled=False):
                pixels = weights.flatten(2).float()
                peaks = pixels == pixels.amax(dim=1, keepdim=True)
                winners = (peaks / peaks.sum(dim=1, keepdim=True)).mean(dim=-1)
                entropy = -(pixels * pixels.clamp_min(torch.finfo(pixels.dtype).tiny).log()).sum(dim=1).mean(dim=1)
                rms = torch.stack([x.detach().flatten(1).float().square().mean(1).sqrt() for x in branches], dim=1)
                centered_mean = (pixels - 1 / len(KERNELS)).mean(dim=-1)
                features = torch.stack((
                    centered_mean, centered_mean.square(), pixels.std(dim=-1, correction=0), winners,
                    (pixels < .01).float().mean(dim=-1), rms, entropy[:, None].expand_as(rms),
                ), dim=-1)
                bins = (pixels * BINS).long().clamp_max_(BINS - 1)
                histogram = pixels.new_zeros((*pixels.shape[:2], BINS))
                histogram.scatter_add_(2, bins, torch.ones_like(pixels))
                per_image = torch.cat((features, histogram / pixels.shape[-1]), dim=-1)
                batch = torch.einsum("gb,bkf->gkf", self.grade_masks, per_image).double()
                self.totals[name] = self.totals.get(name, 0) + batch
            if self.gradients:
                for branch, values in enumerate(branches):
                    values.register_hook(self.gradient_hook(name, "branch_output", branch))
                if weights.requires_grad:
                    weights.register_hook(self.gate_gradient_hook(name))
        return hook

    def add_gradient(self, key, grad):
        grad = grad.detach().float()
        square_sum, count = self.gradient_stats.get(key, (0, 0))
        self.gradient_stats[key] = (square_sum + grad.square().sum(dtype=torch.float64), count + grad.numel())

    def gradient_hook(self, name, signal, branch):
        def hook(grad):
            self.add_gradient((name, signal, branch), grad)
        return hook

    def gate_gradient_hook(self, name):
        def hook(grad):
            for branch, value in enumerate(grad.unbind(dim=1)):
                self.add_gradient((name, "gate_weight", branch), value)
        return hook

    def collect_parameter_gradients(self):
        for name, block in self.blocks.items():
            for branch, (filter_, gate) in enumerate(zip(block.depthwise, block.gate.score, strict=True)):
                self.add_gradient((name, "depthwise_kernel", branch), filter_.weight.grad)
                if gate.weight.grad is not None:
                    self.add_gradient((name, "gate_projection", branch), gate.weight.grad)

    def report(self):
        grades = ("all", "DR0", "DR1", "DR2", "DR3", "DR4")
        counts = self.counts.tolist()
        stages = {}
        for name, totals in self.totals.items():
            stages.setdefault(name.split(".")[0], []).append(totals)
        scopes = {**self.totals, **{stage: torch.stack(values).mean(0) for stage, values in stages.items()}}
        rows = []
        for name, tensor in scopes.items():
            for grade, count, matrix in zip(grades, counts, tensor.tolist(), strict=True):
                if not count:
                    continue
                for kernel, values in zip(KERNELS, matrix, strict=True):
                    values = [value / count for value in values]
                    stats = dict(zip(FIELDS, values[:len(FIELDS)], strict=True))
                    centered_mean = stats.pop("centered_weight")
                    variance = stats.pop("squared_centered_weight") - centered_mean ** 2
                    rows.append({"scope": name, "grade": grade, "images": int(count), "branch": kernel, **stats,
                                 "mean_weight": centered_mean + 1 / len(KERNELS),
                                 "between_image_std": max(variance, 0) ** .5,
                                 "normalized_entropy": min(stats["entropy_nats"] / log(len(KERNELS)), 1.0),
                                 "weight_histogram": values[len(FIELDS):]})
        gradients = []
        for (name, signal, branch), (square_sum, count) in self.gradient_stats.items():
            gradients.append({"block": name, "signal": signal, "branch": KERNELS[branch],
                              "rms": (square_sum.item() / count) ** .5, "elements": count})
        return {"bin_edges": [i / BINS for i in range(BINS + 1)], "scales": rows, "gradients": gradients}
