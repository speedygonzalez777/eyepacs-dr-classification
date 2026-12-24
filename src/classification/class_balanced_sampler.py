"""Deterministic class-balanced epochs and contiguous windows over their draws."""

import numpy as np
from torch.utils.data import Sampler


class ClassBalancedSampler(Sampler[int]):
    def __init__(self, labels, seed: int = 42):
        labels = np.asarray(labels)
        if labels.ndim != 1 or not np.isin(labels, range(5)).all():
            raise ValueError("Expected a vector of EyePACS grades DR0–DR4.")
        self.indices = tuple(np.flatnonzero(labels == grade) for grade in range(5))
        if not all(map(len, self.indices)):
            raise ValueError("Class-balanced sampling requires training images in all five grades.")
        self.draws_per_grade = len(self.indices[0])
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        if epoch < 0:
            raise ValueError("The sampling epoch must be nonnegative.")
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.indices) * self.draws_per_grade

    def __iter__(self):
        return iter(self.epoch_indices(self.epoch).tolist())

    def epoch_indices(self, epoch: int) -> np.ndarray:
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, epoch]))
        grades = np.repeat(np.arange(len(self.indices)), self.draws_per_grade)
        rng.shuffle(grades)
        draws = np.empty(len(self), dtype=np.intp)
        for grade, indices in enumerate(self.indices):
            remaining = self.draws_per_grade
            cycles = []
            cycle_index, offset = divmod(epoch * self.draws_per_grade, len(indices))
            while remaining:
                # Keep the within-grade cycle continuous even at an epoch boundary.
                cycle_rng = np.random.default_rng(np.random.SeedSequence([self.seed, grade, cycle_index, 1]))
                cycle = cycle_rng.permutation(indices)[offset:offset + remaining]
                cycles.append(cycle)
                remaining -= len(cycle)
                cycle_index += 1
                offset = 0
            draws[grades == grade] = np.concatenate(cycles)
        return draws


class BalancedSamplingWindow(Sampler[int]):
    """Use one natural epoch's worth of draws between validation passes."""

    def __init__(self, sampler: ClassBalancedSampler, size: int):
        self.sampler = sampler
        self.size = size
        self.window = 0

    def set_window(self, window: int) -> None:
        self.window = window

    def __len__(self) -> int:
        return self.size

    def __iter__(self):
        epoch, offset = divmod(self.window * self.size, len(self.sampler))
        remaining = self.size
        while remaining:
            draws = self.sampler.epoch_indices(epoch)[offset:offset + remaining]
            yield from draws.tolist()
            remaining -= len(draws)
            epoch += 1
            offset = 0
