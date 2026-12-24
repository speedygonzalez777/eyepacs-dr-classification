"""Deterministic paired 512/1024 training and validation images for LensNet V4."""
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler

from src.classification.dual_data import augment_pair, detail_cache, read_detail, specialist_normalize
from src.eyepacs_paths import PREPROCESSED_ROOT


class ImagePairs(Dataset):
    """The sampler passes the epoch to workers so restarts need no worker RNG state."""

    def __init__(self, rows, split, seed, *, augment=True):
        if (split not in ("train", "val") or rows.empty or not rows.split.eq(split).all()
                or not rows.image.is_unique or not rows.level.isin(range(5)).all()):
            raise ValueError("Invalid V4 image roster")
        self.training = split == "train" and augment
        self.seed = seed
        self.names = rows.image.tolist()
        self.labels = torch.tensor(rows.level.tolist(), dtype=torch.long)
        self.global_root = PREPROCESSED_ROOT / "crop_clahe_resize_512"
        self.detail_root = detail_cache(1024)

    def verify_files(self):
        for root in (self.global_root, self.detail_root):
            for name in self.names:
                path = root / f"{name}.png"
                if not path.is_file():
                    raise FileNotFoundError(path)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, key):
        epoch, index = key if self.training else (0, key)
        filename = self.names[index] + ".png"
        g = cv2.imread(str(self.global_root / filename), cv2.IMREAD_COLOR_RGB)
        if g is None or g.shape != (512, 512, 3):
            raise ValueError(f"Bad global image: {filename}")
        local, mask = read_detail(self.detail_root / filename, 1024)
        if not mask.any():
            raise ValueError(f"Empty field of view: {filename}")
        if self.training:
            rng = np.random.RandomState([self.seed, epoch, index])
            g, local, mask = augment_pair(g, local, mask, use_lut=True, rng=rng)
        return torch.from_numpy(g), torch.from_numpy(local), torch.from_numpy(mask[None]), self.labels[index], index


class EpochOrder(Sampler):
    def __init__(self, dataset):
        self.dataset = dataset
        self.epoch = 1

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        epoch = self.epoch
        gen = torch.Generator().manual_seed(self.dataset.seed + epoch)
        for index in torch.randperm(len(self), generator=gen).tolist():
            yield epoch, index


def _worker_init(_):
    cv2.setNumThreads(1)


def make_loader(rows, split, batch, workers, seed, *, preflight=False, augment=True):
    data = ImagePairs(rows, split, seed, augment=augment)
    if preflight:
        data.verify_files()
    return DataLoader(data, batch_size=batch, sampler=EpochOrder(data) if data.training else None,
                      num_workers=workers, persistent_workers=workers > 0, pin_memory=True,
                      prefetch_factor=1 if workers else None, worker_init_fn=_worker_init,
                      generator=torch.Generator().manual_seed(seed))


def normalization(device):
    return tuple(torch.tensor(stat, device=device).view(3, 1, 1)
                 for stat in ((.485, .456, .406), (.229, .224, .225)))


def transfer(batch, device, norm):
    global_image, detail_image, mask, labels, indices = batch
    g, local = (specialist_normalize(t.to(device, non_blocking=True), *norm)
                for t in (global_image, detail_image))
    return (g, local, mask.to(device, non_blocking=True)), labels.to(device, non_blocking=True), indices
