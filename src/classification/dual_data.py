"""Paired CLAHE inputs for LENS-Dual."""
import cv2
import numpy as np
import torch

from src.classification.dataset import EyePACSDataset
from src.data.preprocessing import clahe_correction, crop_black_border, load_rgb_image, resize_image
from src.eyepacs_paths import PREPROCESSED_ROOT


def detail_cache(size: int):
    return PREPROCESSED_ROOT / f"crop_clahe_resize_{size}_with_support"


def prepare_detail(path, size: int) -> tuple[np.ndarray, np.ndarray]:
    cropped = crop_black_border(load_rgb_image(path))
    # CLAHE and brightness augmentation can lift zero-valued pixels.
    support = resize_image(cropped.any(axis=-1).astype(np.float32), size) > 0
    return resize_image(clahe_correction(cropped), size), support


def read_detail(path, size: int) -> tuple[np.ndarray, np.ndarray]:
    pixels = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if pixels is None or pixels.shape != (size, size, 4) or pixels.dtype != np.uint8:
        raise ValueError(f"Invalid detail cache entry: {path}")
    return cv2.cvtColor(pixels, cv2.COLOR_BGRA2RGB), pixels[:, :, 3] != 0


def augment_pair(global_image, detail_image, support, *, use_lut=False):
    flip = np.random.rand() < 0.5
    angle = np.random.uniform(-15, 15)
    zoom = np.random.uniform(1, 1.05) if np.random.rand() < 0.3 else 1.0
    top, left = np.random.uniform(0, zoom - 1, size=2)
    alpha = np.random.uniform(0.9, 1.1)
    beta = np.random.uniform(-10, 10)

    def warp(image):
        size = image.shape[0]
        center = (size - 1) / 2
        matrix = cv2.getRotationMatrix2D((center, center), angle, zoom)
        if flip:
            matrix[:, 2] += matrix[:, 0] * (size - 1)
            matrix[:, 0] *= -1
        matrix[:, 2] += center * (zoom - 1) - size * np.array([left, top])
        return cv2.warpAffine(image, matrix, (size, size), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT_101)

    if use_lut:
        lut = np.clip(np.arange(256, dtype=np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        rgb = tuple(cv2.LUT(warp(image), lut) for image in (global_image, detail_image))
    else:
        rgb = tuple(np.clip(warp(image).astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
                    for image in (global_image, detail_image))
    return (*rgb, warp(support.astype(np.float32)) > 0)


class DualEyePACSDataset(EyePACSDataset):
    def __init__(self, *args, detail_size: int, **kwargs):
        super().__init__(*args, **kwargs)
        self.detail_size = detail_size
        self.detail_directory = detail_cache(detail_size)

    def _read_detail(self, name, split):
        detail_path = self.detail_directory / f"{name}.png"
        if split == "test" and not detail_path.is_file():
            return prepare_detail(self.images_dir / f"{name}.jpeg", self.detail_size)
        return read_detail(detail_path, self.detail_size)

    def __getitem__(self, idx):
        row = self.labels_df.iloc[idx]
        name = row["image"]
        path = self.images_dir / f"{name}.jpeg"
        global_image = load_rgb_image(self.preprocessed_dir / f"{name}.png")
        if global_image.shape != (self.image_size, self.image_size, 3):
            raise ValueError(f"Invalid global cache entry for {name}")
        detail, support = self._read_detail(name, row["split"])
        if self.use_augmentations:
            global_image, detail, support = augment_pair(global_image, detail, support)
        images = tuple((torch.from_numpy(image).permute(2, 0, 1).float() / 255 - self.mean) / self.std
                       for image in (global_image, detail))
        item = ((*images, torch.from_numpy(support).unsqueeze(0)), torch.tensor(row["level"], dtype=torch.long))
        return (*item, path.name) if self.include_names else item


class SpecialistEyePACSDataset(DualEyePACSDataset):
    """Keep inputs compact until transfer; omit global decoding for cached validation."""

    def __init__(self, *args, frozen_logits=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.names = self.labels_df.image.tolist()
        self.splits = self.labels_df.split.tolist()
        self.labels = torch.as_tensor(self.labels_df.level.tolist(), dtype=torch.long)
        self.frozen_logits = None
        if frozen_logits is not None:
            if self.use_augmentations or set(self.splits) != {"val"} or set(frozen_logits) != set(self.names):
                raise ValueError("Frozen logits must match the complete, deterministic validation roster.")
            if len(frozen_logits) != len(self.names):
                raise ValueError("Duplicate validation image IDs.")
            self.frozen_logits = torch.stack([frozen_logits[name] for name in self.names])
            if self.frozen_logits.shape != (len(self.names), 5) or not self.frozen_logits.isfinite().all():
                raise ValueError("Expected finite validation logits for five grades.")

    def __getitem__(self, idx):
        name = self.names[idx]
        detail, support = self._read_detail(name, self.splits[idx])
        if self.frozen_logits is None:
            path = self.preprocessed_dir / f"{name}.png"
            global_image = cv2.imread(str(path), cv2.IMREAD_COLOR_RGB)
            if global_image is None or global_image.shape != (self.image_size, self.image_size, 3):
                raise ValueError(f"Invalid global cache entry for {name}")
            if self.use_augmentations:
                global_image, detail, support = augment_pair(global_image, detail, support, use_lut=True)
            global_input = torch.from_numpy(global_image)
        else:
            global_input = self.frozen_logits[idx]
        item = ((global_input, torch.from_numpy(detail), torch.from_numpy(support).unsqueeze(0)), self.labels[idx])
        return (*item, f"{name}.jpeg") if self.include_names else item


def specialist_normalize(image, mean, std):
    if image.dtype != torch.uint8:
        return image
    return (image.permute(0, 3, 1, 2).float().div_(255).sub_(mean).div_(std))


def specialist_normalization(loader, device):
    dataset = loader.dataset
    if isinstance(dataset, SpecialistEyePACSDataset):
        return dataset.mean.to(device), dataset.std.to(device)
    return None


def transfer_specialist_inputs(images, device, normalization):
    global_input, detail, support = (tensor.to(device, non_blocking=True) for tensor in images)
    if normalization is not None:
        global_input = specialist_normalize(global_input, *normalization).contiguous()
        detail = specialist_normalize(detail, *normalization)
    return global_input, detail, support
