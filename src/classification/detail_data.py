"""Full-image augmentations for the standalone Detail DR0/DR1 preset."""
from dataclasses import dataclass
import math

import cv2
import numpy as np
import torch

from src.classification.dataset import EyePACSDataset
from src.classification.dual_data import detail_cache, prepare_detail, read_detail, specialist_normalize


@dataclass(frozen=True)
class DetailAugmentation:
    flip_probability: float = 0.5
    rotation_probability: float = 0.5
    rotation_degrees: float = 15.0
    affine_probability: float = 0.5
    min_scale: float = 0.95
    max_scale: float = 1.03
    translation_fraction: float = 0.02
    brightness: float = 0.10
    contrast: float = 0.15
    saturation: float = 0.10
    min_gamma: float = 0.9
    max_gamma: float = 1.1
    photometric_probability: float = 1.0
    selective_photometry: bool = False
    color_balance: float = 0.0
    illumination_probability: float = 0.0
    illumination: float = 0.0
    protect_geometry_limits: bool = False

    def __post_init__(self):
        if not all(math.isfinite(value) for value in vars(self).values()):
            raise ValueError("Detail augmentation values must be finite.")
        if (not all(0 <= value <= 1 for value in (
            self.flip_probability, self.rotation_probability, self.affine_probability,
            self.brightness, self.contrast, self.saturation, self.translation_fraction,
            self.photometric_probability, self.color_balance, self.illumination_probability, self.illumination,
        )) or not 0 <= self.rotation_degrees <= 180 or not 0 < self.min_scale <= self.max_scale
                or not 0 < self.min_gamma <= self.max_gamma):
            raise ValueError("Invalid Detail augmentation ranges.")


DETAIL_1024_AUGMENTATION = DetailAugmentation(
    rotation_probability=.6, rotation_degrees=20, min_scale=.93, max_scale=1.05, translation_fraction=.03,
    brightness=.15, contrast=.20, saturation=.15, min_gamma=.85, max_gamma=1.15,
    selective_photometry=True, photometric_probability=.8, color_balance=.03, protect_geometry_limits=True,
)


def detail_transform(center, angle, flip, width):
    matrix = cv2.getRotationMatrix2D(tuple(center), angle, 1)
    if flip:
        matrix[:, 2] += matrix[:, 0] * (width - 1)
        matrix[:, 0] *= -1
    return matrix


def augment_detail(image, support, config: DetailAugmentation, rng=np.random, *, return_transform=False):
    height, width = support.shape
    center = (np.array((width, height)) - 1) / 2
    angle = rng.uniform(-config.rotation_degrees, config.rotation_degrees) if (
        rng.random() < config.rotation_probability
    ) else 0.0
    scale, offset = 1.0, np.zeros(2)
    if rng.random() < config.affine_probability:
        scale = rng.uniform(config.min_scale, config.max_scale)
        offset = rng.uniform(-config.translation_fraction, config.translation_fraction, size=2) * np.array((width, height))
    flip = rng.random() < config.flip_probability
    matrix = np.eye(2, 3)
    if angle or scale != 1 or offset.any():
        matrix = detail_transform(center, angle, flip, width)
        mask = support.view(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            points = np.concatenate(contours).reshape(-1, 2)
            translation_limit = np.array((width, height)) * config.translation_fraction
            while True:
                bounds = points @ matrix[:, :2].T + matrix[:, 2] - center
                lower, upper = bounds.min(axis=0), bounds.max(axis=0)
                span = np.maximum(upper - lower, 1)
                max_fit = float(((2 * center) / span).min())
                if config.protect_geometry_limits:
                    extent = np.maximum(np.maximum(-lower, upper), 1)
                    max_fit = min(max_fit, float(((center + translation_limit) / extent).min()))
                if not config.protect_geometry_limits or max_fit >= config.min_scale or not angle:
                    break
                # Reduce rotation before shrinking below the configured scale.
                angle = angle / 2 if abs(angle) >= .02 else 0
                matrix = detail_transform(center, angle, flip, width)
            scale = min(scale, max_fit)
            # Limit translation using the rotated field of view, including off-center crops.
            offset = np.clip(offset, -center - scale * lower, center - scale * upper)
            if config.protect_geometry_limits:
                offset = np.clip(offset, -translation_limit, translation_limit)
        matrix[:, :2] *= scale
        matrix[:, 2] = center + scale * (matrix[:, 2] - center) + offset
        image = cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR)
        support = cv2.warpAffine(mask, matrix, (width, height), flags=cv2.INTER_NEAREST).astype(bool)
    elif flip:
        image = cv2.flip(image, 1)
        support = np.ascontiguousarray(support[:, ::-1])
        matrix[0] = (-1, 0, width - 1)

    if config.photometric_probability == 1 or rng.random() < config.photometric_probability:
        image = adjust_detail_color(image, config, rng)
    if config.illumination and rng.random() < config.illumination_probability:
        # A smooth field across the full image, without patch edges or local spots.
        xy = rng.uniform(-config.illumination / 2, config.illumination / 2, 2)
        field = 1 + xy[0] * np.linspace(-1, 1, width, dtype=np.float32)[None, :]
        field = field + xy[1] * np.linspace(-1, 1, height, dtype=np.float32)[:, None]
        image = np.rint(np.clip(image * field[..., None], 0, 255)).astype(np.uint8)
    return (image, support, matrix) if return_transform else (image, support)


def adjust_detail_color(image, config, rng):
    family = rng.choice(("tone", "gamma", "chroma")) if config.selective_photometry else "all"
    saturation = rng.uniform(1 - config.saturation, 1 + config.saturation) if family in ("all", "chroma") else 1
    if saturation != 1:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        gray = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        image = cv2.addWeighted(image, saturation, gray, 1 - saturation, 0)
    brightness = rng.uniform(1 - config.brightness, 1 + config.brightness) if family in ("all", "tone") else 1
    contrast = rng.uniform(1 - config.contrast, 1 + config.contrast) if family in ("all", "tone") else 1
    gamma = rng.uniform(config.min_gamma, config.max_gamma) if family in ("all", "gamma") else 1
    levels = (np.arange(256, dtype=np.float32) / 255 - 0.5) * contrast + 0.5
    levels = np.clip(levels * brightness, 0, 1) ** gamma
    if config.color_balance and family in ("chroma", "all"):
        gains = rng.uniform(1 - config.color_balance, 1 + config.color_balance, size=3)
        levels = np.clip(levels[:, None, None] * gains, 0, 1)
    lut = np.rint(levels * 255).astype(np.uint8)
    return cv2.LUT(image, lut)


class DetailEyePACSDataset(EyePACSDataset):
    def __init__(self, *args, augmentation: DetailAugmentation | None, all_grades=False, **kwargs):
        super().__init__(*args, **kwargs)
        grades = range(5) if all_grades else (0, 1)
        split = set(self.labels_df.split)
        self.test = all_grades and split == {"test"}
        if (not (self.test or split in ({"train"}, {"val"}))
                or not self.labels_df.level.isin(grades).all()
                or (augmentation is not None and not self.use_augmentations)):
            raise ValueError("Detail requires a supported grade roster and train-only augmentation.")
        self.directory = detail_cache(self.image_size)
        if not self.test and not self.directory.is_dir():
            raise FileNotFoundError(f"Prepare the EyePACS detail cache first: {self.directory}")
        self.names = self.labels_df.image.tolist()
        missing = set(self.names) - {path.stem for path in self.directory.glob("*.png")}
        if missing and not self.test:
            raise FileNotFoundError(f"{len(missing)} detail images are missing from {self.directory}.")
        self.labels = torch.as_tensor(self.labels_df.level.tolist(), dtype=torch.long if all_grades else torch.float32)
        self.augmentation = augmentation

    def __getitem__(self, index):
        name = self.names[index]
        cached = self.directory / f"{name}.png"
        if self.test and not cached.is_file():
            image, support = prepare_detail(self.images_dir / f"{name}.jpeg", self.image_size)
        else:
            image, support = read_detail(cached, self.image_size)
        if self.augmentation is not None:
            image, support = augment_detail(image, support, self.augmentation)
        item = ((torch.from_numpy(image), torch.from_numpy(support).unsqueeze(0)), self.labels[index])
        return (*item, name) if self.include_names else item


def transfer_detail_inputs(images, device, mean, std):
    image, support = (value.to(device, non_blocking=True) for value in images)
    return specialist_normalize(image, mean, std), support
