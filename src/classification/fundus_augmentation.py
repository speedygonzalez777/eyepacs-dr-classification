"""Online geometry and train-fitted RGB PCA lighting for 512-pixel fundus images."""

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from src.data.preprocessing import load_rgb_image
from src.eyepacs_paths import PROJECT_ROOT


PCA_PATH = PROJECT_ROOT / "configs" / "lens_v1_tiny_augmentation_pca.json"
PCA_FIT = {"seed": 42, "images": 1024, "pixel_stride": 16, "pixel_offset": 8}
HEAVY_SETTINGS = {
    "rotation_degrees": [0.0, 360.0],
    "shear_degrees": [-20.0, 20.0],
    "zoom": [0.77, 1.30],
    "crop_fraction": [0.85, 0.95],
    "translation_pixels": [-25.0, 25.0],
    "flip_probability_per_axis": 0.5,
    "pca_alpha_sd": 0.1,
}


def fit_rgb_pca(image_ids, directory: Path, split_hash: str) -> dict:
    rng = np.random.default_rng(PCA_FIT["seed"])
    sample = rng.choice(sorted(image_ids), PCA_FIT["images"], replace=False)
    stride, offset = PCA_FIT["pixel_stride"], PCA_FIT["pixel_offset"]
    total = np.zeros(3)
    products = np.zeros((3, 3))
    count = 0
    for image_id in sample:
        image = load_rgb_image(directory / f"{image_id}.png")
        if image.shape != (512, 512, 3):
            raise ValueError(f"Expected a 512 × 512 RGB cache image for {image_id}.")
        pixels = image[offset::stride, offset::stride].reshape(-1, 3) / 255.0
        total += pixels.sum(axis=0)
        products += pixels.T @ pixels
        count += len(pixels)
    covariance = (products - np.outer(total, total) / count) / (count - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    # Fix eigenvector sign for stable records across LAPACK implementations.
    signs = np.sign(eigenvectors[np.argmax(np.abs(eigenvectors), axis=0), np.arange(3)])
    return {
        "split_sha256": split_hash,
        "preprocessing": "crop_clahe_resize_512",
        "fit": {**PCA_FIT, "pixels": count, "rgb_scale": [0, 1]},
        "eigenvalues": eigenvalues[::-1].tolist(),
        "eigenvectors": (eigenvectors * signs)[:, ::-1].tolist(),
    }


def load_rgb_pca(split_hash: str) -> dict:
    pca = json.loads(PCA_PATH.read_text(encoding="utf-8"))
    if pca["split_sha256"] != split_hash or pca["preprocessing"] != "crop_clahe_resize_512":
        raise ValueError("RGB PCA was fitted for a different training manifest or image cache.")
    return pca


@dataclass(frozen=True)
class HeavyTransform:
    angle: float
    shear: float
    zoom: float
    crop_size: int
    top: int
    left: int
    dx: float
    dy: float
    horizontal_flip: bool
    vertical_flip: bool
    alpha: np.ndarray


class HeavyFundusAugmentation:
    def __init__(self, pca: dict):
        self.lighting = np.asarray(pca["eigenvectors"]) * np.asarray(pca["eigenvalues"])

    @staticmethod
    def sample(size: int, rng) -> HeavyTransform:
        settings = HEAVY_SETTINGS
        crop = round(size * rng.uniform(*settings["crop_fraction"]))
        return HeavyTransform(
            angle=rng.uniform(*settings["rotation_degrees"]),
            shear=rng.uniform(*settings["shear_degrees"]),
            zoom=rng.uniform(*settings["zoom"]),
            crop_size=crop,
            top=rng.randint(0, size - crop + 1),
            left=rng.randint(0, size - crop + 1),
            dx=rng.uniform(*settings["translation_pixels"]),
            dy=rng.uniform(*settings["translation_pixels"]),
            horizontal_flip=rng.rand() < settings["flip_probability_per_axis"],
            vertical_flip=rng.rand() < settings["flip_probability_per_axis"],
            alpha=rng.normal(0.0, settings["pca_alpha_sd"], size=3),
        )

    def apply(self, image: np.ndarray, transform: HeavyTransform) -> np.ndarray:
        size = image.shape[0]
        crop = transform.crop_size
        roi = image[transform.top:transform.top + crop, transform.left:transform.left + crop]
        rotation = cv2.getRotationMatrix2D((0.0, 0.0), transform.angle, transform.zoom * size / crop)[:, :2]
        shear = np.array([[1.0, np.tan(np.deg2rad(transform.shear))], [0.0, 1.0]])
        flips = np.diag([1 - 2 * transform.horizontal_flip, 1 - 2 * transform.vertical_flip])
        linear = flips @ rotation @ shear
        target_center = (size - 1) / 2 + np.array([transform.dx, transform.dy])
        matrix = np.column_stack((linear, target_center - linear @ np.full(2, (crop - 1) / 2)))
        warped = cv2.warpAffine(roi, matrix, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        rgb_offset = 255 * (self.lighting @ transform.alpha)
        adjusted = cv2.add(warped, (*rgb_offset, 0.0), dtype=cv2.CV_32F)
        return np.clip(adjusted, 0.0, 255.0, out=adjusted)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        # PyTorch seeds NumPy separately in each DataLoader worker.
        return self.apply(image, self.sample(image.shape[0], np.random))
