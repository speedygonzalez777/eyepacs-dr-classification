from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset
from tqdm import tqdm
from transformers import AutoImageProcessor

from src.classification.result_paths import resolve_result_path
from src.eyepacs_paths import CLASSIFICATION_RESULTS
from src.classification.dinov3_linear_probe_model import (
    DINOv3LinearProbe,
    MODEL_NAME,
    print_parameter_summary,
)
from src.eyepacs_paths import DATASET_ROOT
from src.data.preprocessing import preprocess_crop_clahe_resize
from src.data.splits import create_patient_level_split


LABELS_CSV = DATASET_ROOT / "trainLabels.csv"
IMAGES_DIR = DATASET_ROOT / "train"
PREPROCESSING = "crop_clahe_resize"
IMAGE_SIZE = 512
EMBEDDING_BATCH_SIZE = 4
BATCH_SIZE = 256
NUM_EPOCHS = 100
LINEAR_PROBE_LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 20
RANDOM_SEED = 42
NUM_WORKERS = 2
PIN_MEMORY = True
LEGACY_RUN = (
    CLASSIFICATION_RESULTS
    / "transfer_learning"
    / "dinov3_vits16"
    / "vits16_crop_clahe_resize"
    / "legacy"
)
EMBEDDINGS_DIR = LEGACY_RUN / "embeddings"


class DINOv3ImageDataset(Dataset):
    def __init__(
        self,
        labels_df: pd.DataFrame,
        images_dir: str | Path,
        processor: AutoImageProcessor,
        image_size: int = IMAGE_SIZE,
    ) -> None:
        self.labels_df = labels_df.reset_index(drop=True).copy()
        if "binary_label" not in self.labels_df.columns:
            self.labels_df["binary_label"] = (
                self.labels_df["level"] > 0
            ).astype(int)

        self.images_dir = Path(images_dir)
        self.processor = processor
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.labels_df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.labels_df.iloc[idx]
        image_path = self.images_dir / f"{row['image']}.jpeg"
        image = preprocess_crop_clahe_resize(image_path, size=self.image_size)

        processed = self.processor(
            images=image,
            return_tensors="pt",
            do_resize=False,
            do_center_crop=False,
        )
        pixel_values = processed["pixel_values"].squeeze(0)

        expected_shape = (3, self.image_size, self.image_size)
        if tuple(pixel_values.shape) != expected_shape:
            raise ValueError(
                f"Unexpected pixel_values shape: {tuple(pixel_values.shape)}. "
                f"Expected {expected_shape}."
            )

        label = torch.tensor(row["binary_label"], dtype=torch.float32)
        return pixel_values, label


def create_processor() -> AutoImageProcessor:
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    processor.do_resize = False
    if hasattr(processor, "do_center_crop"):
        processor.do_center_crop = False
    return processor


def create_split_dataframes() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    labels_df = pd.read_csv(LABELS_CSV)
    labels_df = create_patient_level_split(
        labels_df,
        train_size=0.70,
        val_size=0.15,
        test_size=0.15,
        random_seed=RANDOM_SEED,
    )

    train_df = labels_df[labels_df["split"] == "train"].copy()
    val_df = labels_df[labels_df["split"] == "val"].copy()
    test_df = labels_df[labels_df["split"] == "test"].copy()

    print("Train samples:", len(train_df))
    print("Val samples:", len(val_df))
    print("Test samples:", len(test_df))

    return train_df, val_df, test_df


def create_image_datasets(
    processor: AutoImageProcessor,
) -> dict[str, DINOv3ImageDataset]:
    train_df, val_df, test_df = create_split_dataframes()
    return {
        "train": DINOv3ImageDataset(train_df, IMAGES_DIR, processor),
        "val": DINOv3ImageDataset(val_df, IMAGES_DIR, processor),
        "test": DINOv3ImageDataset(test_df, IMAGES_DIR, processor),
    }


def smoke_test(
    model: DINOv3LinearProbe,
    dataset: DINOv3ImageDataset,
    device: torch.device,
    sample_count: int = 2,
) -> None:
    sample_count = min(sample_count, len(dataset))
    samples = [dataset[index][0] for index in range(sample_count)]
    pixel_values = torch.stack(samples).to(device)

    expected_input_shape = (sample_count, 3, IMAGE_SIZE, IMAGE_SIZE)
    if tuple(pixel_values.shape) != expected_input_shape:
        raise ValueError(
            f"Unexpected smoke-test input shape: {tuple(pixel_values.shape)}. "
            f"Expected {expected_input_shape}."
        )

    model.eval()
    with torch.amp.autocast(
        device_type=device.type,
        enabled=device.type == "cuda",
    ):
        embeddings = model.extract_embeddings(pixel_values)
        logits = model.classifier(embeddings)

    expected_embedding_shape = (sample_count, model.hidden_size)
    expected_logits_shape = (sample_count, 1)

    if tuple(embeddings.shape) != expected_embedding_shape:
        raise ValueError(
            f"Unexpected embedding shape: {tuple(embeddings.shape)}. "
            f"Expected {expected_embedding_shape}."
        )
    if tuple(logits.shape) != expected_logits_shape:
        raise ValueError(
            f"Unexpected logits shape: {tuple(logits.shape)}. "
            f"Expected {expected_logits_shape}."
        )

    summary = model.parameter_summary()
    if not summary["backbone_frozen"]:
        raise ValueError("DINOv3 backbone is not fully frozen.")
    if summary["trainable_parameters"] != summary["classifier_parameters"]:
        raise ValueError("Parameters outside the classifier are trainable.")

    model.train()
    if model.backbone.training:
        raise ValueError("DINOv3 backbone entered training mode.")
    model.eval()

    print("Smoke test input shape:", tuple(pixel_values.shape))
    print("Smoke test embedding shape:", tuple(embeddings.shape))
    print("Smoke test logits shape:", tuple(logits.shape))
    print_parameter_summary(model)


def cache_path(split_name: str, cache_dir: Path = EMBEDDINGS_DIR) -> Path:
    return resolve_result_path(cache_dir / f"{split_name}.pt")


def cache_is_complete(cache_dir: Path = EMBEDDINGS_DIR) -> bool:
    return all(cache_path(split, cache_dir).exists() for split in ("train", "val", "test"))


def extract_embeddings(
    model: DINOv3LinearProbe,
    dataset: DINOv3ImageDataset,
    split_name: str,
    device: torch.device,
) -> dict[str, torch.Tensor | int | str]:
    loader = DataLoader(
        dataset,
        batch_size=EMBEDDING_BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )

    embeddings = []
    labels = []
    model.eval()

    for pixel_values, batch_labels in tqdm(
        loader,
        desc=f"Extracting {split_name} embeddings",
        leave=False,
    ):
        pixel_values = pixel_values.to(device, non_blocking=True)
        with torch.amp.autocast(
            device_type=device.type,
            enabled=device.type == "cuda",
        ):
            batch_embeddings = model.extract_embeddings(pixel_values)

        embeddings.append(batch_embeddings.detach().float().cpu())
        labels.append(batch_labels.float().cpu())

    return {
        "embeddings": torch.cat(embeddings),
        "labels": torch.cat(labels),
        "hidden_size": model.hidden_size,
        "model_name": MODEL_NAME,
        "preprocessing": PREPROCESSING,
        "image_size": IMAGE_SIZE,
    }


def build_embedding_cache(
    datasets: dict[str, DINOv3ImageDataset],
    device: torch.device,
    cache_dir: Path,
) -> dict[str, dict[str, torch.Tensor | int | str]]:
    model = DINOv3LinearProbe().to(device)
    print_parameter_summary(model)
    smoke_test(model, datasets["train"], device)

    cache_dir.mkdir(parents=True, exist_ok=False)
    cache = {}
    for split_name, dataset in datasets.items():
        split_cache = extract_embeddings(model, dataset, split_name, device)
        torch.save(split_cache, cache_path(split_name, cache_dir))
        cache[split_name] = split_cache

    return cache


def load_embedding_cache() -> dict[str, dict[str, torch.Tensor | int | str]]:
    print("Using embedding cache:", EMBEDDINGS_DIR)
    return {
        split: torch.load(cache_path(split), map_location="cpu")
        for split in ("train", "val", "test")
    }


def create_embedding_loaders(
    cache: dict[str, dict[str, torch.Tensor | int | str]],
) -> tuple[DataLoader, DataLoader, DataLoader]:
    loaders = []
    for split_name in ("train", "val", "test"):
        split_cache = cache[split_name]
        dataset = TensorDataset(
            split_cache["embeddings"].float(),
            split_cache["labels"].float(),
        )
        loaders.append(
            DataLoader(
                dataset,
                batch_size=BATCH_SIZE,
                shuffle=split_name == "train",
                num_workers=0,
                pin_memory=PIN_MEMORY,
            )
        )
    return tuple(loaders)
