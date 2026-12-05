from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.autoencoders.autoencoder_model import ConvolutionalAutoencoder
from src.anomaly.feature_anomaly import (
    LocalMemoryReference,
    MahalanobisReference,
    combine_local_feature_maps,
    extract_encoder_feature_maps,
    feature_grid_mask,
    global_average_embeddings,
    sample_masked_local_embeddings,
    score_local_feature_maps,
)


@torch.inference_mode()
def inspect_encoder(
    model: ConvolutionalAutoencoder,
    image_size: int,
    device: torch.device,
) -> tuple[dict[int, list[int]], dict[int, dict[str, int]]]:
    dummy = torch.zeros(1, 3, image_size, image_size, device=device)
    maps = extract_encoder_feature_maps(model, dummy, range(len(model.encoder)))
    shapes = {index: list(feature.shape[1:]) for index, feature in maps.items()}
    receptive_fields: dict[int, dict[str, int]] = {}
    receptive_field = 1
    jump = 1
    for stage_index, block in enumerate(model.encoder):
        for module in block.modules():
            if isinstance(module, torch.nn.Conv2d):
                kernel = int(module.kernel_size[0])
                stride = int(module.stride[0])
                dilation = int(module.dilation[0])
                receptive_field += (kernel - 1) * dilation * jump
                jump *= stride
        receptive_fields[stage_index] = {
            "receptive_field_pixels": receptive_field,
            "feature_stride_pixels": jump,
        }
    return shapes, receptive_fields


@torch.inference_mode()
def extract_global_references(
    model: ConvolutionalAutoencoder,
    data_loader: DataLoader,
    *,
    layer: int,
    device: torch.device,
    use_amp: bool,
) -> np.ndarray:
    embeddings = []
    amp_enabled = use_amp and device.type == "cuda"
    for batch in tqdm(data_loader, desc="Global healthy references", unit="batch"):
        images = batch["image"].to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=amp_enabled
        ):
            feature_map = extract_encoder_feature_maps(model, images, (layer,))[layer]
        embeddings.append(global_average_embeddings(feature_map).cpu().numpy())
    return np.concatenate(embeddings, axis=0).astype(np.float64, copy=False)


@torch.inference_mode()
def extract_local_reference_candidates(
    model: ConvolutionalAutoencoder,
    data_loader: DataLoader,
    *,
    layers: tuple[int, ...],
    pool_kernel: int,
    patches_per_image: int,
    retinal_threshold: float,
    min_mask_coverage: float,
    device: torch.device,
    use_amp: bool,
    seed: int,
) -> np.ndarray:
    candidates = []
    random_generator = np.random.default_rng(seed)
    amp_enabled = use_amp and device.type == "cuda"
    for batch in tqdm(data_loader, desc="Local healthy references", unit="batch"):
        images = batch["image"].to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=amp_enabled
        ):
            maps = extract_encoder_feature_maps(model, images, layers)
        local_map = combine_local_feature_maps(maps, layers, pool_kernel)
        valid_mask = feature_grid_mask(
            images,
            local_map.shape[-2:],
            retinal_threshold=retinal_threshold,
            min_coverage=min_mask_coverage,
        )
        candidates.append(
            sample_masked_local_embeddings(
                local_map,
                valid_mask,
                patches_per_image=patches_per_image,
                random_generator=random_generator,
            )
        )
    return np.concatenate(candidates, axis=0)


@torch.inference_mode()
def evaluate_validation(
    model: ConvolutionalAutoencoder,
    data_loader: DataLoader,
    *,
    global_reference: MahalanobisReference,
    global_layer: int,
    local_reference: LocalMemoryReference,
    local_layers: tuple[int, ...],
    local_pool_kernel: int,
    retinal_threshold: float,
    min_mask_coverage: float,
    knn_k: int,
    query_chunk_size: int,
    memory_chunk_size: int,
    device: torch.device,
    use_amp: bool,
    examples_per_class: int,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    rows: list[dict[str, Any]] = []
    examples: list[dict[str, object]] = []
    example_counts = {0: 0, 1: 0}
    requested_layers = tuple(sorted(set((global_layer, *local_layers))))
    memory_bank = torch.from_numpy(local_reference.memory_bank).to(device)
    amp_enabled = use_amp and device.type == "cuda"

    for batch in tqdm(data_loader, desc="Feature validation", unit="batch"):
        images = batch["image"].to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type, dtype=torch.float16, enabled=amp_enabled
        ):
            maps = extract_encoder_feature_maps(model, images, requested_layers)
        global_embeddings = global_average_embeddings(maps[global_layer]).cpu().numpy()
        global_scores = global_reference.score(global_embeddings)

        local_map = combine_local_feature_maps(
            maps, local_layers, local_pool_kernel
        )
        valid_mask = feature_grid_mask(
            images,
            local_map.shape[-2:],
            retinal_threshold=retinal_threshold,
            min_coverage=min_mask_coverage,
        )
        local_scores, local_score_maps = score_local_feature_maps(
            local_map,
            valid_mask,
            local_reference,
            memory_bank,
            k=knn_k,
            query_chunk_size=query_chunk_size,
            memory_chunk_size=memory_chunk_size,
        )

        for index in range(images.shape[0]):
            label = int(batch["binary_label"][index])
            row = {
                "image": str(batch["image_name"][index]),
                "patient_id": str(batch["patient_id"][index]),
                "split": str(batch["split"][index]),
                "level": int(batch["level"][index]),
                "binary_label": label,
                "global_mahalanobis": float(global_scores[index]),
                "local_knn_max": float(local_scores["local_knn_max"][index].cpu()),
                "local_knn_top5pct_mean": float(
                    local_scores["local_knn_top5pct_mean"][index].cpu()
                ),
            }
            rows.append(row)
            if example_counts[label] < examples_per_class:
                examples.append(
                    {
                        "image": row["image"],
                        "binary_label": label,
                        "level": row["level"],
                        "original": images[index]
                        .float()
                        .cpu()
                        .permute(1, 2, 0)
                        .numpy(),
                        "local_score_map": local_score_maps[index].cpu().numpy(),
                    }
                )
                example_counts[label] += 1
    return pd.DataFrame(rows), examples
