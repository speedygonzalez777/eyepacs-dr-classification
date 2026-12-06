"""The original V11 512-pixel retinal crop and field-of-view mask."""

import cv2
import numpy as np
from scipy import ndimage
import torch

from src.preprocessing import crop_black_border, load_rgb_image, resize_image


def preprocess(path):
    rgb = resize_image(crop_black_border(load_rgb_image(path), threshold=10, margin=.02), 512)
    bright = rgb.max(axis=2) > 5.1
    count, labels, stats, _ = cv2.connectedComponentsWithStats(bright.astype(np.uint8), connectivity=4)
    if count <= 1:
        return rgb, bright
    largest = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    return rgb, ndimage.binary_fill_holes(labels == largest)


def tensors(rgb, field, device):
    pixels = torch.from_numpy(np.ascontiguousarray(rgb)).to(device).permute(0, 3, 1, 2).float().div_(255)
    return pixels.contiguous(memory_format=torch.channels_last), torch.from_numpy(np.ascontiguousarray(field)).to(device)


def batch_inputs(paths, device):
    rgb, field = zip(*(preprocess(p) for p in paths), strict=True)
    return tensors(np.stack(rgb), np.stack(field), device)
