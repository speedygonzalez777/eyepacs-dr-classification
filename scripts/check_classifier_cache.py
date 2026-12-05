"""Verify the local classifier PNG cache against the original image roster."""
import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.classification.evaluation import read_dataset
from src.classification.training_config import PREPROCESSED_VARIANTS
from src.eyepacs_paths import PREPROCESSED_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-bf16", action="store_true")
    args = parser.parse_args()

    original, _ = read_dataset("original")
    clean, digest = read_dataset("clean_dataset")
    expected = {f"{image}.png" for image in original.image}
    print(f"clean_dataset: {len(clean)} images, SHA-256 {digest}", flush=True)
    for variant in PREPROCESSED_VARIANTS:
        directory = PREPROCESSED_ROOT / f"{variant}_512"
        with os.scandir(directory) as entries:
            present = {
                entry.name for entry in entries
                if entry.name in expected and entry.is_file() and entry.stat().st_size > 24
            }
        missing = expected - present
        if missing:
            raise RuntimeError(f"{directory}: {len(missing)} missing or empty PNGs, e.g. {sorted(missing)[:5]}")
        print(f"{directory}: {len(present)}/{len(expected)} PNGs", flush=True)

    if args.require_bf16:
        import torch

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("CUDA with native BF16 support is required")
        print(f"CUDA BF16: {torch.cuda.get_device_name()}", flush=True)


if __name__ == "__main__":
    main()
