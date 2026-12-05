"""Build lossless 512-pixel classifier inputs from the original EyePACS roster."""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from tqdm import tqdm

from src.data.preprocessing import PREPROCESSING_FUNCTIONS, load_rgb_image
from src.eyepacs_paths import DATASET_ROOT, PREPROCESSED_ROOT, REFERENCE_SPLIT


VARIANTS = ("crop_resize", "crop_clahe_resize")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--variant", choices=VARIANTS, help="Prepare just one of the two variants.")
    parser.add_argument("--verify-existing", action="store_true",
                        help="Also compare every existing PNG against the source JPEG.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    with REFERENCE_SPLIT.open(newline="") as stream:
        images = [row["image"] for row in csv.DictReader(stream)]
    if len(images) != 35126 or len(set(images)) != len(images):
        raise ValueError("Expected 35,126 distinct original EyePACS images")

    cv2.setNumThreads(1)
    for variant in (args.variant,) if args.variant else VARIANTS:
        destination = PREPROCESSED_ROOT / f"{variant}_512"
        destination.mkdir(parents=True, exist_ok=True)
        preprocess = PREPROCESSING_FUNCTIONS[variant]

        def prepare(image_id):
            target = destination / f"{image_id}.png"
            existing = None
            if target.is_file():
                try:
                    existing = load_rgb_image(target)
                    if existing.shape == (512, 512, 3) and not args.verify_existing:
                        return
                except ValueError:
                    pass  # Rebuild a PNG that could not be decoded.
            pixels = preprocess(DATASET_ROOT / "train" / f"{image_id}.jpeg", size=512)
            if existing is not None and np.array_equal(existing, pixels):
                return
            temporary = target.with_suffix(".tmp.png")
            bgr = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
            if not cv2.imwrite(str(temporary), bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                raise OSError(f"Cannot write {temporary}")
            if not np.array_equal(load_rgb_image(temporary), pixels):
                raise ValueError(f"PNG pixel mismatch: {image_id}")
            temporary.replace(target)

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            chunks = range(0, len(images), 256)
            with tqdm(total=len(images), desc=variant, mininterval=5) as progress:
                for start in chunks:
                    for _ in pool.map(prepare, images[start:start + 256]):
                        progress.update()


if __name__ == "__main__":
    main()
