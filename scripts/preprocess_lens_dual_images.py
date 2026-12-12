"""Build the separate lossless Detail Encoder cache for clean_dataset train and validation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from tqdm import tqdm

from src.classification.dual_data import detail_cache, prepare_detail, read_detail
from src.classification.evaluation import read_dataset
from src.eyepacs_paths import DATASET_ROOT, PREPROCESSED_ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--size", type=int, default=768)
    parser.add_argument("--dr01-only", action="store_true", help="Cache only images labeled DR0/DR1.")
    parser.add_argument("--split", choices=("train", "val"), help="Prepare or verify one cohort first.")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.size < 288:
        parser.error("Provide at least one worker and a detail size of at least 288.")
    rows, digest = read_dataset("clean_dataset")
    all_allowed = set(rows.loc[rows.split.isin(("train", "val")), "image"])
    rows = rows.loc[rows.split.isin((args.split,) if args.split else ("train", "val"))]
    if args.dr01_only:
        rows = rows.loc[rows.level.isin((0, 1))]
    wanted = set(rows.image)
    global_cache = PREPROCESSED_ROOT / "crop_clahe_resize_512"
    if not args.dr01_only and not wanted <= {path.stem for path in global_cache.glob("*.png")}:
        raise ValueError(f"The global cache lacks train/validation inputs: {global_cache}")
    destination = detail_cache(args.size)
    if not args.verify_only:
        destination.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)

    def prepare(name):
        target = destination / f"{name}.png"
        if args.verify_only or target.exists():
            read_detail(target, args.size)
            return
        rgb, support = prepare_detail(DATASET_ROOT / "train" / f"{name}.jpeg", args.size)
        pixels = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGRA)
        pixels[:, :, 3] = support.astype(np.uint8) * 255
        ok, png = cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise OSError(f"Cannot encode {target}")
        stream = NamedTemporaryFile(dir=destination, prefix=f".{name}.", suffix=".tmp", delete=False)
        temporary = Path(stream.name)
        try:
            with stream:
                stream.write(png.tobytes())
            # Exclusive destination creation also protects existing cache entries when resumed.
            try:
                target.hardlink_to(temporary)
            except FileExistsError:
                read_detail(target, args.size)
        finally:
            temporary.unlink()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for _ in tqdm(pool.map(prepare, rows.image), total=len(rows), desc=f"Detail {args.size}", mininterval=5):
            pass
    present = {path.stem for path in destination.glob("*.png")}
    if not wanted <= present <= all_allowed:
        raise ValueError("Detail cache identifiers differ from the train/validation roster.")
    print(f"Verified {rows.split.value_counts().to_dict()}, split SHA-256 {digest}, {destination}")


if __name__ == "__main__":
    main()
