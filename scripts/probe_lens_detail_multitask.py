"""Extract reusable validation and train embeddings for the frozen-severity experiment."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.classification.detail_embedding_cache import extract_embeddings
from src.classification.detail_multitask_data import PROBES, cohorts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROBES)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--extract-only", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Embedding extraction requires CUDA BF16.")
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    rosters, digest = cohorts()
    cache = {name: extract_embeddings(rosters[name], digest, args.output / "embeddings", args.workers)
             for name in ("val", "train")}
    if not args.extract_only:
        from src.classification.probe_detail_severity import run_probes

        run_probes(cache, rosters, digest, args.output)


if __name__ == "__main__":
    main()
