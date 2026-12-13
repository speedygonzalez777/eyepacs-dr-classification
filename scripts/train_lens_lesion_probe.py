"""Build lesion caches and run the paired frozen five-class experiment."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.classification.lesion_cache import WEIGHTS, build_cache
from src.classification.train_lesion_probe import EXPERIMENTS, compare, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cache = commands.add_parser("cache")
    cache.add_argument("--cache", required=True, type=Path)
    cache.add_argument("--segmenter", choices=WEIGHTS, default="external")
    cache.add_argument("--batch-size", type=int, default=2)
    cache.add_argument("--sample-per-grade", type=int)
    cache.add_argument("--save-maps", action="store_true")
    fit = commands.add_parser("train")
    fit.add_argument("--cache", required=True, type=Path)
    fit.add_argument("--experiment", required=True, choices=EXPERIMENTS)
    fit.add_argument("--epochs", type=int, default=40)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--batch-size", type=int, default=256)
    fit.add_argument("--sample-per-grade", type=int)
    resume = commands.add_parser("resume")
    resume.add_argument("--run", required=True, type=Path)
    report = commands.add_parser("compare")
    report.add_argument("--baseline", required=True, type=Path)
    report.add_argument("--fusion", required=True, type=Path)
    report.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    if args.command == "cache":
        if args.segmenter == "main" and args.sample_per_grade is None:
            parser.error("Main weights include RETLES and are available for a limited technical smoke sample.")
        build_cache(args.cache, args.segmenter, args.batch_size, args.sample_per_grade, args.save_maps)
    elif args.command == "train":
        train(args.cache, args.experiment, epochs=args.epochs, seed=args.seed, batch_size=args.batch_size,
              sample=args.sample_per_grade)
    elif args.command == "resume":
        train(run=args.run)
    else:
        print(json.dumps(compare(args.baseline, args.fusion, draws=args.draws), indent=2))


if __name__ == "__main__":
    main()

