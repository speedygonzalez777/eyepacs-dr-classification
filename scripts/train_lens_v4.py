"""Commands for a single controlled LensNet V4 boundary experiment."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.classification.lens_v4 import VARIANTS
from src.classification.lens_v4_data import prepare_teacher
from src.classification.train_lens_v4 import compare, series, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    teacher = commands.add_parser("teacher")
    teacher.add_argument("--sample-per-grade", type=int)
    fit = commands.add_parser("train")
    fit.add_argument("--variant", choices=VARIANTS, required=True)
    fit.add_argument("--seed", type=int, default=42)
    sweep = commands.add_parser("series")
    sweep.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS[:-1]))
    sweep.add_argument("--seeds", nargs="+", type=int, default=[42])
    for sub in (fit, sweep):
        sub.add_argument("--epochs", type=int, default=12)
        sub.add_argument("--batch-size", type=int, default=256)
        sub.add_argument("--sample-per-grade", type=int)
    commands.add_parser("resume").add_argument("--run", type=Path, required=True)
    diff = commands.add_parser("compare")
    diff.add_argument("--runs", nargs="+", type=Path, required=True)
    diff.add_argument("--best", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.command == "teacher":
        print(prepare_teacher(args.sample_per_grade))
    elif args.command == "train":
        train(args.variant, seed=args.seed, batch_size=args.batch_size, epochs=args.epochs,
              sample=args.sample_per_grade)
    elif args.command == "series":
        series(args.variants, args.seeds, args.epochs, args.batch_size, args.sample_per_grade)
    elif args.command == "resume":
        train(run=args.run)
    else:
        print(json.dumps(compare(args.runs, last=not args.best), indent=2))


if __name__ == "__main__":
    main()
