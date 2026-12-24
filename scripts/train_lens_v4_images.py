"""Fine-tune the matched V4 flat and split classifiers on paired EyePACS images."""
import argparse
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from src.classification.train_lens_v4_images import ImageConfig, SOURCES, initialize, make_loader, setup, train

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check")
    full = commands.add_parser("train")
    full.add_argument("--epochs", type=int, default=60)
    full.add_argument("--run-id", help="Optional ID in YYYYMMDDTHHMMSSZ-xxxxxxxx format")
    smoke = commands.add_parser("smoke")
    smoke.add_argument("--sample-per-grade", type=int, default=8)
    for sub in (check, full, smoke):
        sub.add_argument("--full-split", action="store_true", help="Use the three-phase Split protocol")
    for sub in (full, smoke):
        sub.add_argument("--variant", choices=tuple(SOURCES), required=True)
        sub.add_argument("--seed", type=int, default=42)
        sub.add_argument("--batch-size", type=int, default=8)
        sub.add_argument("--accumulation", type=int, default=4)
        sub.add_argument("--workers", type=int, default=4 if sub is full else 0)
    commands.add_parser("resume").add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "check":
        device = setup(42)
        for i, variant in enumerate(("split",) if args.full_split else SOURCES):
            model, rows, _, _, source = initialize(ImageConfig(variant, full_split=args.full_split), device)
            if i == 0:
                for split, frame in rows.items():
                    make_loader(frame, split, 8, 0, 42, preflight=True)
            print(f"{variant} verified {source} train={len(rows['train'])} val={len(rows['val'])}")
            del model
        return
    if args.command == "resume":
        train(run=args.run)
        return
    small = args.command == "smoke"
    cfg = ImageConfig(variant=args.variant, full_split=args.full_split, seed=args.seed, batch_size=args.batch_size,
                      accumulation=args.accumulation, workers=args.workers,
                      sample=args.sample_per_grade if small else None, epochs=4 if small else args.epochs)
    if small:
        run = train(cfg, until=1 if cfg.full_split else 2)
        if cfg.full_split:
            train(run=run, until=2)
        train(run=run)
    else:
        if args.run_id and not re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{8}", args.run_id):
            parser.error("Expected a standard project run ID")
        train(cfg, run_id=args.run_id)


if __name__ == "__main__":
    main()
