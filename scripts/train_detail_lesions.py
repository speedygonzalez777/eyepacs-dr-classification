"""External Detail pretraining, recovery and matched EyePACS development probes."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("prepare")
    commands.add_parser("audit")
    commands.add_parser("smoke")
    for action in ("train", "resume", "compare"):
        sub = commands.add_parser(action)
        if action != "train":
            sub.add_argument("--run", type=Path, required=True)
        if action != "compare":
            sub.add_argument("--compare", action="store_true", help="Run fixed probes after export")
    args = parser.parse_args()
    if args.action in ("prepare", "audit"):
        from src.classification.detail_lesion_data import audit, prepare
        (prepare if args.action == "prepare" else audit)()
        return
    from src.classification.train_detail_lesions import Config, train

    if args.action == "smoke":
        cfg = Config(epochs=2, samples=Config.batch*2+5, workers=0, smoke=True)
        run = train(cfg, until=1)
        train(run=run)
    elif args.action == "train":
        run = train(Config())
    elif args.action == "resume":
        run = train(run=args.run)
    else:
        run = args.run.resolve()
    if args.action in ("compare", "smoke") or args.compare:
        from src.classification.detail_lesion_transfer import compare
        compare(run, smoke=args.action == "smoke")


if __name__ == "__main__":
    main()
