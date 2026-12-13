"""Train or compare a matched pair. Use run_detail_joint.ps1 for the complete queue."""
import argparse
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("classification", "multitask", "compare", "check"))
    parser.add_argument("--pair", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--scratch", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{8}", args.pair):
        parser.error("Expected a standard project run ID")
    from src.classification import detail_joint as task

    if args.scratch:
        cfg = (task.ScratchProtocol(epochs=3, workers=0, smoke=True, warmup=1,
                                    minimum_epochs=2, patience=1, min_delta=2.)
               if args.smoke else task.ScratchProtocol())
    else:
        cfg = task.Protocol(epochs=2, workers=0, smoke=True) if args.smoke else task.Protocol()
    if args.action in task.ARMS:
        from src.classification.train_detail_joint import run_directory, train

        folder = run_directory(args.action, args.pair, cfg)
        if args.smoke and not folder.exists():
            train(args.action, args.pair, cfg, until=1)
        train(args.action, args.pair, cfg)
    else:
        from src.classification.compare_detail_joint import check, compare

        if args.action == "check":
            check(cfg)
        else:
            compare(args.pair, cfg)


if __name__ == "__main__":
    main()
