"""Show the current classifier training in a single terminal window."""
import argparse
import json
import os
from pathlib import Path
import re
import time


LOGS = Path(__file__).resolve().parents[1] / "runs" / "classifier-queue"


def tail(path: Path, size: int = 8192) -> str:
    try:
        with path.open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            start = max(0, stream.tell() - size)
            stream.seek(start)
            data = stream.read(size).decode("utf-8-sig", errors="replace")
    except FileNotFoundError:
        return ""
    return re.split(r"[\r\n]", data, maxsplit=1)[-1] if start else data


def training_view() -> str:
    for line in reversed(tail(LOGS / "status.jsonl").splitlines()):
        try:
            run = json.loads(line)
        except json.JSONDecodeError:
            continue
        break
    else:
        return "Oczekiwanie na pierwszy trening."

    output = tail(Path(run["stdout"])).rstrip().splitlines()[-16:]
    errors = tail(Path(run["stderr"]))
    progress = []
    if run["status"] == "failed":
        progress = errors.rstrip().splitlines()[-5:]
    elif run["status"] == "running":
        progress = re.findall(r"Training:[^\r\n]*", errors)[-1:]
    title = f'{run["position"]}/8  {run["experiment"]}  {run["preprocessing"]}  [{run["status"]}]'
    return "\n".join([title, run["run_id"], "", *output, "", *progress])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="Print one snapshot and exit.")
    args = parser.parse_args()
    if args.once:
        print(training_view())
        return
    if os.name == "nt":
        os.system("")  # Enable ANSI terminal sequences in the Windows console.
    previous = None
    print("\033[2J", end="", flush=True)
    try:
        while True:
            current = training_view()
            if current != previous:
                print(f"\033[H{current}\033[J", flush=True)
                previous = current
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nPodgląd zamknięty.")


if __name__ == "__main__":
    main()
