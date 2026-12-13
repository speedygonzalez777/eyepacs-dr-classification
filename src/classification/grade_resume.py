"""Commit five-grade epoch state and repair its derived files on resume."""
from difflib import get_close_matches
import json
import os
from pathlib import Path
from pickle import UnpicklingError
import random
from tempfile import TemporaryDirectory
import time

import numpy as np
import pandas as pd
import torch

from src.classification.training_progress import report_checkpoint


LAST_CHECKPOINT = "last_checkpoint.pt"
RUN_CONFIG = "config.json"


class ResumeError(ValueError):
    """The saved run cannot be safely resumed."""


def require_run_directory(directory):
    if directory.is_dir():
        return
    siblings = (
        [path.name for path in directory.parent.iterdir() if not path.name.startswith(".") and path.is_dir()
         and ((path / RUN_CONFIG).is_file() or (path / LAST_CHECKPOINT).is_file())]
        if directory.parent.is_dir() else []
    )
    matches = get_close_matches(directory.name, siblings, n=1)
    hint = f" Did you mean {directory.with_name(matches[0])}?" if matches else ""
    raise ResumeError(f"Run directory does not exist: {directory}.{hint}")


def _publish_file(temporary, path):
    # Windows readers (including indexers) may briefly prevent an atomic replace.
    for delay in (.05, .1, .2, .4, .8):
        try:
            temporary.replace(path)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in (5, 32, 33):
                raise
            time.sleep(delay)
    temporary.replace(path)


def write_run_metadata(directory, metadata):
    temporary = directory / (RUN_CONFIG + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    _publish_file(temporary, directory / RUN_CONFIG)


def initialize_run(directory, metadata):
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise FileExistsError(f"Run directory already exists: {directory}")
    with TemporaryDirectory(dir=directory.parent, prefix=f".{directory.name}-") as temporary:
        staging = Path(temporary)
        write_run_metadata(staging, metadata)
        staging.rename(directory)


def load_run(directory):
    require_run_directory(directory)
    config_path = directory / RUN_CONFIG
    checkpoint_path = directory / LAST_CHECKPOINT
    state = load_committed_epoch(directory) if checkpoint_path.exists() else None
    try:
        metadata = json.loads(config_path.read_text(encoding="utf-8"))
    except (FileNotFoundError, UnicodeError, json.JSONDecodeError):
        metadata = None
    embedded = state.get("metadata") if state is not None else None
    if not isinstance(metadata, dict) or not {"experiment", "training", "data"} <= metadata.keys():
        if embedded is None:
            raise ResumeError(f"No readable configuration in {config_path} or {checkpoint_path}.")
        return embedded, state, True
    if embedded is not None and embedded != metadata:
        raise ResumeError("config.json differs from the configuration in last_checkpoint.pt.")
    if state is None and ("resume_training" not in metadata or (directory / "history.csv").exists()
                          or any(directory.glob("*.pt"))):
        raise ResumeError(f"No resumable epoch state in {checkpoint_path}.")
    return metadata, state, False


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    with temporary.open("r+b") as stream:
        os.fsync(stream.fileno())
    _publish_file(temporary, path)


def write_history(directory, history):
    temporary = directory / "history.csv.tmp"
    pd.DataFrame(history).to_csv(temporary, index=False)
    _publish_file(temporary, directory / "history.csv")


def capture_rng(device):
    generator, keys, position, has_gaussian, gaussian = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (generator, keys.tolist(), position, has_gaussian, gaussian),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    generator, keys, position, has_gaussian, gaussian = state["numpy"]
    np.random.set_state((generator, np.asarray(keys, dtype=np.uint32), position, has_gaussian, gaussian))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def publish_epoch(directory, checkpoint, selectors, *, repair=False):
    for filename, monitor in selectors.items():
        score = checkpoint["metrics"][monitor]
        destination = directory / filename
        if repair and destination.is_file():
            published = torch.load(destination, map_location="cpu", weights_only=True, mmap=True)
            if (published.get("run_id") != checkpoint["run_id"] or published["epoch"] > checkpoint["epoch"]):
                raise ResumeError(f"{destination} disagrees with the committed epoch.")
            if published["epoch"] == checkpoint["epoch"]:
                if published.get("checkpoint_monitor") != monitor or published["metrics"][monitor] != score:
                    raise ResumeError(f"{destination} disagrees with the committed selection.")
                continue
            del published
        save_checkpoint(destination, {**checkpoint, "checkpoint_monitor": monitor, f"best_{monitor}": score})
        if not repair:
            report_checkpoint(filename, monitor, score, best_path=destination)


def publish_snapshot(directory, checkpoint, *, repair=False):
    destination = directory / f"epoch_{checkpoint['epoch']:02d}.pt"
    if destination.exists():
        if not repair:
            raise FileExistsError(destination)
        published = torch.load(destination, map_location="cpu", weights_only=True, mmap=True)
        identity = ("experiment", "run_id", "epoch", "split_sha256", "metrics")
        if any(published.get(key) != checkpoint[key] for key in identity):
            raise ResumeError(f"{destination} disagrees with the committed epoch.")
        return
    training_state = {"optimizer_state_dict", "scheduler_state_dict", "scaler_state_dict"}
    save_checkpoint(destination, {key: value for key, value in checkpoint.items() if key not in training_state})
    if not repair:
        report_checkpoint(destination.name)


def commit_epoch(directory, checkpoint, history, selectors, state, *, snapshot=False):
    # Commit once before writing derived files so resuming can complete a partially published epoch.
    save_checkpoint(directory / LAST_CHECKPOINT, {
        "checkpoint": checkpoint, "history": history, "selectors": selectors, **state,
        **({"snapshot": True} if snapshot else {}),
    })
    write_history(directory, history)
    publish_epoch(directory, checkpoint, selectors)
    if snapshot:
        publish_snapshot(directory, checkpoint)


def load_committed_epoch(directory):
    path = directory / LAST_CHECKPOINT
    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except (EOFError, OSError, RuntimeError, UnpicklingError, ValueError) as error:
        raise ResumeError(f"Could not read the committed state from {path}: {error}") from error
    if not isinstance(state, dict) or not {"checkpoint", "history", "selectors", "early_stopping", "rng"} <= state.keys():
        raise ResumeError(f"Incomplete epoch state in {path}.")
    return state


def repair_epoch(directory, state):
    publish_epoch(directory, state["checkpoint"], state["selectors"], repair=True)
    if state.get("snapshot"):
        publish_snapshot(directory, state["checkpoint"], repair=True)
    write_history(directory, state["history"])
