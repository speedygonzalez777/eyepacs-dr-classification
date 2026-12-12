"""Plan the historical result migration, verify SHA-256, and preserve resume segments."""

import argparse
import csv
from hashlib import file_digest
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.classification.result_paths import result_run_directory, training_method
from src.eyepacs_paths import CLASSIFICATION_RESULTS as RESULTS


OLD = RESULTS / "transfer_learning"
CAPACITY = "20261209T203341Z-e072ec24"
CAPACITY_EXPERIMENT = "lens_v1_capacity_matched_5class"
RESUMED = ROOT / "runs/resume" / CAPACITY_EXPERIMENT / CAPACITY
REPORT = ROOT / "docs/classification/result_migration"
MAP = RESULTS / "path_migrations.json"
HIERARCHIES = {
    "lens-dr01-fusion-1796683761013": ("lens_dual_tiny_dr01", "fusion", "1796683761013"),
    "lens-dr01-hierarchy-1796686193098": ("lens_dual_tiny_dr01", "hierarchy_768", "1796686193098"),
    "lens-dr01-hierarchy-1796686258383": ("lens_dual_tiny_dr01", "hierarchy_768", "1796686258383"),
    "lens-hierarchy-1024-1796721614531": ("lens_dual_tiny_dr01", "hierarchy_1024", "1796721614531"),
    "lens-hierarchy-complete-1796687901774": ("lens_dual_tiny_dr01", "hierarchy_validation", "1796687901774"),
    "lens-hierarchy-complete-1796687901774-report": ("lens_dual_tiny_dr01", "hierarchy_validation", "1796687901774-report"),
    "lens-hem-oof-3fold": ("lens_hem", "oof_3fold", "legacy"),
}
LEGACY_TRANSFER = (
    "convnext_base/convnext_base_crop_clahe_resize",
    "convnext_large/convnext_large_crop_clahe_resize_lr5e-5_wd0.01_dropout0.3",
    "convnext_large/convnext_large_partial_crop_clahe_resize",
    "convnext_large/crop_clahe_resize",
    "convnext_large/crop_greenben_resize",
    "convnext_large/crop_resize",
    "swin_v2_tiny/swin_v2_tiny_crop_clahe_resize",
)


def rel(path):
    return path.relative_to(ROOT).as_posix()


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def method_from_metadata(metadata):
    config = metadata["training"]
    sources = metadata.get("sources", {})
    pretrained = metadata.get("pretrained_weights")
    task = bool(isinstance(pretrained, dict) or sources.get("local_sha256"))
    hierarchy = bool(metadata.get("frozen_global_source") or (sources.get("local_sha256") and sources.get("global_sha256")))
    teacher = bool(config.get("kd_teacher_run") or metadata.get("distillation_teacher"))
    if "pretrained_weights" not in metadata and not task:
        # Older ImageNet results omit the weights identifier. There is no move based on this record.
        return None
    return training_method(pretrained=bool(pretrained), task_checkpoint=task, hierarchy=hierarchy,
                           teacher=teacher, frozen_source=hierarchy)


def plan():
    moves, methods = {}, {}
    for config in sorted(OLD.glob("*/*/*/config.json")):
        old = config.parent
        meta = json.loads(config.read_bytes())
        method = method_from_metadata(meta)
        if method is None or method["category"] == "transfer_learning":
            continue
        new = result_run_directory(method, meta["training"]["model_name"], old.parent.name, old.name)
        methods[rel(new)] = method
        if old.name == CAPACITY:
            assert (RESUMED / "config.json").read_bytes() == config.read_bytes()
            first = (old / "history.csv").read_bytes()
            final = (RESUMED / "history.csv").read_bytes()
            assert final.startswith(first)
            moves[RESUMED] = new
            new = new / "segments/original"
        moves[old] = new
    dino = RESULTS / "dinov3_linear_probe/vits16/vits16_crop_clahe_resize"
    method = training_method(pretrained=True)
    dest = result_run_directory(method, "dinov3_vits16", "vits16_crop_clahe_resize", "legacy")
    moves[dino], methods[rel(dest)] = dest, method | {"backbone": "frozen"}
    for folder, parts in HIERARCHIES.items():
        method = training_method(hierarchy=True)
        if folder != "lens-hem-oof-3fold":
            method.update(initialization="frozen_in_domain_checkpoints",
                          techniques=["frozen_in_domain_source", "hierarchy"])
        dest = result_run_directory(method, *parts)
        moves[ROOT / "runs" / folder], methods[rel(dest)] = dest, method
    return moves, methods


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def check_paths(moves):
    for old, new in moves.items():
        if not old.resolve().is_relative_to(ROOT) or not new.resolve().is_relative_to(RESULTS):
            raise ValueError(f"Path outside the workspace: {old} -> {new}")
        if not old.is_dir() or new.exists():
            raise ValueError(f"Missing source or existing destination: {old} -> {new}")
        if any(path.name.endswith((".pt.tmp", ".pt.pending")) for path in old.rglob("*")):
            raise ValueError(f"An incomplete checkpoint write exists in {old}.")
    if len(set(moves.values())) != len(moves):
        raise ValueError("Multiple run directories target the same destination.")


def build_receipt(moves):
    files, checksums = [], []
    for old, new in moves.items():
        for path in sorted(old.rglob("*")):
            if not path.is_file():
                continue
            destination = new / path.relative_to(old)
            size = path.stat().st_size
            files.append((path, destination, size))
            if path.suffix in {".pt", ".pth", ".ckpt", ".safetensors"} and "embeddings" not in path.relative_to(old).parts:
                checksums.append((rel(path), rel(destination), size, digest(path)))
    return files, checksums


def move_directory(old, new):
    if old == new.parent or new == old.parent:
        # A legacy run is moving beneath its former experiment directory.
        with TemporaryDirectory(dir=old.parent if old == new.parent else new.parent) as temp:
            stage = Path(temp) / "run"
            old.rename(stage)
            try:
                if old == new.parent:
                    old.mkdir()
                else:
                    new.rmdir()
                stage.rename(new)
            except Exception:
                if old == new.parent and old.is_dir():
                    old.rmdir()
                old.parent.mkdir(parents=True, exist_ok=True)
                stage.rename(old)
                raise
    else:
        new.parent.mkdir(parents=True, exist_ok=True)
        old.rename(new)


def append_json(path, additions):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.keys() & additions.keys():
        raise ValueError(f"Existing migration entries in {path}")
    staged = path.with_suffix(".json.tmp")
    write_json(staged, data | additions)
    staged.replace(path)


def run(apply, legacy_flat=False):
    if legacy_flat:
        moves = {OLD / suffix: OLD / suffix / "legacy" for suffix in LEGACY_TRANSFER}
        methods = {rel(new): training_method(pretrained=True) for new in moves.values()}
    else:
        moves, methods = plan()
    check_paths(moves)
    if not apply:
        for old, new in moves.items():
            print(f"{rel(old)} -> {rel(new)}")
        return
    if not legacy_flat and (MAP.exists() or REPORT.exists()):
        raise FileExistsError("Migration map or report already exists.")
    if legacy_flat and not (MAP.is_file() and (REPORT / "sha256.csv").is_file() and (REPORT / "methods.json").is_file()):
        raise FileNotFoundError("The initial migration report is required for the legacy archive pass.")
    files, checksums = build_receipt(moves)
    completed = []
    try:
        for old, new in moves.items():
            move_directory(old, new)
            completed.append((old, new))
        for _, destination, size in files:
            if destination.stat().st_size != size:
                raise ValueError(f"File size changed: {destination}")
        for _, after, _, expected in checksums:
            if digest(ROOT / after) != expected:
                raise ValueError(f"SHA-256 changed: {after}")
    except Exception:
        for old, new in reversed(completed):
            move_directory(new, old)
        raise
    aliases = {rel(old): rel(new) for old, new in moves.items()}
    if legacy_flat:
        append_json(MAP, aliases)
        append_json(REPORT / "methods.json", methods)
    else:
        original = next(old for old, path in moves.items() if path.name == "original")
        write_json(moves[RESUMED] / "resume_provenance.json", {
            "run_id": CAPACITY, "resume_from_epoch": 44, "final_epoch": 71,
            "original_location": rel(original), "resumed_location": rel(RESUMED),
            "original_snapshot": "segments/original", "stop_reason": "macro_f1_patience",
        })
        REPORT.mkdir(parents=True, exist_ok=False)
        write_json(MAP, aliases)
        write_json(REPORT / "methods.json", methods)
    with (REPORT / "sha256.csv").open("a" if legacy_flat else "x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        if not legacy_flat:
            writer.writerow(("old", "new", "bytes", "sha256_before", "sha256_after"))
        writer.writerows((*row, row[-1]) for row in checksums)
    print(f"Verified {len(files)} moved files in {len(moves)} directories, including {len(checksums)} checkpoints.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Apply after checking for active trainings.")
    parser.add_argument("--legacy-flat", action="store_true", help="Normalize the original flat ImageNet run directories.")
    args = parser.parse_args()
    if args.apply:
        with FileLock(RESULTS / ".migration.lock", timeout=0):
            run(True, args.legacy_flat)
    else:
        run(False, args.legacy_flat)
