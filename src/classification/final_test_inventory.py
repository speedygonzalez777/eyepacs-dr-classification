"""Inventory EyePACS classifier runs and select checkpoints using development records."""
import csv
from collections import defaultdict
from dataclasses import dataclass, field, replace
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
from zipfile import ZipFile

import pandas as pd
import torch

from src.classification.evaluation import sha256_file
from src.classification.training_config import DR2PLUS_TARGET
from src.eyepacs_paths import PROJECT_ROOT, CLASSIFICATION_RESULTS, REFERENCE_SPLIT_SHA256


ROOT = PROJECT_ROOT
RESULTS = CLASSIFICATION_RESULTS
WORK = ROOT / "runs/final-test-evaluation"
OUTPUT = RESULTS / "final_test_results.csv"
MACRO = "val_5class_macro_f1"
AP01 = "val_dr01_pr_auc"
AUC01 = "val_dr01_roc_auc"
REGISTRY = ROOT / "docs/classification/classification_experiments.csv"
ARCHIVE = ROOT.parent / "lens_detail_4_runs.zip"
MIGRATIONS = RESULTS / "path_migrations.json"
MIGRATION_HASHES = ROOT / "docs/classification/result_migration/sha256.csv"
WEIGHT_SUFFIXES = {".pt", ".pth", ".ckpt"}
EXCEL_TESTED_RUNS = frozenset({
    "20261204T175843Z-2f30a63e", "20261204T231704Z-c045394c",
    "20261204T123633Z-7e00b500", "20261204T182219Z-45c9f263",
    "20261204T131533Z-47eb9225", "20261204T185839Z-8a371b90",
    "20261204T163919Z-202b082d", "20261204T194417Z-fb50deff",
    "20261204T135906Z-42121e54", "20261204T210829Z-d7502c30",
    "20261204T015729Z-4002948d", "20261204T223307Z-c1fe9291",
})
ENSEMBLE = ROOT / "runs/lens-ensemble/20261215T141736Z-33e58a27"
FUSION = ROOT / "runs/lens-v4/prediction-fusion/20261215T121920Z-a3453eb9"


def relative(path):
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)


def key_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def checkpoint(path):
    try:
        saved = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    except RuntimeError as error:
        if "mmap" not in str(error):
            raise
        saved = torch.load(path, weights_only=True, map_location="cpu")
    return saved.get("checkpoint", saved)


class Artifacts:
    def __init__(self):
        tracked = subprocess.run(
            ["git", "ls-files", "results", "configs", "runs", "checkpoints"],
            cwd=ROOT, check=True, capture_output=True, text=True,
        )
        self.tracked = set(tracked.stdout.splitlines())
        self.live = set()
        self.errors = {}
        self.archive = {}
        if ARCHIVE.is_file():
            with ZipFile(ARCHIVE) as archive:
                self.archive = {name.removeprefix("./"): name for name in archive.namelist()
                                if name.endswith(("/config.json", "/history.csv"))}
        for base in (ROOT / "results", ROOT / "runs", ROOT / "checkpoints", ROOT / "configs"):
            for folder, dirs, names in os.walk(base, onerror=self.on_error):
                dirs[:] = [name for name in dirs if name not in
                           {"final-test-evaluation", "tensorboard", "__pycache__", "fundus-lesions"}]
                self.live.update(relative(Path(folder) / name) for name in names
                                 if name.endswith((".pt", ".pth", ".ckpt", ".json", ".csv", ".csv.gz", ".npz")))
        self.files = self.live | self.tracked | set(self.archive)
        self.migrations, _ = self.json(MIGRATIONS)
        self.weights_by_directory = defaultdict(list)
        for name in sorted(self.live):
            path = ROOT / name
            if path.suffix not in WEIGHT_SUFFIXES or path.name.endswith(".torchscript.pt"):
                continue
            folder = path.parent
            if folder.name in ("epochs", "snapshots", "checkpoints"):
                folder = folder.parent
            self.weights_by_directory[folder].append(path)

    def locations(self, path):
        """Check registered migration aliases in both directions."""
        aliases = {path}
        for old, new in self.migrations.items():
            source, destination = ROOT / old, ROOT / new
            if path.is_relative_to(source):
                aliases.add(destination / path.relative_to(source))
            if path.is_relative_to(destination):
                aliases.add(source / path.relative_to(destination))
        return [path, *sorted(aliases - {path})]

    def on_error(self, error):
        self.errors[relative(Path(error.filename))] = error.winerror if hasattr(error, "winerror") else error.errno

    def read(self, path):
        name = relative(path)
        try:
            return path.read_bytes(), name
        except OSError:
            if name in self.archive:
                with ZipFile(ARCHIVE) as archive:
                    return archive.read(self.archive[name]), f"{ARCHIVE.name}:{name}"
            if name in self.tracked:
                result = subprocess.run(["git", "show", f":{name}"], cwd=ROOT, capture_output=True)
                if result.returncode == 0:
                    return result.stdout, f"git-index:{name}"
            return b"", ""

    def json(self, path):
        data, source = self.read(path)
        if not data:
            return {}, ""
        try:
            value = json.loads(data)
            if not isinstance(value, dict):
                raise ValueError("Expected a JSON object")
            return value, source
        except ValueError as error:
            self.errors[relative(path)] = f"{source}: {error}"
            return {}, source


@dataclass
class Run:
    folder: Path
    experiment: str
    run_id: str
    meta: dict
    history: list
    source: str
    training: dict = field(default_factory=dict)
    kind: str = "standard"
    task: str = "five_class"
    metric: str = MACRO
    epoch: int | None = None
    path: Path | None = None
    digest: str = ""
    reason: str = ""
    history_source: str = ""
    legacy: dict = field(default_factory=dict)
    members: dict = field(default_factory=dict)
    inventory: list = field(default_factory=list)
    note: str = ""
    blocker: str = ""
    best_history_epoch: int | None = None

    @property
    def id(self):
        return f"{self.experiment}/{self.run_id}" + (f"/{self.meta['stage']}" if "stage" in self.meta else "")

    @property
    def native_digest(self):
        data = self.meta.get("data") or {}
        return (data.get("split_sha256") or data.get("manifest_sha256") or self.meta.get("split_sha256")
                or (REFERENCE_SPLIT_SHA256 if self.kind == "standard" and self.training else ""))

    @property
    def architecture(self):
        return self.training.get("model_name") or self.meta.get("model_name") or self.legacy.get("architecture") or self.experiment


def detect(run):
    meta, exp = run.meta, run.experiment
    if meta.get("detail_joint_version"):
        run.kind = "joint"
        if meta.get("eye_grades") == [0, 1]:
            run.task, run.metric = "dr0_vs_dr1", AP01
    elif exp in {"lens_detail_dr01", "lens_detail_dr01_finetune", "lens_detail_dr01_finetune_1024"}:
        run.kind, run.task, run.metric = "detail", "dr0_vs_dr1", AUC01
    elif exp == "lens_detail_dr01_multitask_1024":
        run.kind, run.task, run.metric = "multitask", "dr0_vs_dr1", AUC01
    elif meta.get("lens_v4_format"):
        run.kind = "v4_frozen"
    elif exp.startswith("lens_v4_tiny_5class_image"):
        run.kind = "v4_image"
    elif meta.get("paired") or exp in {"lens_v2_tiny_5class_multi_teacher_kd", "lens_v2_tiny_5class_ce_control"}:
        run.kind = "continuation"
    elif meta.get("probe_format"):
        run.kind = "lesion_probe" if "lesion_probe" in exp else "embedding_probe"
    elif "repool" in exp:
        run.kind = "repool"
    elif "ma_probe" in exp or exp == "lens_detail_lesions_ddr":
        run.kind = "feature_probe"
        if "ma_probe" in exp:
            run.task, run.metric = "lesion_presence", "fixed_epoch"
        if exp == "lens_detail_lesions_ddr":
            run.task, run.metric = "lesion_localization", "val_macro_ap"
    elif not run.training or "model_name" not in run.training:
        run.kind = "legacy"
        run.task = "five_class" if run.legacy.get("target_classes") == "5" else "dr0_vs_dr1_dr4"
        run.metric = run.legacy.get("selection_metric") or "unknown"
    elif len(meta.get("classes", ())) != 5 and meta.get("target") != "level":
        run.task = "dr0_vs_dr1_dr4"
        run.metric = "val_loss" if run.architecture == "convnext_tiny" else "val_roc_auc"
    elif "specialist" in exp:
        run.metric = AUC01  # The released conditional model was selected for its adjacent-grade endpoint.


def validation_ranks(run):
    direction = -1 if any(word in run.metric for word in ("loss", "bce", "_ce")) else 1
    ranks = {}
    for row in run.history:
        try:
            score, epoch = float(row[run.metric]), int(row["epoch"])
        except (ValueError, KeyError, TypeError):
            continue
        if math.isfinite(score):
            ranks[epoch] = (direction * score, -epoch)
    return ranks


def selection(run):
    ranks = validation_ranks(run)
    if ranks:
        return max(ranks, key=ranks.get)
    epoch = run.legacy.get("checkpoint_epoch")
    return int(epoch) if epoch else None


def select_checkpoint(run, folders, artifacts):
    primary = {
        ("joint", AP01): "best_dr01_ap_model.pt",
        ("feature_probe", "fixed_epoch"): "final_model.pt",
        ("feature_probe", "val_macro_ap"): "best_localization_ap_model.pt",
        ("detail", AUC01): "best_model.pt",
        ("multitask", AUC01): "best_model.pt",
    }.get((run.kind, run.metric), "best_macro_f1_model.pt" if run.metric == MACRO else "best_model.pt")
    if run.meta.get("stage"):
        primary = f"{run.meta['stage']}_{primary}"
    names = [primary] if run.epoch is None else [
        primary, f"epochs/epoch_{run.epoch:02}.pt", f"epochs/epoch_{run.epoch}.pt",
        f"epochs/epoch_{run.epoch:03}.pt", "best_model.pt", "best_val_ce_model.pt",
        "best_tuned_f2_model.pt", "best_dr01_ap_model.pt", "last_checkpoint.pt",
    ]
    folders = list(dict.fromkeys(alias for folder in folders for alias in artifacts.locations(folder)))
    paths = dict.fromkeys([
        *(folder / filename for folder in folders for filename in names),
        *(path for folder in folders for path in artifacts.weights_by_directory[folder]),
    ])
    access_errors, read_errors, identity_errors = [], [], []
    ranked = validation_ranks(run)
    run.best_history_epoch = run.epoch if ranked else None
    alternatives = {}
    for path in paths:
        if run.meta.get("stage") and not path.name.startswith(run.meta["stage"] + "_"):
            continue
        try:
            path.stat()
            saved = checkpoint(path)
            epoch = saved.get("epoch")
            run.inventory.append({"path": relative(path), "epoch": epoch})
            native_binary = run.kind == "standard" and run.task == "dr0_vs_dr1_dr4" and path.name == primary
            if native_binary:
                values = [row for row in run.history if int(row.get("epoch", -1)) == epoch]
                if (len(values) != 1 or f"best_{run.metric}" not in saved or run.metric not in values[0]
                        or not math.isclose(float(values[0][run.metric]), saved[f"best_{run.metric}"], abs_tol=1e-10)):
                    continue
            elif run.epoch is None:
                if run.kind != "feature_probe" or path.name != primary or not isinstance(epoch, int):
                    continue
            elif epoch != run.epoch and epoch not in ranked:
                continue
            if not any(key in saved for key in ("model_state_dict", "classifier_state_dict")):
                continue
            if (saved.get("run_id", run.run_id) != run.run_id
                    or saved.get("experiment", run.experiment) != run.experiment
                    or saved.get("split_sha256", run.native_digest) != run.native_digest
                    or any(key in saved and key in run.training and saved[key] != run.training[key]
                           for key in ("model_name", "preprocessing", "image_size", "training_mode"))):
                identity_errors.append(relative(path))
                continue
            if epoch == run.epoch or native_binary or run.epoch is None:
                run.path, run.digest, run.epoch = path, sha256_file(path), epoch
                return
            alternatives.setdefault(epoch, []).append(path)
        except (FileNotFoundError, NotADirectoryError):
            continue
        except PermissionError:
            access_errors.append(relative(path))
        except Exception as error:
            read_errors.append(f"{relative(path)}: {type(error).__name__}: {error}")
    for epoch in sorted(alternatives, key=ranked.get, reverse=True):
        for path in alternatives[epoch]:
            try:
                run.path, run.digest, run.epoch = path, sha256_file(path), epoch
                return
            except PermissionError:
                access_errors.append(relative(path))
            except OSError as error:
                read_errors.append(f"{relative(path)}: {type(error).__name__}: {error}")
    run.path = folders[0] / primary
    if access_errors:
        run.blocker = "checkpoint_access_denied"
        run.reason = "Access denied when checking checkpoint candidates: " + "; ".join(access_errors)
    elif read_errors:
        run.blocker = "checkpoint_unreadable"
        run.reason = "Checkpoint read failed: " + "; ".join(read_errors)
    elif identity_errors:
        run.blocker = "checkpoint_identity"
        run.reason = "Candidate checkpoint provenance conflicts with the run: " + "; ".join(identity_errors)
    else:
        run.blocker = "selected_checkpoint_absent"
        epochs = sorted({entry["epoch"] for entry in run.inventory if isinstance(entry["epoch"], int)})
        run.reason = f"No checkpoint for selected epoch {run.epoch} in the searched locations"
        if epochs:
            run.reason += f". Available checkpoint epochs: {', '.join(map(str, epochs))}"


def discover(artifacts):
    registry = {}
    with REGISTRY.open(encoding="utf-8-sig", newline="") as stream:
        for record in csv.DictReader(stream):
            if record["run_path"]:
                registry[record["run_path"]] = record
    folders = {str(Path(name).parent.as_posix()) for name in artifacts.files if name.startswith(
        ("results/classification/", "checkpoints/", "runs/"))
        and name.endswith(("/config.json", "/history.csv", "/test_results.csv"))}
    folders.update(registry)
    groups = {}
    excluded = []
    for name in sorted(folders):
        folder = ROOT / name
        if re.search(r"(^|[/_-])(smoke|pilot|segments|benchmark)([/_-]|$)", name) or "/lens_hem/oof_" in name:
            excluded.append(name)
            continue
        metadata, config_ref = artifacts.json(folder / "config.json")
        if metadata.get("target") == DR2PLUS_TARGET:
            excluded.append(name)
            continue
        raw, history_ref = artifacts.read(folder / "history.csv")
        try:
            history = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
        except (UnicodeError, csv.Error) as error:
            artifacts.errors[relative(folder / "history.csv")] = str(error)
            history = []
        archived = registry.get(name, {})
        if not history and not archived.get("test_file") and f"{name}/test_results.csv" not in artifacts.files:
            excluded.append(name)
            continue
        exp = metadata.get("experiment") or archived.get("experiment") or folder.parent.name
        run_id = metadata.get("run_id") or archived.get("run_id") or folder.name
        training = metadata.get("training") or metadata.get("config") or {}
        if metadata.get("smoke") or training.get("smoke") or training.get("sample") is not None:
            excluded.append(name)
            continue
        run = Run(folder, exp, run_id, metadata, history, config_ref, training,
                  history_source=history_ref, legacy=archived)
        detect(run)
        groups.setdefault(run.id, []).append(run)

    runs = []
    for choices in groups.values():
        choices.sort(key=lambda run: (bool(run.source) and not run.source.startswith(("git-index:", ARCHIVE.name + ":")),
                                      len(run.history), bool(run.legacy)), reverse=True)
        run = choices[0]
        if len(choices) > 1:
            run.legacy = next((choice.legacy for choice in choices if choice.legacy), run.legacy)
        folders = [choice.folder for choice in choices]
        run.epoch = selection(run)
        select_checkpoint(run, folders, artifacts)
        runs.append(run)
        if run.kind == "detail" and run.history and "stage" in run.history[0]:
            for stage in ("head", "finetune"):
                history = [row for row in run.history if row["stage"] == stage]
                if not history:
                    continue
                staged = replace(run, meta={**run.meta, "stage": stage}, history=history, inventory=[],
                                 reason="", blocker="", digest="", legacy={})
                staged.epoch = selection(staged)
                select_checkpoint(staged, folders, artifacts)
                if staged.epoch == run.epoch:
                    continue
                runs.append(staged)
    return runs, excluded


def archived_hashes(artifacts):
    """Expected digests recorded before this audit, including inaccessible weights."""
    raw, _ = artifacts.read(MIGRATION_HASHES)
    hashes = {}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        hashes[row["old"]] = row["sha256_before"]
        hashes[row["new"]] = row["sha256_after"]
    manifest = ROOT / "docs/classification/lensnet_generations/checkpoint_manifest.csv"
    raw, _ = artifacts.read(manifest)
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        hashes[Path(row["checkpoint"]).as_posix()] = row["sha256"]
    for folder, filename, field in ((FUSION, "config.json", "sources"), (ENSEMBLE, "inputs.json", "models")):
        data, _ = artifacts.json(folder / filename)
        for item in data.get(field, {}).values():
            hashes[Path(item["path"]).as_posix()] = item["sha256"]
    return hashes


def composites(artifacts, digest):
    compare = ROOT / "runs/lens-multi-teacher/comparison"
    report, _ = artifacts.json(compare / "config.json")
    for path in sorted(compare.glob("*_student.pt")):
        try:
            ck = checkpoint(path)
        except (OSError, RuntimeError, ValueError) as error:
            yield Run(path.parent, f"lens_v2_continuation_{path.stem}", path.stem,
                      {"split_sha256": digest}, [], relative(path), kind="continuation", path=path,
                      reason=f"Unreadable continuation checkpoint: {error}")
            continue
        training = {key: ck[key] for key in ("model_name", "training_mode", "preprocessing", "image_size", "batch_size")}
        training.update(random_seed=42, preprocessed=True, **ck["lens_model_settings"])
        meta = {"split_sha256": ck["split_sha256"], "amp_dtype": "bfloat16"}
        run = Run(path.parent, ck["experiment"], ck["run_id"], meta, [], relative(path), training,
                  kind="continuation", path=path, epoch=ck["epoch"])
        if (ck["split_sha256"] != digest or ck["checkpoint_monitor"] != MACRO
                or report.get("signature", {}).get("smoke") is not False
                or sha256_file(path) != report.get("outputs", {}).get(path.name)):
            run.reason = "Continuation export differs from the clean validation protocol"
        else:
            run.digest = sha256_file(path)
        yield run
    for name in sorted(artifacts.live):
        if not re.search(r"/lens_dual_tiny_dr01_(?:hierarchy(?:_1024)?|fusion)\.pt$", name):
            continue
        path = ROOT / name
        run = Run(path.parent, path.stem, path.parent.name, {"split_sha256": digest}, [], relative(path),
                  kind="hard_hierarchy" if "hierarchy" in path.stem else "old_fusion", metric="frozen_validation_policy",
                  path=path)
        try:
            ck = checkpoint(path)
            bundle_digest = ck.get("split_sha256")
            if bundle_digest is None:
                receipt, ref = artifacts.json(path.with_name("audit.json"))
                if receipt.get("deployment", {}).get("threshold") == ck.get("threshold"):
                    bundle_digest = receipt.get("split_sha256")
            if bundle_digest != digest:
                raise ValueError("Bundle split identity is missing or different")
            run.digest = sha256_file(path)
            run.epoch = next((value.get("epoch") for key, value in ck["sources"].items() if key != "global"), None)
            if run.kind == "old_fusion":
                run.task = "dr0_vs_dr1"
        except Exception as error:
            run.reason = str(error)
        yield run
    for name in sorted(artifacts.live):
        if not (name.endswith("/selection.json") and "/lens_detail_dr01_multitask_1024/" in name):
            continue
        path = ROOT / name
        policy, ref = artifacts.json(path)
        deployed = policy["deployment"]
        ck_path = path.parent / deployed["filename"]
        run = Run(path.parent, "lens_detail_dr01_multitask_1024_hierarchy", path.parent.name,
                  {"split_sha256": digest, "deployment": deployed}, [], ref,
                  kind="multitask_hierarchy", metric="frozen_validation_policy", path=ck_path)
        try:
            saved = checkpoint(ck_path)
            if saved["split_sha256"] != digest or ck_path.stem != deployed["checkpoint"]:
                raise ValueError("Deployment checkpoint differs from its manifest or decision receipt")
            run.epoch, run.digest = saved["epoch"], sha256_file(ck_path)
        except (OSError, KeyError, ValueError, RuntimeError) as error:
            run.reason = str(error)
        yield run
    full = RESULTS / "fine_tuning/lens_v4_tiny/lens_v4_tiny_5class_image_split_full/20261214T231517Z-67c2ea69"
    if relative(full / "config.json") not in artifacts.files:
        config, ref = artifacts.json(FUSION / "config.json")
        source = config.get("sources", {}).get("full", {})
        run = Run(full, full.parent.name, full.name, {"split_sha256": digest}, [], ref,
                  {"seed": 42}, kind="v4_image", epoch=source.get("epoch", 10),
                  path=full / "best_macro_f1_model.pt", reason="Full Split run metadata is unavailable", blocker="run_metadata_unavailable")
        yield run
    v4_image = RESULTS / "fine_tuning/lens_v4_tiny/lens_v4_tiny_5class_image_split"
    for run_id, epoch in (("20261212T223919Z-57cbc77d", 10), ("20261212T214016Z-784bdbc0", None)):
        folder = v4_image / run_id
        if relative(folder / "history.csv") not in artifacts.files and relative(folder) in artifacts.errors:
            yield Run(folder, v4_image.name, run_id, {"split_sha256": digest}, [],
                      "docs/classification/lens_detail_lesions.md", kind="v4_image", epoch=epoch,
                      path=folder / "best_macro_f1_model.pt",
                      reason="Read access denied for the archived V4 image run", blocker="checkpoint_access_denied")
    locked = ROOT / "results/retinal_metric_locked/v4_locked_20261202_124543_196"
    for name in ("A0", "C1200", "D1200", "D6000", "C10000"):
        yield Run(locked, "retinal_metric_locked_readouts_" + name, locked.name,
                  {"split_sha256": REFERENCE_SPLIT_SHA256}, [],
                  "docs/research/eyepacs_reproduction.md", kind="metric_readouts",
                  metric="archived_update_budget",
                  reason="The private retinal-metric checkpoint and fitted readout receipts are outside the available archives",
                  blocker="private_archive_unavailable")
    oof = RESULTS / "hierarchy/lens_hem/oof_3fold/legacy"
    if relative(oof / "plan.json") in artifacts.files:
        yield Run(oof, "lens_hem_oof_3fold", "legacy", {"split_sha256": digest}, [],
                  relative(oof / "plan.json"), kind="oof_study", metric="patient_grouped_oof",
                  reason="The archived fold models have no final deployment rule",
                  blocker="evaluation_protocol_unavailable")
    # The roadmap retains FC logistic, the FC prior control and the four-model mean.
    # GDF is the best published weighted Lens-only vote.
    variants = [("FC", "lr"), ("FC", "prior"), ("GDFC", "soft"), ("GDF", "weighted")]
    verified = {}
    for folder, name, variants in (
        (ENSEMBLE, "five_grade_ensemble", variants),
        (FUSION, "v4_probability_fusion", [("GD", "soft")]),
    ):
        source = folder / ("inputs.json" if folder == ENSEMBLE else "config.json")
        meta, ref = artifacts.json(source)
        if folder == ENSEMBLE:
            members = meta.get("models", {})
        else:
            sources = meta.get("sources", {})
            members = {key: sources[value] for key, value in (("G", "global"), ("D", "detail")) if value in sources}
        for combo, method in variants:
            run = Run(folder, f"{name}_{combo}_{method}", folder.name, meta, [], ref, kind="ensemble",
                      metric="archived_validation_" + method, path=source,
                      members={key: members[key] for key in combo if key in members})
            if set(run.members) != set(combo) or meta.get("split_sha256") != digest:
                run.reason = "Ensemble source identities or validation manifest do not match"
                run.blocker = "checkpoint_identity"
            else:
                run.digest = key_digest({key: member["sha256"] for key, member in run.members.items()})
                for key, member in run.members.items():
                    path = ROOT / member["path"]
                    identity = (path, member["sha256"])
                    if identity not in verified:
                        failures = []
                        found = None
                        for candidate in artifacts.locations(path):
                            try:
                                if sha256_file(candidate) == member["sha256"]:
                                    found = candidate
                                    break
                                failures.append("dependency_identity")
                            except PermissionError:
                                failures.append("dependency_access_denied")
                            except FileNotFoundError:
                                failures.append("dependency_absent")
                            except OSError:
                                failures.append("dependency_unreadable")
                        verified[identity] = found, next(
                            (status for status in ("dependency_access_denied", "dependency_unreadable", "dependency_identity")
                             if status in failures), "dependency_absent")
                    found, blocker = verified[identity]
                    if found is None:
                        run.reason = f"Ensemble member {key} has audit status {blocker}: {relative(path)}"
                        run.blocker = blocker
                        break
                    if found != path:
                        run.members[key] = {**member, "path": relative(found)}
            yield run

