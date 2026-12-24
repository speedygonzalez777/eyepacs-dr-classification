"""Audit and run the fixed EyePACS clean test queue; publish one durable result per checkpoint."""
import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import traceback

from filelock import FileLock
import torch

from src.classification.checkpoint_selection import (
    BCE_MONITOR, CHECKPOINT_MONITORS, DR01_AUC_MONITOR, F2_MONITOR, CheckpointSelection,
)
from src.classification.evaluation import read_dataset, sha256_file
from src.eyepacs_paths import CLEAN_DATASET_MANIFEST, DATASET_MANIFESTS, DATASET_ROOT
from src.classification.final_test_inventory import (
    EXCEL_TESTED_RUNS, Artifacts, OUTPUT, ROOT, WORK, archived_hashes, composites, discover, key_digest, relative,
)
from src.classification.final_test_replay import (
    BINARY_COLUMNS, GRADE_COLUMNS, IMAGENET, TECH_COLUMNS, development, grade_aggregates, replay, training_config,
)


PROTOCOL = "clean-final-v1"
HEAD = ("record_id", "row_role", "model_name", "experiment", "architecture", "training_method", "run_id",
        "dataset", "training_manifest_sha256", "test_manifest", "test_manifest_sha256", "sample_count",
        "target", "seed", "checkpoint_epoch", "best_history_epoch", "selection_metric", "checkpoint_path", "checkpoint_sha256", "archived_checkpoint_sha256", "component_sha256",
        "preprocessing", "normalization", "input_resolution", "status", "queue_state", "test_history",
        "config_source", "history_source", "result_source", "blocker", "reason", "fingerprint")
TRAIN_COLUMNS = (
    "batch_size", "effective_batch_size", "learning_rate", "configured_learning_rate", "epochs_completed",
    "trainable_parameters_at_checkpoint", "training_epoch_seconds", "training_seconds_through_checkpoint",
    "training_run_wall_seconds", "training_time_source", "epoch_record_interval_seconds", "epoch_record_time_source",
    "train_loss", "train_loss_definition", "train_5class_ce",
    "train_binary_bce", "train_eval_loss", "train_eval_binary_bce", "train_eval_source",
    "train_kd_loss", "train_ordinal_loss", "train_local_ce_loss",
    "train_dr01_bce", "train_dr01_weighted_bce", "train_weighted_bce", "train_severity_bce",
    "train_severity_weighted_bce", "train_classification_loss", "train_localization_loss",
    "train_weighted_localization", "train_global_drift", "train_detail_drift",
)
VAL_COLUMNS = (
    "checkpoint_metrics_source", "val_manifest_sha256", "val_protocol", "val_loss", "val_loss_definition",
    "val_5class_ce", "val_binary_bce", "val_weighted_bce", "val_severity_unweighted_bce",
    "val_severity_weighted_bce", "val_weighted_total_loss", "val_classification_loss", "val_localization_loss",
    *(f"val_{key}" for key in (*BINARY_COLUMNS, *GRADE_COLUMNS)),
)
LOSS_COLUMNS = ("test_loss_definition", "test_loss_source")
COLUMNS = (*HEAD, "loss", "5class_ce", "binary_bce", *BINARY_COLUMNS, *GRADE_COLUMNS, *TECH_COLUMNS,
           *TRAIN_COLUMNS, *VAL_COLUMNS, *LOSS_COLUMNS)
EXECUTABLE = {"standard", "continuation", "detail", "joint", "multitask", "hard_hierarchy",
              "multitask_hierarchy", "old_fusion", "v4_frozen", "v4_image", "ensemble",
              "repool", "embedding_probe", "lesion_probe"}


def atomic(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False) as tmp:
        pending = Path(tmp.name)
        try:
            write(tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
        except BaseException:
            tmp.close()
            pending.unlink()
            raise
    try:
        os.replace(pending, path)
    finally:
        pending.unlink(missing_ok=True)


def publish(rows, path=OUTPUT, columns=COLUMNS):
    def write(stream):
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "N/A") for key in columns})
    atomic(path, write)


def load_previous():
    if not OUTPUT.is_file():
        return {}
    with OUTPUT.open(encoding="utf-8-sig", newline="") as stream:
        return {row["record_id"]: row for row in csv.DictReader(stream)}


def dependency_status(path):
    try:
        with path.open("rb"):
            pass
    except PermissionError:
        return "dependency_access_denied"
    except (FileNotFoundError, NotADirectoryError):
        return "dependency_absent"
    except OSError:
        return "dependency_unreadable"
    return ""


def path_requirements(run):
    if run.kind == "v4_frozen":
        from src.classification.lens_v4_data import DETAIL_CACHE, GLOBAL_CACHE
        from src.classification.lesion_cache import LENS_PATH
        from src.classification.detail_multitask_data import LOCAL_RUN
        yield ROOT / LENS_PATH
        yield (ROOT / LENS_PATH).with_name("config.json")
        if run.meta.get("variant") not in ("flat_g", "factor_g"):
            yield ROOT / f"results/classification/fine_tuning/lens_detail_dr01_finetune_1024/lens_detail_dr01_finetune_1024/{LOCAL_RUN}/best_pr_auc_model.pt"
        for key in run.meta["data"]["shards"]:
            kind, name = key.split("/", 1)
            if name.startswith("val-"):
                yield (GLOBAL_CACHE if kind == "global" else DETAIL_CACHE) / name
    elif run.kind in ("embedding_probe", "lesion_probe"):
        from src.classification.lesion_cache import LENS_PATH, WEIGHTS
        yield ROOT / LENS_PATH
        yield (ROOT / LENS_PATH).with_name("config.json")
        if run.kind == "lesion_probe":
            yield ROOT / "runs/fundus-lesions" / WEIGHTS[run.meta["data"]["segmenter"]][2]
    elif run.kind == "repool":
        from src.classification.detail_patch_cache import EXPORT
        from src.classification.detail_multitask_data import LOCAL_RUN
        yield ROOT / f"results/classification/fine_tuning/lens_detail_dr01_finetune_1024/lens_detail_dr01_finetune_1024/{LOCAL_RUN}/best_pr_auc_model.pt"
        if run.meta.get("arm") == "pretrained":
            yield EXPORT
    elif run.kind == "multitask_hierarchy":
        from src.classification.detail_multitask_data import ARCHIVE
        yield ARCHIVE / "lens_dual_tiny_dr01_hierarchy_1024.pt"
        yield ROOT / "results/classification/knowledge_distillation/lens_tiny/lens_tiny_5class_kd_f2/20261206T162657Z-519f1bca/best_val_ce_model.pt"
    elif run.kind == "ensemble":
        from src.classification.final_test_inventory import ENSEMBLE
        from src.classification.detail_multitask_data import LOCAL_RUN
        from src.classification.lesion_cache import LENS_PATH
        yield run.folder / "roster.csv"
        for name in ("logits.npz",) if run.folder == ENSEMBLE else ("global.npy", "detail.npy"):
            yield run.folder / name
        for info in run.members.values():
            path = ROOT / info["path"]
            if "lens_v4_tiny_5class_split/" in info["path"]:
                yield ROOT / LENS_PATH
                yield (ROOT / LENS_PATH).with_name("config.json")
                yield ROOT / f"results/classification/fine_tuning/lens_detail_dr01_finetune_1024/lens_detail_dr01_finetune_1024/{LOCAL_RUN}/best_pr_auc_model.pt"
            yield path.with_name("config.json")


def readiness(run, rows, digest, images):
    if run.reason:
        return run.blocker or "checkpoint_identity", run.reason
    if run.kind == "feature_probe":
        return "target_annotations_unavailable", "The clean EyePACS manifest has DR grades. This checkpoint requires lesion annotations."
    if run.kind == "legacy":
        return "evaluation_protocol_unavailable", "The archived training and validation patient roster cannot be verified for this checkpoint."
    if run.kind not in EXECUTABLE:
        return "evaluation_protocol_unavailable", "The archive does not establish a final image-to-score protocol."
    if not run.digest:
        return "checkpoint_identity", "Selected checkpoint identity is unverified"
    if run.kind not in ("ensemble", "old_fusion") and not run.native_digest:
        return "evaluation_protocol_unavailable", "Native patient split provenance is missing"
    try:
        for path in path_requirements(run):
            issue = dependency_status(path)
            if issue:
                return issue, f"Inference dependency has audit status {issue}: {relative(path)}"
        if run.kind == "standard":
            from src.classification.training import prepared_image_directory
            prepared_image_directory(training_config(run))
        if run.kind != "ensemble":
            development(run, rows, digest)
    except PermissionError as error:
        return "dependency_access_denied", str(error)
    except FileNotFoundError as error:
        return "dependency_absent", str(error)
    except (KeyError, OSError, TypeError, ValueError) as error:
        return "evaluation_protocol_unavailable", f"Saved preprocessing or native validation cannot be replayed: {error}"
    if not images.is_dir():
        return "dependency_absent", f"Original image directory is missing: {images}"
    return "", ""


def row_for(run, rows, digest, images):
    blocker, reason = readiness(run, rows, digest, images)
    t = run.training
    prep = t.get("preprocessing") or run.meta.get("preprocessing") or run.legacy.get("preprocessing")
    resolution = t.get("image_size") or t.get("size")
    local = t.get("lens_detail_size")
    if run.kind in ("joint", "multitask", "repool"):
        resolution, prep = 1024, prep or "crop_clahe_resize_1024_with_support"
    if run.kind in ("v4_image", "v4_frozen", "hard_hierarchy", "old_fusion", "multitask_hierarchy"):
        resolution = 512
        local = None if run.meta.get("variant") in ("flat_g", "factor_g") else (
            768 if run.experiment.endswith(("_hierarchy", "_fusion")) else 1024)
        prep = "crop_clahe_resize; local view includes field-of-view support mask" if local else "crop_clahe_resize"
    if run.kind in ("embedding_probe", "lesion_probe"):
        resolution = "512+1024" if run.kind == "lesion_probe" else 512
        prep = "crop_clahe_resize; original RGB letterbox for external segmentation" if run.kind == "lesion_probe" else "crop_clahe_resize"
    if run.kind == "ensemble":
        local, resolution = (1024 if any(member in run.members for member in ("D", "F")) else None), 512
        prep = run.meta.get("preprocessing") or "member-specific CLAHE and field-of-view mask"
    if local:
        resolution = f"{resolution}+{local}"
    target = rows.loc[rows.split.eq("test")]
    count = int((target.level < 2).sum()) if run.task == "dr0_vs_dr1" else (
        len(target) if run.task in ("five_class", "dr0_vs_dr1_dr4") else None)
    checkpoint_sha = sha256_file(run.path) if run.kind == "ensemble" and run.source else run.digest
    components = {key: member["sha256"] for key, member in run.members.items()}
    identity = key_digest([PROTOCOL, run.id, run.epoch, checkpoint_sha, components, digest, run.meta,
                           run.native_digest, run.metric, str(images)])
    return dict(record_id=run.id, row_role="final", experiment=run.experiment, model_name=run.architecture,
                architecture=run.architecture,
                training_method=run.legacy.get("training_variant") or (
                    "knowledge_distillation" if "kd" in run.experiment and "kd23" not in run.experiment
                    else t.get("training_mode") or run.meta.get("arm") or run.kind),
                run_id=run.run_id, dataset="clean_dataset", training_manifest_sha256=run.native_digest,
                test_manifest=relative(CLEAN_DATASET_MANIFEST), test_manifest_sha256=digest, sample_count=count,
                target=run.task, seed=t.get("random_seed", t.get("seed", run.meta.get("seed"))),
                checkpoint_epoch=run.epoch, best_history_epoch=run.best_history_epoch, selection_metric=run.metric, checkpoint_path=relative(run.path) if run.path else "",
                checkpoint_sha256=checkpoint_sha, component_sha256=json.dumps(components) if components else None,
                preprocessing=prep, normalization=IMAGENET if prep else None,
                input_resolution=resolution, status="unavailable", queue_state="blocked" if reason else "ready",
                test_history="validation_only" if run.history or run.kind in (
                    "ensemble", "hard_hierarchy", "multitask_hierarchy", "old_fusion", "continuation") else "unverified",
                config_source=run.source, history_source=run.history_source,
                blocker=blocker, reason=reason or "Awaiting GPU evaluation", fingerprint=identity)


def score_from_archive(record):
    scores = {}
    for key, value in record.items():
        name = key.removeprefix("test_")
        if "binary_" + name in BINARY_COLUMNS:
            name = "binary_" + name
        if name in (*BINARY_COLUMNS, *GRADE_COLUMNS, *TECH_COLUMNS):
            scores[name] = value
    for target, sources in {
        "ap01": ("test_pair_01_ap", "test_dr01_pr_auc"),
        "auc01": ("test_pair_01_auc", "test_dr01_roc_auc"),
        "ap23": ("test_pair_23_ap",), "auc23": ("test_pair_23_auc",),
    }.items():
        value = next((record[key] for key in sources if record.get(key)), None)
        if value is not None:
            scores[target] = value
    if all(scores.get(f"grade_{i}_pred_{j}") for i in range(5) for j in range(5)):
        scores = grade_aggregates(dict(scores)) | scores
    for prefix in ("binary_", "binary_tuned_"):
        if all(scores.get(f"{prefix}{key}") for key in ("tn", "fp", "fn", "tp")):
            tn, fp, fn, tp = [float(scores[f"{prefix}{key}"]) for key in ("tn", "fp", "fn", "tp")]
            if tn + fp + fn + tp:
                scores.setdefault(f"{prefix}accuracy", (tn + tp) / (tn + fp + fn + tp))
                scores.setdefault(f"{prefix}f2", 5 * tp / (5 * tp + 4 * fn + fp) if tp or fn or fp else 0)
    for key in ("test_loss", "test_5class_ce", "test_binary_bce"):
        if key in record:
            scores[key.removeprefix("test_")] = record[key]
    if scores.get("binary_tn") and scores.get("binary_tp"):
        scores.setdefault("binary_threshold", .5)
    return scores


def prior_test(run, row, artifacts, manifests):
    folders = artifacts.locations(run.folder)
    paths = [ROOT / name for name in sorted(artifacts.files)
             if Path(name).name.startswith("test_results") and name.endswith(".csv")
             and (ROOT / name).parent in folders]
    if test_file := run.legacy.get("test_file"):
        paths = list(dict.fromkeys([ROOT / test_file, *paths]))
    for path in paths:
        raw, source = artifacts.read(path)
        if not raw:
            continue
        try:
            record = next(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))), {})
            if record.get("run_id") not in (None, "", run.run_id):
                continue
            scores = score_from_archive(record)
            if not any(math.isfinite(float(scores.get(key) or "nan")) and 0 <= float(scores[key]) <= 1
                       for key in ("binary_roc_auc", "binary_pr_auc", "5class_macro_f1", "5class_accuracy")):
                continue
        except (UnicodeError, ValueError, TypeError, KeyError, csv.Error):
            continue
        digest = record.get("split_sha256")
        source_dataset = manifests.get(digest)
        dataset = source_dataset[0] if source_dataset else ("historical_versioned" if digest else "historical_unknown")
        manifest = source_dataset[1] if source_dataset else None
        sample_count = record.get("sample_count") or run.legacy.get("test_sample_count")
        if not sample_count and all(scores.get(f"binary_{key}") for key in ("tn", "fp", "fn", "tp")):
            sample_count = sum(int(float(scores[f"binary_{key}"])) for key in ("tn", "fp", "fn", "tp"))
        checkpoint_epoch = record.get("checkpoint_epoch") or run.legacy.get("checkpoint_epoch")
        filename = "best_model.pt" if path.name == "test_results.csv" else (
            path.stem.removeprefix("test_results_") + "_model.pt")
        checkpoint_path = path.with_name(filename)
        if digest and source_dataset is None and (data := run.meta.get("data")):
            manifest = data.get("source_split") if data.get("split_sha256") == digest else None
        checkpoint_digest = record.get("checkpoint_sha256") or (
            run.digest if run.path == checkpoint_path and str(run.epoch) == str(checkpoint_epoch) else None)
        row.update(scores, status="existing", queue_state="done", blocker="", test_history="archived_test",
                   result_source=source, dataset=dataset, test_manifest=manifest, test_manifest_sha256=digest,
                   sample_count=sample_count, checkpoint_epoch=checkpoint_epoch, best_history_epoch=None,
                   checkpoint_path=relative(checkpoint_path), checkpoint_sha256=checkpoint_digest,
                   selection_metric=run.meta.get("checkpoint_monitor") or run.legacy.get("selection_metric") or run.metric,
                   reason="Archived test accepted for the workbook",
                   fingerprint=key_digest([PROTOCOL, source, digest, checkpoint_digest]))
        return True
    if run.run_id in EXCEL_TESTED_RUNS:
        row.update(status="existing", queue_state="done", blocker="", test_history="workbook_confirmed",
                   result_source="Workbook confirmation", reason="Workbook test confirmed and local metrics file unavailable",
                   checkpoint_epoch=None, checkpoint_path=None, checkpoint_sha256=None, best_history_epoch=None,
                   sample_count=None, dataset=None, test_manifest=None, test_manifest_sha256=None, selection_metric=None)
        return True
    return False


def scope_exclusion(run):
    if run.kind not in EXECUTABLE:
        return "Outside the DR classifier evaluation scope"
    if not run.history:
        return "" if run.kind in {"ensemble", "old_fusion", "hard_hierarchy", "multitask_hierarchy", "continuation"} or run.reason else (
            "Training completion is undocumented")
    if len(run.history) <= 1:
        return "One-epoch technical run"
    last_epoch = int(run.history[-1]["epoch"])
    budget = run.training.get("num_epochs") or run.training.get("epochs")
    if budget and last_epoch >= budget:
        return ""
    last_path = run.folder / "last_checkpoint.pt"
    if dependency_status(last_path) == "":
        try:
            state = torch.load(last_path, weights_only=True, map_location="cpu", mmap=True)
            if state.get("checkpoint", {}).get("epoch") == last_epoch and state.get("stopped") is True:
                return ""
        except (OSError, RuntimeError, ValueError):
            pass
    if run.kind == "joint" and run.run_id == "20261213T171708Z-3e88747e" and last_epoch == 49:
        if (ROOT / "runs/lens_detail_joint/comparison_scratch" / run.run_id / "comparison.json").is_file():
            return ""
    if run.kind == "multitask" and (run.folder / "selection.json").is_file():
        return ""
    patience = run.training.get("early_stopping_patience")
    monitor = run.meta.get("checkpoint_monitor") or (DR01_AUC_MONITOR if run.kind == "detail" else None)
    if not patience or monitor not in CHECKPOINT_MONITORS:
        return f"Training stopped at epoch {last_epoch} without a verified terminal record"
    selected_monitors = run.meta.get("early_stopping_monitor", monitor)
    selected_monitors = [selected_monitors] if isinstance(selected_monitors, str) else selected_monitors
    delta_key = ("min_delta_roc_auc" if run.kind == "detail" else "min_delta_binary_bce" if monitor == BCE_MONITOR
                 else "min_delta_f2" if monitor in (F2_MONITOR, DR01_AUC_MONITOR) else "min_delta_macro_f1")
    delta = run.meta.get(delta_key, run.training.get(delta_key, .001))
    selectors = [CheckpointSelection(key, delta, patience, run.training.get("warmup_epochs", 0))
                 for key in selected_monitors]
    last_stage = None
    try:
        for record in run.history:
            stage = record.get("stage")
            if stage == "finetune" and stage != last_stage:
                selectors[0].reset_patience()
            for selector in selectors:
                selector.update(float(record[selector.monitor]), int(record["epoch"]))
            last_stage = stage
    except (ValueError, KeyError):
        return f"Training stopped at epoch {last_epoch} without a verified terminal record"
    if all(selector.stale_epochs >= patience for selector in selectors):
        return ""
    return f"Training stopped at epoch {last_epoch} before the configured budget or patience condition"


def protected_test_inputs(records):
    protected = set(EXCEL_TESTED_RUNS)
    for row in records:
        if row["status"] in ("existing", "evaluated"):
            if row.get("checkpoint_sha256"):
                protected.add(row["checkpoint_sha256"])
            if row["status"] == "existing" and row.get("checkpoint_path"):
                protected.add(Path(row["checkpoint_path"]).parent.as_posix())
    return protected


def audit(rows, digest, images):
    files = Artifacts()
    runs, excluded = discover(files)
    runs.extend(composites(files, digest))
    runs = {run.id: run for run in runs}
    older = load_previous()
    expected_hashes = archived_hashes(files)
    manifests = {sha256_file(path): (name, relative(path)) for name, path in DATASET_MANIFESTS.items()
                 if path.is_file()}
    result, outside_scope = [], {}
    for run in sorted(runs.values(), key=lambda run: run.id):
        if run.meta.get("stage"):
            outside_scope[run.id] = "Intermediate stage of the same training run"
            continue
        row = row_for(run, rows, digest, images)
        prior = prior_test(run, row, files, manifests)
        cached = older.get(run.id)
        if not prior:
            if cached and (cached["status"] == "evaluated" or cached["test_history"] == "archived_test"):
                row.update(cached)
            else:
                reason = scope_exclusion(run)
                if reason:
                    outside_scope[run.id] = reason
                    continue
                if (cached and cached["status"] == "failed" and row["queue_state"] == "ready"
                        and cached["fingerprint"] == row["fingerprint"]):
                    row.update(cached, queue_state="retry")
        identity = ("checkpoint_epoch", "checkpoint_sha256", "test_manifest_sha256", "result_source")
        if cached and all(
            (cached.get(key) if cached.get(key) not in (None, "", "N/A") else "") ==
            (str(row[key]) if row.get(key) not in (None, "", "N/A") else "")
            for key in identity
        ):
            for key in (*TRAIN_COLUMNS, *VAL_COLUMNS, *LOSS_COLUMNS, "loss", "5class_ce", "binary_bce"):
                if key in cached and row.get(key) in (None, "", "N/A"):
                    row[key] = cached[key]
        row["archived_checkpoint_sha256"] = expected_hashes.get(row["checkpoint_path"])
        result.append(row)

    from src.classification.final_test_ensemble import protected_member, read_member_cache
    clean_test = rows.loc[rows.split.eq("test")]
    protected = protected_test_inputs(result)
    for row in result:
        run = runs[row["record_id"]]
        if run.kind != "ensemble" or row["queue_state"] not in ("ready", "retry"):
            continue
        unavailable = [info for info in run.members.values() if protected_member(info, protected)
                       and read_member_cache(info["sha256"], clean_test, images, digest) is None]
        if unavailable:
            names = ", ".join(info.get("run_id") or Path(info["path"]).parent.name for info in unavailable)
            row.update(queue_state="blocked", status="unavailable", blocker="protected_predictions_unavailable",
                       reason=f"Individual test predictions are unavailable for already-tested member {names}")
    scoped = {name: sorted(file for file in files.live if file.startswith(name + "/")
                           and file.endswith((".pt", ".pth", ".ckpt")))
              for name in ("results/classification", "checkpoints", "runs")}
    manifest = (rows.groupby("split").agg(images=("image", "size"), patients=("patient_id", "nunique"))
                .to_dict(orient="index"))
    audit = dict(protocol=PROTOCOL, manifest=relative(CLEAN_DATASET_MANIFEST), sha256=digest, cohorts=manifest,
                 inaccessible=files.errors, excluded=excluded, outside_scope=outside_scope, model_artifacts=scoped,
                 candidate_checkpoints={run.id: run.inventory for run in runs.values() if run.inventory},
                 migrations=len(files.migrations), archive_entries=sorted(files.archive),
                 sources=["docs/classification/classification_experiments.csv", "docs/classification",
                          "docs/classification/result_migration/sha256.csv", "results/classification/path_migrations.json",
                          "docs/research/experiments.md", "configs", "results", "checkpoints", "runs"])
    current = {row["record_id"]: row for row in result if row["row_role"] == "final"}
    audit["previously_blocked"] = {
        record_id: {"previous_reason": old["reason"],
                    "current": {key: current.get(record_id, {}).get(key) for key in (
                        "queue_state", "blocker", "reason", "checkpoint_path", "checkpoint_epoch", "checkpoint_sha256")}}
        for record_id, old in older.items() if old["queue_state"] == "blocked"
    }
    audit["blockers"] = dict(Counter(row["blocker"] for row in current.values() if row["queue_state"] == "blocked"))
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    report = WORK / f"audit-{stamp}.json"
    atomic(report, lambda stream: json.dump(audit, stream, indent=2))
    result.extend(row for row in older.values() if row["row_role"] == "checkpoint")
    publish(result)
    print(f"Audit: {report}")
    return runs, result


def summarize(rows, new=0):
    final = [r for r in rows if r["row_role"] == "final"]
    status = Counter(r["status"] for r in final)
    queued = Counter(r["queue_state"] for r in final)
    print(f"Experiments: {len(final)} | existing results: {status['existing']}"
          f" | evaluated total: {status['evaluated']} | new this invocation: {new}"
          f" | ready/retry: {queued['ready'] + queued['retry']} | failed: {status['failed']}"
          f" | unavailable: {queued['blocked']}")
    blockers = Counter(row["blocker"] for row in final if row["queue_state"] == "blocked")
    if blockers:
        print("Unavailable by reason: " + " | ".join(f"{key}: {value}" for key, value in sorted(blockers.items())))
    print(f"CSV: {OUTPUT}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--images-dir", type=Path, default=(
        DATASET_ROOT / "train" if (DATASET_ROOT / "train").is_dir() else ROOT.parent / "dataset/original/train"))
    parser.add_argument("--workers", type=int, default=2, choices=range(5))
    parser.add_argument("--experiment", help="Run only rows whose record ID contains this string")
    args = parser.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    with FileLock(WORK / "queue.lock", timeout=0):
        rows, digest = read_dataset("clean_dataset")
        clean_dir = args.images_dir.resolve()
        runs, records = audit(rows, digest, clean_dir)
        if args.audit_only:
            summarize(records)
            return
        protected = protected_test_inputs(records)
        todo = [row for row in records if row["row_role"] == "final" and row["queue_state"] in ("ready", "retry")
                and row["status"] not in ("existing", "evaluated") and row["run_id"] not in EXCEL_TESTED_RUNS
                and (args.experiment is None or args.experiment in row["record_id"])]
        todo.sort(key=lambda row: runs[row["record_id"]].kind == "ensemble")
        member_digests = {info["sha256"] for row in todo for info in runs[row["record_id"]].members.values()}
        if todo and not torch.cuda.is_available():
            summarize(records)
            raise SystemExit("CUDA is unavailable; the audit and resumable CSV were published.")
        successes = 0
        for row in todo:
            run = runs[row["record_id"]]
            print(f"Evaluating {run.id}, epoch {run.epoch}", flush=True)
            try:
                if run.kind == "ensemble":
                    from src.classification.final_test_ensemble import evaluate_ensemble
                    scores, source = evaluate_ensemble(run, rows, digest, clean_dir, args.workers, protected)
                else:
                    scores = replay(run, rows, digest, clean_dir, args.workers,
                                    save_for_ensemble=run.digest in member_digests)
                    source = f"{PROTOCOL}:{relative(run.path)}"
                row.update(scores, status="evaluated", queue_state="done", result_source=source, reason="",
                           test_loss_source=source)
                successes += 1
            except Exception as error:
                row.update(status="failed", queue_state="retry", reason=f"{type(error).__name__}: {error}")
                log = WORK / "errors" / (key_digest(run.id)[:20] + ".txt")
                atomic(log, lambda stream: stream.write(traceback.format_exc()))
                row["result_source"] = relative(log)
                print(f"Failed {run.id}: {error}", flush=True)
            finally:
                publish(records)
            torch.cuda.empty_cache()
        summarize(records, successes)


if __name__ == "__main__":
    main()

