"""Recover missing final-test CSV values from pinned artifacts. GPU replay is opt-in."""

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re

from filelock import FileLock
import numpy as np
import pandas as pd
from scipy.special import logit, softmax
import torch

from src.classification.evaluation import read_dataset, sha256_file
from src.classification.final_test_ensemble import apply_rule, validation_inputs
from src.classification.final_test_evaluation import (
    COLUMNS, LOSS_COLUMNS, PROTOCOL, TRAIN_COLUMNS, VAL_COLUMNS, path_requirements, publish,
)
from src.classification.final_test_inventory import (
    OUTPUT, REGISTRY, ROOT, WORK, Artifacts, Run, checkpoint, detect, key_digest, relative,
)
from src.classification.final_test_replay import (
    BINARY_COLUMNS, GRADE_COLUMNS, TECH_COLUMNS, endpoint_loss, grade_aggregates, grading_report,
    binary_report, grade_probability, infer, native_model, precision,
)
from src.eyepacs_paths import DATASET_ROOT


NA = "N/A"
TEST_LOSSES = ("loss", "5class_ce", "binary_bce")
COMPOSITES = {"ensemble", "old_fusion", "hard_hierarchy", "multitask_hierarchy"}
REPORT = ROOT / "docs/classification/final_test_completeness.csv"
PENDING = ROOT / "docs/classification/final_test_loss_pending.csv"
BASELINE = WORK / "final_test_results_before_backfill.csv"
TRAIN_LINE = re.compile(r"^Training:.*?\b(\d+)/(\d+) \[([\d:]+)<00:00,", re.MULTILINE)


def present(value):
    return value not in (None, "", NA, "NaN", "nan")


def fill(row, values):
    for key, value in values.items():
        if not present(row.get(key)) and present(value):
            row[key] = str(value)


def first(values, *keys):
    return next((values[key] for key in keys if present(values.get(key))), None)


def source_path(ref):
    return ROOT / ref.split(":", 1)[-1]


def read_at(files, path):
    for candidate in files.locations(path):
        raw, ref = files.read(candidate)
        if ref:
            return raw, ref
    return b"", ""


def pinned_run(row, files, legacy):
    """Resolve the published identity without running checkpoint selection."""
    experiment, run_id = row["experiment"], row["run_id"]
    kind = row["training_method"]
    path = source_path(row["checkpoint_path"])
    folder = path.parent
    if folder.name in {"epochs", "snapshots", "checkpoints"}:
        folder = folder.parent
    if experiment in {"lens_v2_tiny_5class_ce_control", "lens_v2_tiny_5class_multi_teacher_kd"}:
        folder = ROOT / "runs/lens-multi-teacher" / run_id
    config = source_path(row["config_source"]) if present(row["config_source"]) else folder / "config.json"
    history = source_path(row["history_source"]) if present(row["history_source"]) else folder / "history.csv"
    if kind in COMPOSITES:
        raw, ref = read_at(files, config) if config.suffix == ".json" else (b"", "")
        meta = json.loads(raw) if raw else {}
        meta = {"deployment": meta["deployment"], "split_sha256": row["training_manifest_sha256"]} if (
            kind == "multitask_hierarchy"
        ) else meta
        return Run(folder, experiment, run_id, meta, [], ref, kind=kind, task=row["target"],
                   metric=row["selection_metric"], path=path, digest=row["checkpoint_sha256"],
                   epoch=int(row["checkpoint_epoch"]) if present(row["checkpoint_epoch"]) else None)

    raw, config_ref = read_at(files, config if config.suffix == ".json" else folder / "config.json")
    meta = json.loads(raw) if raw else {}
    training = meta.get("training") or meta.get("config") or {}
    raw, history_ref = read_at(files, history)
    history_rows = list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))
    legacy_match = (row["status"] == "existing" and legacy.get("run_path") == relative(history.parent)
                    and legacy.get("history_file") == relative(history) and history.parent.name == "legacy"
                    and legacy.get("test_file") == relative(source_path(row["result_source"]))
                    and legacy.get("checkpoint_epoch") == row["checkpoint_epoch"])
    if (meta.get("experiment", experiment) != experiment or meta.get("run_id", run_id) != run_id
            or training.get("model_name", row["architecture"]) != row["architecture"]
            or (not meta.get("run_id") and history.parent.name != run_id and not legacy_match)
            or (not meta.get("experiment") and experiment not in history.parts)):
        raise ValueError("Config or history belongs to a different experiment, run ID or architecture")
    epoch = int(row["checkpoint_epoch"]) if present(row["checkpoint_epoch"]) else None
    run = Run(folder, experiment, run_id, meta, history_rows, config_ref, training,
              path=path, digest=row["checkpoint_sha256"], epoch=epoch, history_source=history_ref, legacy=legacy,
              best_history_epoch=int(row["best_history_epoch"]) if present(row["best_history_epoch"]) else None)
    detect(run)
    run.task, run.metric = row["target"], row["selection_metric"]
    if present(row["training_manifest_sha256"]) and run.native_digest and run.native_digest != row["training_manifest_sha256"]:
        raise ValueError("The training split in the config differs from the published row")
    return run


def validation_values(history, five):
    out = {}
    for name in (*BINARY_COLUMNS, *GRADE_COLUMNS, "5class_ce", "binary_bce"):
        key = "val_" + name
        aliases = {
            "ap01": ("val_pair_01_ap", "val_dr01_pr_auc"), "auc01": ("val_pair_01_auc", "val_dr01_roc_auc"),
            "ap23": ("val_pair_23_ap",), "auc23": ("val_pair_23_auc",),
            "binary_bce": ("val_unweighted_bce",),
        }.get(name, ())
        if name.startswith("binary_") and not name.startswith("binary_tuned_"):
            stem = name.removeprefix("binary_")
            aliases += ("val_binary_fixed_" + stem, "val_" + stem)
            if not five and stem in {"roc_auc", "pr_auc"}:
                aliases += ("val_dr01_" + stem,)
        if (value := first(history, key, *aliases)) is not None:
            out[name] = value
    for prefix in ("binary_", "binary_tuned_"):
        counts = [out.get(prefix + metric) for metric in ("tn", "fp", "fn", "tp")]
        if all(map(present, counts)):
            tn, fp, fn, tp = map(float, counts)
            if tn + fp + fn + tp:
                out.setdefault(prefix + "accuracy", (tn + tp) / (tn + fp + fn + tp))
                out.setdefault(prefix + "f2", 5 * tp / (5 * tp + 4 * fn + fp) if tp or fn or fp else 0)
                if prefix == "binary_":
                    out.setdefault(prefix + "threshold", .5)
    if five and all(f"grade_{i}_pred_{j}" in out for i in range(5) for j in range(5)):
        # Preserve metrics already logged at this epoch.
        out = grade_aggregates(dict(out)) | out
    if five and "5class_accuracy" in out:
        # With all five labels included, support-weighted recall equals accuracy.
        out.setdefault("5class_weighted_recall", out["5class_accuracy"])
    if not five:
        out = {key: value for key, value in out.items() if key.startswith("binary_")}
    return {"val_" + key: value for key, value in out.items()}


def timing(row, entries, epoch, epochs):
    if not epochs:
        return {}
    matching = [r for r in entries if r["run_id"] == row["run_id"] and r["experiment"] == row["experiment"]
                and r["status"] == "completed" and r["exit_code"] == 0]
    if len(matching) != 1:
        return {}
    log = ROOT / "runs/classifier-queue" / Path(matching[0]["stderr"]).name
    out = {"training_run_wall_seconds": matching[0]["duration_seconds"],
           "training_time_source": "runs/classifier-queue/status.jsonl"}
    if log.is_file():
        bars = log.read_text(encoding="utf-8-sig").split("Training:   0%")
        matches = []
        for bar in bars:
            final = [elapsed for step, total, elapsed in TRAIN_LINE.findall(bar) if step == total]
            if final:
                matches.append(final[-1])
        if len(matches) == epochs:
            seconds = [sum(int(v) * 60**i for i, v in enumerate(reversed(t.split(":")))) for t in matches]
            out.update(training_epoch_seconds=seconds[epoch - 1], training_seconds_through_checkpoint=sum(seconds[:epoch]),
                       training_time_source=out["training_time_source"] + "; " + relative(log))
    return out


def tensorboard_epoch(files, run):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    tags = {"Loss/train": "train_loss", "Loss/val": "val_loss", "Loss/train_eval": "train_eval_loss",
            "Train/learning_rate": "learning_rate", "Train/trainable_parameters": "trainable_parameters"}
    anchors = ("Loss/train", "Loss/val", "train_total_loss", "train_loss", "train_5class_ce",
               "train_dr01_bce", "val_5class_ce")
    history = {int(entry["epoch"]): entry for entry in run.history}
    folder = source_path(run.history_source).parent
    candidates = []
    for location in files.locations(folder):
        for path in sorted((location / "tensorboard").glob("events.out.tfevents.*")):
            events = EventAccumulator(str(path), size_guidance={"scalars": 0}).Reload()
            available = events.Tags()["scalars"]
            series = {tag: {event.step: event for event in events.Scalars(tag)} for tag in available}
            agreeing = []
            for tag in anchors:
                for step in (run.epoch, run.epoch - 1):
                    event = series.get(tag, {}).get(step)
                    reference = history.get(step, {}).get(tags.get(tag, tag))
                    if event and present(reference) and math.isclose(event.value, float(reference), rel_tol=1e-6, abs_tol=1e-8):
                        agreeing.append((tag, step))
            if len(agreeing) < 2 or not any(step == run.epoch for _, step in agreeing):
                continue
            values = {}
            for tag, key in tags.items():
                item = series.get(tag, {}).get(run.epoch)
                if item and key in {"learning_rate", "train_eval_loss", "trainable_parameters"}:
                    if key == "trainable_parameters":
                        if item.value <= 2**24:
                            values["trainable_parameters_at_checkpoint"] = int(item.value)
                    else:
                        values[key] = item.value
            for tag in anchors:
                if {(tag, run.epoch), (tag, run.epoch - 1)} <= set(agreeing):
                    interval = series[tag][run.epoch].wall_time - series[tag][run.epoch - 1].wall_time
                    if interval > 0:
                        values.update(epoch_record_interval_seconds=round(interval, 3),
                                      epoch_record_time_source=relative(path))
                        break
            if values:
                candidates.append(values)
    return candidates[0] if len(candidates) == 1 else {}


def training_values(run, row, queue, files):
    history = [entry for entry in run.history if entry.get("epoch") == str(run.epoch)]
    if len(history) != 1:
        return {}
    saved = history[0]
    cfg, five = run.training, run.task == "five_class"
    values = {key: saved[key] for key in (*TRAIN_COLUMNS, *VAL_COLUMNS) if key in saved}
    val = validation_values(saved, five)
    if row["status"] == "evaluated" and present(row.get("binary_tuned_threshold")):
        val.setdefault("val_binary_tuned_threshold", row["binary_tuned_threshold"])
    train_loss = first(saved, "train_total_loss", "train_loss", "train_5class_ce")
    train_def = None
    if run.kind == "joint":
        train_def = ("eyepacs_classification_with_separate_localization_gradient"
                     if present(saved.get("train_localization_loss")) else "eyepacs_classification")
    elif run.kind == "repool":
        train_def = "eyepacs_ce_with_adjacent_pair_terms"
    elif present(saved.get("train_severity_weighted_bce")):
        train_def = "weighted_dr01_and_severity_bce"
    elif present(saved.get("train_weighted_bce")):
        train_def = "weighted_binary_bce"
    elif first(saved, "train_kd_loss", "train_ordinal_loss", "train_local_ce_loss", "train_global_drift") is not None:
        train_def = "ce_with_logged_auxiliary_components"
    elif run.meta.get("teacher"):
        train_def = "ce_with_kd"
    elif run.meta.get("loss") == "LENSGradeLoss":
        train_def = "ce_with_ordinal_or_adjacent_pair_terms"
    elif present(saved.get("train_dr01_bce")):
        train_loss, train_def = saved["train_dr01_bce"], "specialist_weighted_dr01_bce"
    elif five and train_loss is not None:
        train_def = "unweighted_5class_ce"
    elif train_loss is not None:
        train_def = "unweighted_binary_bce"
    if not five:
        values["train_binary_bce"] = first(saved, "train_unweighted_bce", "train_dr01_bce")
        if train_def == "unweighted_binary_bce":
            values["train_binary_bce"] = train_loss
            val.setdefault("val_binary_bce", saved.get("val_loss"))
    val_loss = first(saved, "val_loss", "val_classification_loss")
    endpoint = "unweighted_5class_ce" if five else "unweighted_binary_bce"
    val_def = endpoint
    if val_loss is None:
        val_loss = val.get("val_5class_ce" if five else "val_binary_bce")
    if five and present(saved.get("val_classification_loss")):
        val_def = "eyepacs_ce_with_adjacent_pair_terms"
    if present(saved.get("val_severity_unweighted_bce")):
        weight = run.meta["severity_weight"]
        val_loss = float(val["val_binary_bce"]) + weight * float(saved["val_severity_unweighted_bce"])
        val_def = "unweighted_dr01_and_severity_bce"
        values["val_weighted_total_loss"] = float(saved["val_weighted_bce"]) + weight * float(saved["val_severity_weighted_bce"])
    epochs = [int(entry["epoch"]) for entry in run.history]
    completed = max(epochs)
    batch = first(saved, "batch_size") or first(cfg, "batch_size", "batch")
    effective = first(cfg, "effective_batch_size", "effective")
    if run.kind == "v4_image":
        effective = int(batch) * cfg["accumulation"]
    elif run.kind in {"repool", "lesion_probe", "embedding_probe", "v4_frozen"}:
        effective = batch
    registry_match = run.legacy.get("checkpoint_epoch") == str(run.epoch)
    times = timing(row, queue, run.epoch, completed)
    if run.run_id == "20261213T011633Z-511d2c40" and run.kind == "repool":
        times = {"training_run_wall_seconds": 9.1 if run.meta["arm"] == "detail" else 8.8,
                 "training_time_source": "docs/classification/lens_detail_repool.md#artifacts-and-reproduction"}
    tensorboard = tensorboard_epoch(files, run)
    values.update(train_loss=train_loss, train_loss_definition=train_def,
                  val_loss=val_loss, val_loss_definition=val_def if present(val_loss) else None,
                  checkpoint_metrics_source=run.history_source,
                  val_manifest_sha256=row["training_manifest_sha256"], val_protocol="native_checkpoint_epoch",
                  batch_size=batch, effective_batch_size=effective,
                  learning_rate=first(saved, "learning_rate", "lr_dr01") or (
                      first(cfg, "learning_rate", "lr") if run.kind in {"repool", "lesion_probe", "embedding_probe"} else None),
                  configured_learning_rate=first(cfg, "learning_rate", "lr", "head_lr"),
                  trainable_parameters_at_checkpoint=first(saved, "trainable_parameters") or (
                      run.legacy.get("parameters_trainable_at_checkpoint") if registry_match else None),
                  parameters=run.legacy.get("parameters_total") if registry_match else None,
                  input_resolution=first(cfg, "image_size", "size") or (
                      512 if registry_match and run.architecture == "dinov3_vits16_linear_probe" else None),
                  epochs_completed=completed,
                  **times)
    values = tensorboard | {key: value for key, value in values.items() if present(value)}
    return values | val


def cached_logits(digest, test, manifest, images):
    outputs = []
    for path in sorted((WORK / "members").glob("*.npz")):
        with np.load(path, allow_pickle=False) as cache:
            if (cache["checkpoint_sha256"].item() != digest or cache["manifest_sha256"].item() != manifest
                    or not np.array_equal(cache["images"], test.image.to_numpy(dtype=str))):
                continue
            z = cache["logits"]
            if z.shape != (len(test), 5) or not np.isfinite(z).all():
                continue
            expected = key_digest([PROTOCOL, digest, str(images), manifest])
            outputs.append((z, path, path.stem == expected))
    preferred = [output for output in outputs if output[2]] or outputs
    if not preferred:
        return None, None
    z, path, _ = preferred[0]
    if any(not np.array_equal(z, other) for other, _, _ in preferred):
        raise ValueError("Multiple distinct cache entries match the checkpoint and test roster")
    return torch.from_numpy(z), relative(path)


def ensemble_values(row, run, validation, test, manifest, images):
    """Recover the deployed outputs with the frozen fit receipt and ordered member caches."""
    path = source_path(row["result_source"])
    receipt = json.loads(path.read_bytes())
    members, method, params = receipt["sources"], receipt["method"], receipt["fit"]
    if (receipt["protocol"] != PROTOCOL or receipt["split_sha256"] != manifest
            or receipt["validation_only"] is not True or key_digest(receipt) != path.stem
            or sha256_file(run.path) != run.digest or method != run.experiment.rsplit("_", 1)[-1]
            or {k: v["sha256"] for k, v in members.items()} != json.loads(row["component_sha256"])):
        raise ValueError("Ensemble fit receipt differs from the published rule, manifest or checkpoint hashes")
    calibrated = dict(receipt["validation_thresholds"])
    calibrated["pair"] = {int(k): v for k, v in calibrated["pair"].items()}
    inputs = validation_inputs(run, validation)
    p = apply_rule(np.stack([inputs[key] for key in members], axis=1), method, params)
    val = grading_report(torch.from_numpy(np.log(p)), validation.level.to_numpy(), calibrated)
    values = {"val_" + k: v for k, v in val.items() if "val_" + k in VAL_COLUMNS}
    values.update(val_loss=val["loss"], val_loss_definition=val["test_loss_definition"],
                  val_manifest_sha256=manifest, val_protocol="frozen_rule_full_validation",
                  checkpoint_metrics_source=relative(path))
    logits, sources = [], []
    for member in members.values():
        z, source = cached_logits(member["sha256"], test, manifest, images)
        if z is None:
            return values
        logits.append(softmax(z.numpy().astype(np.float64), axis=1))
        sources.append(source)
    p = apply_rule(np.stack(logits, axis=1), method, params)
    report = grading_report(torch.from_numpy(np.log(p)), test.level.to_numpy(), calibrated)
    for key in ("binary_roc_auc", "binary_pr_auc", "binary_tuned_f2", "5class_accuracy", "5class_macro_f1"):
        if not math.isclose(float(row[key]), report[key], rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f"Cached ensemble predictions differ from the published {key}")
    return values | {key: report[key] for key in (*TEST_LOSSES, "test_loss_definition")} | {
        "test_loss_source": "; ".join([relative(path), *sources]),
    }


def pending_losses(row):
    columns = TEST_LOSSES if row["target"] == "five_class" else ("loss", "binary_bce")
    return [key for key in columns if not present(row.get(key))]


def verify_pinned_checkpoint(run, row):
    if sha256_file(run.path) != run.digest:
        raise ValueError("Checkpoint SHA-256 differs from the evaluated row")
    saved = checkpoint(run.path)
    if run.kind not in COMPOSITES and (
        saved.get("epoch") != run.epoch or saved.get("experiment", run.experiment) != run.experiment
        or saved.get("run_id", run.run_id) != run.run_id
        or ("model_name" in run.training and saved.get("model_name", row["architecture"]) != row["architecture"])
    ):
        raise ValueError("Checkpoint epoch, run ID, architecture or experiment differs")
    if saved.get("split_sha256", row["training_manifest_sha256"]) != row["training_manifest_sha256"]:
        raise ValueError("Checkpoint training manifest differs from the evaluated row")
    return saved


def replay_losses(run, test, images, workers):
    """The original test forward path. No validation inference, fitting or benchmarks."""
    device, dtype = torch.device("cuda"), precision(run)
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("The archived run requires native BF16")
    torch.backends.cudnn.benchmark = bool(run.meta.get("cudnn_benchmark", False))
    model = native_model(run, device)
    z, y, _, _ = infer(run, model, test, "test", images, workers, device, dtype, continuous_only=True)
    return endpoint_loss(z, y, run.task == "five_class") | {
        "test_loss_source": f"{PROTOCOL}:test-only:{relative(run.path)}",
    }


def aligned_predictions(path, validation, *, required=None):
    table = pd.read_csv(path, dtype={"image": str, "patient_id": str}, float_precision="round_trip").set_index("image")
    expected = set(validation.image)
    stored = set(table.index)
    if not table.index.is_unique or not (expected if required is None else set(required)) <= stored <= expected:
        raise ValueError(f"Validation roster mismatch in {relative(path)}")
    table = table.reindex(validation.image)
    if "grade" in table and not np.array_equal(table.grade, validation.level):
        raise ValueError(f"Validation grade mismatch in {relative(path)}")
    if "patient_id" in table and not np.array_equal(table.patient_id, validation.patient_id):
        raise ValueError(f"Validation patient mismatch in {relative(path)}")
    return table


def composite_validation(run, row, validation, manifest):
    from src.classification.detail_multitask_data import ARCHIVE, FUSION, GLOBAL_SHA
    from src.classification.detail_multitask_eval import decisions, hierarchy_log_probabilities

    if row["training_manifest_sha256"] != manifest or sha256_file(run.path) != run.digest:
        raise ValueError("Composite checkpoint or split identity mismatch")
    saved = checkpoint(run.path)
    path = FUSION / "validation_logits.csv"
    archive = aligned_predictions(path, validation)
    z = archive[[f"z{i}" for i in range(5)]].to_numpy()
    inventory = json.loads((FUSION / "source_models.json").read_bytes())
    if inventory["split_sha256"] != manifest:
        raise ValueError("Archived validation logits belong to a different split")
    sources = inventory["models"]
    global_source = saved.get("sources", {}).get("global", {"sha256": GLOBAL_SHA})
    if global_source["sha256"] != sources["global"]["sha256"]:
        raise ValueError("Archived global validation logits belong to a different checkpoint")
    sources_used = [relative(path)]
    if run.kind == "old_fusion":
        local_key = next(k for k in saved["sources"] if k != "global")
        if saved["sources"][local_key]["sha256"] != sources[local_key]["sha256"]:
            raise ValueError("Archived specialist validation logits belong to a different checkpoint")
        mask = validation.level.to_numpy() < 2
        a, b, bias = saved["coefficients"]
        fused = torch.from_numpy((a * (z[:, 1] - z[:, 0]) + b * archive[f"{local_key}_logit"].to_numpy() + bias)[mask])
        labels = validation.level.to_numpy()[mask]
        scores = binary_report(labels > 0, fused.sigmoid().numpy(), float(row["binary_tuned_threshold"]))
        scores.update(endpoint_loss(fused, labels, False))
    else:
        y = validation.level.to_numpy()
        if run.kind == "multitask_hierarchy":
            if saved["epoch"] != run.epoch or saved["split_sha256"] != manifest:
                raise ValueError("Multitask checkpoint or split identity mismatch")
            heads_path = run.path.with_name(run.path.stem + "_validation.csv.gz")
            heads = aligned_predictions(heads_path, validation)
            pair, severity = heads.dr01_logit.to_numpy(), heads.severity_logit.to_numpy()
            policy = run.meta["deployment"]
            outcome, _ = decisions(z, heads.p_dr1.to_numpy(), heads.p_severity.to_numpy(),
                                   (policy["dr01_threshold"], policy["severity_threshold"]))
            sources_used.append(relative(heads_path))
        else:
            local_key = next(k for k in saved["sources"] if k != "global")
            severity = None
            if run.experiment.endswith("_1024"):
                inventory = json.loads((ARCHIVE / "source_models.json").read_bytes())
                if (inventory["split_hash"] != manifest
                        or saved["sources"][local_key]["sha256"] not in
                        {rec["sha256"] for rec in inventory["specialists"][local_key]}):
                    raise ValueError("Archived 1024 specialist predictions belong to a different checkpoint")
                detail_path = ARCHIVE / "val_detail.csv.gz"
                q = aligned_predictions(detail_path, validation, required=validation.image[z.argmax(1) < 2])[
                    f"{local_key}_probability"].to_numpy()
                pair = logit(q)
                sources_used.append(relative(detail_path))
            else:
                if saved["sources"][local_key]["sha256"] != sources[local_key]["sha256"]:
                    raise ValueError("Archived 768 specialist logits belong to a different checkpoint")
                pair = archive[f"{local_key}_logit"].to_numpy()
                q = archive[f"{local_key}_probability"].to_numpy()
            g = z.argmax(1)
            outcome = np.where(g < 2, q >= saved["threshold"], g)
        operating = {
            "binary": float(row["binary_tuned_threshold"]),
            "pair": {s: float(row[f"dr01_threshold_at_specificity_{s}"]) for s in (90, 95)},
        }
        scores = grading_report(torch.from_numpy(hierarchy_log_probabilities(z, pair, severity)), y, operating, outcome)
    return {f"val_{k}": v for k, v in scores.items() if f"val_{k}" in VAL_COLUMNS} | {
        "val_loss_definition": scores["test_loss_definition"], "val_manifest_sha256": manifest,
        "val_protocol": "frozen_deployment_rule_on_archived_validation",
        "checkpoint_metrics_source": "; ".join(sources_used),
    }


def archived_losses(row):
    if row["target"] == "five_class":
        loss = first(row, "5class_ce")
        definition, values = "unweighted_5class_ce", {"loss": loss}
    else:
        loss = first(row, "loss")
        definition, values = "unweighted_binary_bce", {"binary_bce": loss}
    if loss is not None:
        return values | {"test_loss_definition": definition, "test_loss_source": row["result_source"]}
    return {}


def missing_reason(row, key, kind, issue):
    five = row["target"] == "five_class"
    composite = kind in COMPOSITES
    grade_field = key.removeprefix("val_") in (*GRADE_COLUMNS, "5class_ce") or key == "train_5class_ce"
    if not five and grade_field:
        return NA
    if composite and (key in TRAIN_COLUMNS or key == "checkpoint_epoch" or key == "best_history_epoch"):
        return NA
    if key == "train_5class_ce" and "specialist" in row["experiment"]:
        return NA
    if key in {"component_sha256"} and kind != "ensemble":
        return NA
    if key in {"blocker", "reason"} and row["status"] in {"evaluated", "existing"}:
        return NA
    if key in {"train_kd_loss", "train_ordinal_loss", "train_local_ce_loss", "train_localization_loss",
               "train_weighted_localization", "val_localization_loss", "train_global_drift", "train_detail_drift",
               "train_severity_bce", "train_severity_weighted_bce", "val_severity_unweighted_bce",
               "val_severity_weighted_bce", "val_weighted_total_loss", "train_dr01_weighted_bce",
               "train_weighted_bce", "val_weighted_bce", "train_classification_loss", "val_classification_loss",
               "train_dr01_bce"}:
        experiment = row["experiment"]
        relevant = {
            "train_kd_loss": "kd" in experiment and "frozen" not in experiment,
            "train_ordinal_loss": "ordinal" in experiment,
            "train_local_ce_loss": experiment == "lens_dual_tiny_5class_f2",
            "train_localization_loss": kind == "joint" and "multitask" in experiment,
            "train_weighted_localization": kind == "joint" and "multitask" in experiment,
            "val_localization_loss": kind == "joint" and "multitask" in experiment,
            "train_global_drift": kind == "v4_image" and "full" not in experiment,
            "train_detail_drift": kind == "v4_image" and "full" not in experiment,
            "train_severity_bce": kind == "multitask",
            "train_severity_weighted_bce": kind == "multitask",
            "val_severity_unweighted_bce": kind == "multitask",
            "val_severity_weighted_bce": kind == "multitask",
            "val_weighted_total_loss": kind == "multitask",
            "train_dr01_weighted_bce": kind == "multitask",
            "train_weighted_bce": kind in {"detail", "multitask"},
            "val_weighted_bce": kind in {"detail", "multitask"},
            "train_classification_loss": kind == "joint",
            "val_classification_loss": kind == "joint",
            "train_dr01_bce": kind == "multitask" or "specialist" in experiment,
        }
        if not relevant[key]:
            return NA
    if composite and key in {"val_weighted_bce", "val_classification_loss", "val_localization_loss",
                              "val_weighted_total_loss", "val_severity_unweighted_bce", "val_severity_weighted_bce"}:
        return NA
    if key in TEST_LOSSES or key in LOSS_COLUMNS:
        if row["status"] == "unavailable":
            return row["blocker"]
        if row["status"] == "evaluated":
            return issue or "test_logits_not_retained"
        return "loss_missing_from_archived_test"
    if key in (*BINARY_COLUMNS, *GRADE_COLUMNS, *TECH_COLUMNS):
        if row["status"] == "unavailable":
            return row["blocker"]
        if key in TECH_COLUMNS:
            return "joint_benchmark_unavailable" if "joint benchmark unavailable" in row["benchmark_note"] else "benchmark_field_not_archived"
        return "metric_missing_from_archived_test"
    if key in TRAIN_COLUMNS or key in VAL_COLUMNS:
        if key.startswith(("training_", "epoch_record_")):
            return "training_duration_not_logged"
        if issue and not present(row.get("checkpoint_metrics_source")):
            return issue
        if row["status"] == "unavailable":
            return "deployed_validation_receipt_unavailable"
        return "field_not_logged_at_checkpoint_epoch"
    return "provenance_field_not_archived"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--infer-missing", action="store_true", help="Run test-only forwards for evaluated rows with missing losses")
    parser.add_argument("--images-dir", type=Path, default=(
        DATASET_ROOT / "train" if (DATASET_ROOT / "train").is_dir() else ROOT.parent / "dataset/original/train"))
    parser.add_argument("--workers", type=int, default=2, choices=range(5))
    args = parser.parse_args()
    images = args.images_dir.resolve()
    if args.infer_missing and (not torch.cuda.is_available() or not images.is_dir()):
        raise SystemExit("Test-only replay requires CUDA and the original EyePACS JPEG directory.")
    with FileLock(WORK / "queue.lock", timeout=0):
        with OUTPUT.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            columns = list(dict.fromkeys([*reader.fieldnames, *COLUMNS]))
            rows = list(reader)
        original = {row["record_id"]: dict(row) for row in rows}
        if len(original) != len(rows):
            raise ValueError("Duplicate record IDs in the source CSV")
        if BASELINE.is_file():
            with BASELINE.open(encoding="utf-8-sig", newline="") as stream:
                baseline = {record["record_id"]: record for record in csv.DictReader(stream)}
            for record_id, row in original.items():
                prior = baseline.get(record_id)
                if prior and all(row.get(key) == prior.get(key) for key in ("fingerprint", "checkpoint_sha256")):
                    original[record_id] = prior
        with REGISTRY.open(encoding="utf-8-sig", newline="") as stream:
            registry = {(r["experiment"], r["run_id"], r["architecture"]): r for r in csv.DictReader(stream)}
        files = Artifacts()
        clean, manifest = read_dataset("clean_dataset")
        validation = clean.loc[clean.split.eq("val")].reset_index(drop=True)
        test = clean.loc[clean.split.eq("test")].reset_index(drop=True)
        queue = [json.loads(line) for line in (ROOT / "runs/classifier-queue/status.jsonl").read_text(
            encoding="utf-8-sig").splitlines() if line.strip()]
        counts = {"all": Counter(), "evaluated": Counter()}
        reasons = {"all": Counter(), "evaluated": Counter()}
        pending = []
        failures = []
        for row in rows:
            issue = ""
            run = subset = None
            checkpoint_check = ""
            kind = row["training_method"]
            if row["status"] == "existing":
                fill(row, archived_losses(row))
                if row["target"] == "five_class":
                    fill(row, {"5class_weighted_recall": row.get("5class_accuracy")})
            try:
                legacy = registry.get((row["experiment"], row["run_id"], row["architecture"]), {})
                run = pinned_run(row, files, legacy)
                kind = run.kind
                if row["status"] == "evaluated":
                    target = test if run.task != "dr0_vs_dr1" else test.loc[test.level < 2].reset_index(drop=True)
                    if row["test_manifest_sha256"] != manifest or int(row["sample_count"]) != len(target):
                        raise ValueError("Published test manifest or eye count differs")
                    subset = target
                    if kind != "ensemble":
                        saved = verify_pinned_checkpoint(run, row)
                        checkpoint_check = "sha256_verified"
                        if kind not in COMPOSITES and not row.get("learning_rate") and run.training.get("use_scheduler") is False:
                            groups = saved.get("optimizer_state_dict", {}).get("param_groups", ())
                            if groups:
                                fill(row, {"learning_rate": groups[0]["lr"]})
                        del saved
                if kind not in COMPOSITES:
                    fill(row, training_values(run, row, queue, files))
                    if not present(row.get("checkpoint_metrics_source")):
                        issue = "matching_checkpoint_epoch_history_unavailable"
                if row["status"] == "evaluated" and kind == "ensemble":
                    fill(row, ensemble_values(row, run, validation, test, manifest, images))
                elif row["status"] == "evaluated" and kind in COMPOSITES:
                    fill(row, composite_validation(run, row, validation, manifest))
            except (OSError, KeyError, ValueError, RuntimeError) as error:
                issue = type(error).__name__ + ": " + str(error)
                failures.append((row["record_id"], issue))
            loss_issue = ""
            if row["status"] == "evaluated" and pending_losses(row):
                try:
                    if run is None or subset is None:
                        raise ValueError(issue)
                    if run.kind == "ensemble":
                        loss_issue = "verified_member_logits_unavailable"
                    else:
                        z, source = cached_logits(run.digest, subset, manifest, images)
                        if z is not None:
                            scores = binary_report(subset.level.to_numpy() > 0, grade_probability(z),
                                                   float(row["binary_tuned_threshold"]))
                            if any(not math.isclose(float(row[key]), scores[key], rel_tol=1e-10, abs_tol=1e-12)
                                   for key in ("binary_roc_auc", "binary_pr_auc", "binary_tuned_f2")):
                                raise ValueError("Cached member predictions differ from the published binary scores")
                            fill(row, endpoint_loss(z, subset.level.to_numpy(), True) | {"test_loss_source": source})
                        elif checkpoint_check != "sha256_verified":
                            loss_issue = issue or "checkpoint_identity_unverified"
                        elif args.infer_missing:
                            print(f"Test losses only: {run.id}, epoch {run.epoch}", flush=True)
                            fill(row, replay_losses(run, subset, images, args.workers))
                            publish(rows, OUTPUT, columns)
                except (OSError, KeyError, ValueError, RuntimeError) as error:
                    loss_issue = type(error).__name__ + ": " + str(error)
                    failures.append((row["record_id"], loss_issue))
                if pending_losses(row):
                    if checkpoint_check == "sha256_verified" and run is not None:
                        unreadable = [relative(path) for path in path_requirements(run) if not path.is_file()]
                        if unreadable:
                            loss_issue = "inference_dependency_unavailable: " + "; ".join(unreadable)
                    pending.append({key: row[key] for key in ("record_id", "run_id", "checkpoint_epoch",
                                                             "checkpoint_path", "checkpoint_sha256", "target")} | {
                        "missing_fields": ", ".join(pending_losses(row)),
                        "reason": loss_issue or "test_logits_not_retained",
                        "checkpoint_check": checkpoint_check,
                        "action": "test_only_forward" if kind != "ensemble" else "recover_member_logits",
                    })
            scopes = ("all", "evaluated") if row["status"] == "evaluated" else ("all",)
            for key in columns:
                if present(row.get(key)):
                    label = "populated" if present(original[row["record_id"]].get(key)) else "recovered"
                else:
                    reason = missing_reason(row, key, kind, loss_issue if key in (*TEST_LOSSES, *LOSS_COLUMNS) else issue)
                    label = "not_applicable" if reason == NA else "missing"
                    row[key] = NA if label == "not_applicable" else ""
                    if label == "missing":
                        for scope in scopes:
                            reasons[scope][key, reason] += 1
                for scope in scopes:
                    counts[scope][key, label] += 1
        labels = ("populated", "recovered", "not_applicable", "missing")
        audit = [
            {"scope": scope, "column": key, **{label: totals[key, label] for label in labels},
             "missing_reasons": json.dumps({reason: count for (column, reason), count in reasons[scope].items()
                                            if column == key}, ensure_ascii=False)}
            for scope, totals in counts.items() for key in columns
        ]
        publish(rows, OUTPUT, columns)
        publish(audit, REPORT, ("scope", "column", *labels, "missing_reasons"))
        publish(pending, PENDING, ("record_id", "run_id", "checkpoint_epoch", "checkpoint_path", "checkpoint_sha256",
                                   "target", "missing_fields", "reason", "checkpoint_check", "action"))
        for record_id, error in failures:
            print(f"{record_id}: {error}")
        for scope, totals in counts.items():
            print(scope, {label: sum(n for (_, name), n in totals.items() if name == label) for label in labels})
        print(f"Rows with losses pending: {len(pending)}")
        if failures and args.infer_missing:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
