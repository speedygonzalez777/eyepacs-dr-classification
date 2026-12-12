"""Verified archival inputs and validation-only data access for Detail multitask."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.classification.detail_data import DETAIL_1024_AUGMENTATION, DetailEyePACSDataset
from src.classification.detail_dr01 import DETAIL_FINETUNE_1024
from src.classification.detail_multitask import DETAIL_MULTITASK_1024, LensDetailMultitask, LensMultitaskHierarchy
from src.classification.evaluation import read_dataset, sha256_file
from src.classification.lens_dr01_hierarchy import load_lens_dr01_hierarchy
from src.classification.presets import IMAGES_DIR
from src.classification.result_paths import resolve_result_path
from src.classification.training import configure_png_worker
from src.eyepacs_paths import CLASSIFICATION_RESULTS, PROJECT_ROOT


ARCHIVE = CLASSIFICATION_RESULTS / "hierarchy/lens_dual_tiny_dr01/hierarchy_1024/1796721614531"
FUSION = CLASSIFICATION_RESULTS / "hierarchy/lens_dual_tiny_dr01/fusion/1796683761013"
PROBES = PROJECT_ROOT / "runs/lens-detail-multitask-probes-1024"
LOCAL_RUN = "20261208T013049Z-1acb62e1"
LOCAL_SHA = "a6918f2181feff0f60a4a13f63350be74a23ccfdc6add89d7ec402276ac42ed0"
GLOBAL_SHA = "cff1e5048fc4d3fc6c535b9a972458cf0dced330e1f909064146f83e403657fc"


def cohorts():
    rows, digest = read_dataset("clean_dataset")
    return {name: rows.loc[rows.split.eq(name)].reset_index(drop=True) for name in ("train", "val")}, digest


def source_model(digest, *, kind="mlp"):
    path = CLASSIFICATION_RESULTS / "fine_tuning" / DETAIL_FINETUNE_1024 / DETAIL_FINETUNE_1024 / LOCAL_RUN / "best_pr_auc_model.pt"
    if sha256_file(path) != LOCAL_SHA:
        raise ValueError(f"Unexpected source checkpoint digest: {path}")
    checkpoint = torch.load(path, weights_only=True, map_location="cpu")
    metadata = json.loads((path.parent / "config.json").read_text())
    fields = ("epoch", "image_size", "model_name", "split_sha256")
    if (tuple(checkpoint[field] for field in fields) != (15, 1024, DETAIL_FINETUNE_1024, digest)
            or metadata["training"]["preprocessing"] != "crop_clahe_resize"):
        raise ValueError("The Detail source checkpoint does not match the multitask protocol.")
    model = LensDetailMultitask(checkpoint["classifier_dropout"], severity_kind=kind)
    incompatible = model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    if set(incompatible.missing_keys) != {f"severity.{k}" for k in model.severity.state_dict()} or incompatible.unexpected_keys:
        raise ValueError("The source checkpoint differs outside the new severity head.")
    model.encoder.to(memory_format=torch.channels_last)
    return model


def load_hierarchy(local_checkpoint, dr01_threshold, severity_threshold, device="cpu"):
    state = torch.load(local_checkpoint, weights_only=True, map_location="cpu")
    if (state["model_name"], state["image_size"], state["source_sha256"]) != (DETAIL_MULTITASK_1024, 1024, LOCAL_SHA):
        raise ValueError("Unexpected multitask checkpoint architecture or source.")
    previous_path = ARCHIVE / "lens_dual_tiny_dr01_hierarchy_1024.pt"
    previous = torch.load(previous_path, weights_only=True, map_location="cpu")
    source = CLASSIFICATION_RESULTS / "knowledge_distillation/lens_tiny/lens_tiny_5class_kd_f2/20261206T162657Z-519f1bca/best_val_ce_model.pt"
    if (previous["split_sha256"] != state["split_sha256"]
            or previous["sources"]["global"]["sha256"] != GLOBAL_SHA
            or sha256_file(source) != GLOBAL_SHA):
        raise ValueError("Hierarchy branch provenance differs from the verified split or KD checkpoint.")
    global_state = torch.load(source, weights_only=True, map_location="cpu", mmap=True)
    global_branch = load_lens_dr01_hierarchy(previous_path).global_branch
    expected = global_state["model_state_dict"]
    if (global_state["epoch"] != 72 or global_state["split_sha256"] != state["split_sha256"]
            or set(global_branch.state_dict()) != set(expected)
            or any(not torch.equal(val, expected[key]) for key, val in global_branch.state_dict().items())):
        raise ValueError("The bundled global weights differ from KD epoch 72.")
    local = LensDetailMultitask(state["classifier_dropout"], severity_kind=state["severity_kind"])
    local.load_state_dict(state["model_state_dict"], strict=True)
    local.encoder.to(memory_format=torch.channels_last)
    return LensMultitaskHierarchy(global_branch, local, dr01_threshold, severity_threshold).to(device)


def load_selected_hierarchy(run_dir, device="cpu"):
    run_dir = resolve_result_path(run_dir)
    deployment = json.loads((run_dir / "selection.json").read_text(encoding="utf-8"))["deployment"]
    return load_hierarchy(run_dir / deployment["filename"], deployment["dr01_threshold"],
                          deployment["severity_threshold"], device)


def validation_archive(val, digest):
    dtype = {"image": str, "patient_id": str}
    pred = pd.read_csv(FUSION / "validation_logits.csv", dtype=dtype, float_precision="round_trip").set_index("image")
    provenance = json.loads((ARCHIVE / "source_models.json").read_text())
    if (provenance["split_hash"] != digest or provenance["previous"]["global"]["sha256"] != GLOBAL_SHA
            or not pred.index.is_unique or set(pred.index) != set(val.image)):
        raise ValueError("The archive does not match the validation roster or frozen global model.")
    aligned = val.set_index("image").reindex(pred.index)
    if not pred.grade.eq(aligned.level).all() or not pred.patient_id.eq(aligned.patient_id).all():
        raise ValueError("Archived grades or patient IDs differ from the validation roster.")
    oof = pd.read_csv(ARCHIVE / "oof_probabilities.csv.gz", dtype=dtype, float_precision="round_trip")
    for size in (768, 1024):
        fixed = oof.loc[oof.resolution.eq(size) & oof.variant.eq("nested_fixed_05")].set_index("image")
        if not fixed.index.is_unique or set(fixed.index) != set(pred.index):
            raise ValueError("Archived hierarchy predictions are incomplete.")
        fixed = fixed.reindex(pred.index)
        pred[f"nested_{size}"] = fixed.label
        if size == 1024:
            pred["fold"] = fixed.fold
            pred["global_label"] = fixed.global_label
    local = pd.read_csv(ARCHIVE / "val_detail.csv.gz", dtype=dtype).set_index("image")
    dual = pd.read_csv(ARCHIVE / "val_dual.csv.gz", dtype=dtype).set_index("image")
    pred = pred.join(local[["ep15_probability"]], validate="one_to_one").join(dual, validate="one_to_one")
    if not np.array_equal(pred.global_label, pred[[f"z{i}" for i in range(5)]].to_numpy().argmax(axis=1)):
        raise ValueError("The global logit order does not match the archived route.")
    routed = pred.global_label.lt(2)
    if not pred.loc[routed, "ep15_probability"].notna().all():
        raise ValueError("Missing epoch 15 probabilities for routed validation images.")
    pred["hierarchy_1024"] = np.where(routed, pred.ep15_probability >= .5, pred.global_label)
    pred["hierarchy_768"] = np.where(routed, pred.local17_probability >= .5, pred.global_label)
    return pred


def image_loader(rows, *, batch_size, workers, augmentation=False, shuffle=False, seed=42,
                 prefetch_factor=1, persistent_workers=True):
    data = DetailEyePACSDataset(
        rows, IMAGES_DIR, image_size=1024, preprocessing="crop_clahe_resize",
        use_grade_labels=True, use_augmentations=augmentation, include_names=True, all_grades=True,
        augmentation=DETAIL_1024_AUGMENTATION if augmentation else None,
    )
    return DataLoader(
        data, batch_size=batch_size, shuffle=shuffle, num_workers=workers, pin_memory=True,
        persistent_workers=bool(workers and persistent_workers), prefetch_factor=prefetch_factor if workers else None,
        worker_init_fn=configure_png_worker, generator=torch.Generator().manual_seed(seed),
    )


def atomic_save(payload, path):
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
