"""Collect deterministic probabilities for the archived 1024 Detail checkpoints and original Dual."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from compare_lens_dr01_hierarchy import load_inputs
from src.classification.dataset import EyePACSDataset
from src.classification.detail_data import transfer_detail_inputs
from src.classification.detail_dr01 import DETAIL_FINETUNE_1024, load_detail_dr01
from src.classification.detail_transfer import load_detail_768_transfer
from src.classification.dual_data import DualEyePACSDataset, detail_cache, prepare_detail, read_detail
from src.classification.evaluation import read_dataset, sha256_file, verify_checkpoint
from src.classification.presets import FIVE_CLASS_CONFIGS, IMAGES_DIR
from src.classification.result_paths import resolve_result_path, result_run_directory, training_method
from src.eyepacs_paths import CLASSIFICATION_RESULTS
from src.classification.train_convnext_tiny_5class import create_grade_model
from src.classification.train_detail_dr01 import DETAIL_CHECKPOINTS
from src.classification.training import configure_png_worker, prepared_image_directory
from src.classification.training_config import TrainingConfig


LOCAL_RUN = "20261208T013049Z-1acb62e1"


class DetailImages(Dataset):
    """Use the verified DR01 cache, reading native originals for other routed grades."""
    def __init__(self, names, size=1024):
        self.names = list(names)
        self.size = size

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        path = detail_cache(self.size) / f"{name}.png"
        image, mask = read_detail(path, self.size) if path.is_file() else prepare_detail(IMAGES_DIR / f"{name}.jpeg", self.size)
        return (torch.from_numpy(image), torch.from_numpy(mask).unsqueeze(0)), name


def load_checkpoints(digest):
    source = CLASSIFICATION_RESULTS / "fine_tuning" / DETAIL_FINETUNE_1024 / DETAIL_FINETUNE_1024 / LOCAL_RUN
    metadata = json.loads((source / "config.json").read_text())
    history = pd.read_csv(source / "history.csv", float_precision="round_trip")
    if (metadata["experiment"] != DETAIL_FINETUNE_1024 or metadata["run_id"] != LOCAL_RUN
            or metadata["amp_dtype"] != "bfloat16" or metadata["training"]["image_size"] != 1024
            or metadata["data"]["split_sha256"] != digest or metadata["classes"] != [0, 1]):
        raise ValueError("Unexpected 1024 training metadata.")
    records, models = {}, {}
    for policy, (filename, monitor) in DETAIL_CHECKPOINTS.items():
        path = source / filename
        model, ckpt = load_detail_dr01(path)
        epoch = ckpt["epoch"]
        row = history.loc[history[monitor].idxmin() if policy == "bce" else history[monitor].idxmax()]
        if (epoch != int(row.epoch) or ckpt["model_name"] != DETAIL_FINETUNE_1024 or ckpt["image_size"] != 1024
                or ckpt["split_sha256"] != digest or ckpt["checkpoint_monitor"] != monitor
                or row[monitor] != ckpt["metrics"][monitor] or sum(p.numel() for p in model.parameters()) != 1987426):
            raise ValueError(f"Unexpected checkpoint metadata: {path}")
        key = f"ep{epoch:02d}"
        if key in models and any(not torch.equal(val, models[key].state_dict()[name])
                                 for name, val in model.state_dict().items()):
            raise ValueError(f"Two files from epoch {epoch} disagree.")
        models[key] = model.eval().requires_grad_(False)
        records.setdefault(key, []).append({
            "policy": policy, "epoch": epoch, "filename": str(path), "sha256": sha256_file(path),
            "metrics": ckpt["metrics"],
        })
    return records, models


def load_original_dual(record, digest):
    path = Path(record["filename"])
    metadata = json.loads((path.parent / "config.json").read_text())
    cfg = TrainingConfig(**metadata["training"])
    history = pd.read_csv(path.parent / "history.csv", float_precision="round_trip")
    ckpt = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    verify_checkpoint(ckpt, metadata, cfg, history, digest, True, use_best_macro_f1=True)
    model = create_grade_model(False, model_name="lens_dual_tiny", config=cfg).eval().requires_grad_(False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    return model


@torch.inference_mode()
def collect_missing_768(train_archive, output, workers):
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    _, digest = read_dataset("clean_dataset")
    archived = pd.read_csv(train_archive / "train_predictions.csv.gz", dtype={"image": str, "patient_id": str},
                           float_precision="round_trip").set_index("image")
    names = archived.index[archived.global_label.lt(2)]
    device = torch.device("cuda")
    models = {f"local{epoch:02d}": load_detail_768_transfer(epoch, digest, device)[0].requires_grad_(False)
              for epoch in (8, 10)}
    settings = dict(batch_size=8, num_workers=workers, pin_memory=True, worker_init_fn=configure_png_worker,
                    prefetch_factor=2 if workers else None)
    normalization = EyePACSDataset(pd.DataFrame({"level": []}), IMAGES_DIR)
    mean, std = normalization.mean.to(device), normalization.std.to(device)
    prefixes = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i, (views, batch_names) in enumerate(DataLoader(DetailImages(names, 768), **settings), 1):
            inputs = transfer_detail_inputs(views, device, mean, std)
            frame = pd.DataFrame(index=pd.Index(batch_names, name="image"))
            for key, model in models.items():
                frame[f"{key}_probability"] = model(*inputs)[:, 0].double().sigmoid().cpu().numpy()
            prefixes.append(frame)
            if i % 500 == 0:
                print(f"train Detail 768 remaining: {i * 8}/{len(names)}", flush=True)
    frame = pd.concat(prefixes)
    if not frame.index.is_unique or set(frame.index) != set(names) or not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Incomplete train replay for the missing 768 checkpoints.")
    frame.to_csv(output / "train_detail_768_missing.csv.gz", compression="gzip")


@torch.inference_mode()
def collect(source, train_archive, output, workers, mode):
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("The archived protocol requires native CUDA BF16.")
    previous, verified, digest = load_inputs(source)
    rows, _ = read_dataset("clean_dataset")
    records, specialists = load_checkpoints(digest)
    output.mkdir(parents=True, exist_ok=True)
    (output / "source_models.json").write_text(json.dumps({
        "specialists": records, "previous": verified, "split_hash": digest,
    }, indent=2), encoding="utf-8")
    print({key: [item["policy"] for item in record] for key, record in records.items()}, flush=True)
    device = torch.device("cuda")
    specialists = {key: model.to(device) for key, model in specialists.items()}
    original = load_original_dual(verified["local56"], digest).to(device, memory_format=torch.channels_last)
    cfg = replace(FIVE_CLASS_CONFIGS["lens_dual_tiny_5class_f2"], batch_size=8)
    loader_args = dict(batch_size=8, num_workers=workers, pin_memory=True, worker_init_fn=configure_png_worker,
                       prefetch_factor=2 if workers else None)
    for cohort in (("val", "train") if mode == "both" else (mode,)):
        subset = rows.loc[rows.split.eq(cohort)]
        if cohort == "val":
            archived = previous
        else:
            archived = pd.read_csv(train_archive / "train_predictions.csv.gz", dtype={"image": str, "patient_id": str},
                                   float_precision="round_trip").set_index("image")
        aligned = subset.set_index("image").reindex(archived.index)
        if (not archived.index.is_unique or set(archived.index) != set(subset.image)
                or not archived.grade.eq(aligned.level).all() or not archived.patient_id.eq(aligned.patient_id).all()):
            raise ValueError(f"Archive {cohort} IDs or labels do not match the manifest.")
        paired = DualEyePACSDataset(
            subset, IMAGES_DIR, preprocessing=cfg.preprocessing, preprocessed_dir=prepared_image_directory(cfg),
            use_grade_labels=True, include_names=True, detail_size=768,
        )
        dual_path = output / f"{cohort}_dual.csv.gz"
        if dual_path.is_file():
            dual = pd.read_csv(dual_path, dtype={"image": str}).set_index("image")
            print(f"{cohort}: reused {len(dual)} saved original Dual scores", flush=True)
        else:
            dual_rows = []
            with torch.autocast("cuda", dtype=torch.bfloat16):
                for i, (views, _, names) in enumerate(DataLoader(paired, **loader_args), 1):
                    result = original(*(view.to(device, non_blocking=True) for view in views)).double().softmax(dim=1)
                    frame = pd.DataFrame(result.cpu().numpy(), columns=[f"dual_p{k}" for k in range(5)])
                    frame["image"] = [Path(name).stem for name in names]
                    dual_rows.append(frame)
                    if i % 500 == 0:
                        print(f"{cohort} original Dual: {i * 8}/{len(paired)}", flush=True)
            dual = pd.concat(dual_rows, ignore_index=True).set_index("image")
            dual.to_csv(dual_path, compression="gzip")
        if not dual.index.is_unique or set(dual.index) != set(archived.index):
            raise ValueError(f"Incomplete Dual {cohort} replay.")
        need = archived.global_label.lt(2)
        if cohort == "val":
            need |= archived.grade.lt(2)
        mean, std = paired.mean.to(device), paired.std.to(device)
        collection = DetailImages(archived.index[need])
        blocks = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for i, (views, names) in enumerate(DataLoader(collection, **loader_args), 1):
                images = transfer_detail_inputs(views, device, mean, std)
                frame = pd.DataFrame(index=pd.Index(names, name="image"))
                for key, model in specialists.items():
                    score = model(*images)[:, 0].double()
                    frame[f"{key}_probability"] = score.sigmoid().cpu().numpy()
                blocks.append(frame)
                if i % 250 == 0:
                    print(f"{cohort} Detail 1024: {i * 8}/{len(collection)}", flush=True)
        local = pd.concat(blocks)
        if (not local.index.is_unique or set(local.index) != set(collection.names)
                or not np.isfinite(local.to_numpy()).all()):
            raise ValueError(f"Incomplete Detail {cohort} replay.")
        local.to_csv(output / f"{cohort}_detail.csv.gz", compression="gzip")
        print(f"{cohort} saved: original Dual {len(dual)}, Detail {len(local)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "train_archive"):
        parser.add_argument(name, type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--mode", choices=("val", "train", "both", "oldtrain"), default="both")
    args = parser.parse_args()
    args.source = resolve_result_path(args.source)
    args.train_archive = resolve_result_path(args.train_archive)
    method = training_method(task_checkpoint=True, hierarchy=True)
    args.output = resolve_result_path(args.output) if args.output else result_run_directory(
        method, "lens_dual_tiny_dr01", "hierarchy_1024"
    )
    print(f"Output directory: {args.output}", flush=True)
    if args.mode == "oldtrain":
        collect_missing_768(args.train_archive, args.output, args.workers)
    else:
        collect(args.source, args.train_archive, args.output, args.workers, args.mode)
