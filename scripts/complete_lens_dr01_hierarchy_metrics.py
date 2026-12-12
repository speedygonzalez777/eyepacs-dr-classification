"""Compute deterministic train/validation metrics for the archived fixed-0.5 hierarchy."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from compare_lens_dr01_hierarchy import load_inputs, split, summarize
from src.classification.binary_operating_points import binary_operating_metrics, optimize_binary_threshold
from src.classification.dataset import EyePACSDataset
from src.classification.detail_dr01 import LensDetailDR01
from src.classification.dual_data import detail_cache, read_detail
from src.classification.evaluation import read_dataset
from src.classification.lens_dr01_hierarchy import load_lens_dr01_hierarchy
from src.classification.presets import FIVE_CLASS_CONFIGS, IMAGES_DIR
from src.classification.training import configure_png_worker, prepared_image_directory


class CachedDetail(Dataset):
    def __init__(self, names, mean, std):
        self.names = list(names)
        self.mean, self.std = mean, std
        self.directory = detail_cache(768)

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        name = self.names[index]
        image, mask = read_detail(self.directory / f"{name}.png", 768)
        image = (torch.from_numpy(image).permute(2, 0, 1).float() / 255 - self.mean) / self.std
        return image, torch.from_numpy(mask).unsqueeze(0), name


def split_mass(p, route, q):
    out = p.copy()
    mass = p[route, :2].sum(axis=1)
    out[route, 0] = mass * (1 - q[route])
    out[route, 1] = mass * q[route]
    return out


def soft_scores(y, p):
    positive = y > 0
    score = 1 - p[:, 0]
    correct = p[np.arange(len(y)), y]
    return {
        "NLL": float(-np.log(np.clip(correct, np.finfo(float).tiny, 1)).mean()),
        "ROC-AUC": float(roc_auc_score(positive, score)),
        "PR-AUC": float(average_precision_score(positive, score)),
    }


def verify_bundle(bundle_path, audit):
    source = torch.load(bundle_path, weights_only=True, map_location="cpu", mmap=True)["sources"]
    for key in ("global", "local17"):
        if source[key]["sha256"] != audit[key]["sha256"] or source[key]["epoch"] != audit[key]["epoch"]:
            raise ValueError(f"Unverified hierarchy bundle source: {key}")


@torch.inference_mode()
def collect_train(roster, audit, directory, bundle_path):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("The archived protocol uses native CUDA BF16.")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = torch.device("cuda")
    bundle = load_lens_dr01_hierarchy(bundle_path, device)
    original = LensDetailDR01()
    original.classifier = nn.Linear(256, 5)
    ckpt = torch.load(audit["local56"]["filename"], weights_only=True, map_location="cpu", mmap=True)
    for source, target in (("detail_encoder.", original.encoder), ("detail_pool.", original.pool),
                           ("local_classifier.", original.classifier)):
        target.load_state_dict({k.removeprefix(source): v for k, v in ckpt["model_state_dict"].items()
                                if k.startswith(source)}, strict=True)
    original.to(device, memory_format=torch.channels_last).eval().requires_grad_(False)
    global_total = sum(p.numel() for p in bundle.global_branch.parameters())
    counts = {"local17": global_total + sum(p.numel() for p in bundle.detail_branch.parameters()),
              "local56": global_total + sum(p.numel() for p in original.parameters())}
    config = FIVE_CLASS_CONFIGS["lens_dual_tiny_5class_f2"]
    dataset = EyePACSDataset(roster, IMAGES_DIR, preprocessing=config.preprocessing, image_size=512,
                            preprocessed_dir=prepared_image_directory(config), use_grade_labels=True, include_names=True)
    options = dict(batch_size=8, num_workers=6, prefetch_factor=2, pin_memory=True, worker_init_fn=configure_png_worker)
    global_rows = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for batch, (images, grade, names) in enumerate(DataLoader(dataset, **options), 1):
            logits = bundle.global_branch(images.to(device, non_blocking=True)).double()
            clean = pd.DataFrame(logits.softmax(dim=1).cpu().numpy(), columns=[f"p{i}" for i in range(5)])
            clean["grade"] = grade.numpy()
            clean["image"] = [Path(name).stem for name in names]
            clean["global_label"] = logits.argmax(dim=1).cpu().numpy()
            global_rows.append(clean)
            if batch % 500 == 0:
                print(f"Train global: {batch * options['batch_size']}/{len(dataset)}", flush=True)
    global_frame = pd.concat(global_rows, ignore_index=True).set_index("image")
    indexed = roster.set_index("image")
    if (not global_frame.index.is_unique or set(global_frame.index) != set(indexed.index)
            or not global_frame.grade.eq(indexed.level.reindex(global_frame.index)).all()):
        raise ValueError("Train scores do not match the manifest.")
    global_frame.insert(0, "patient_id", indexed.patient_id.reindex(global_frame.index))
    routed = global_frame.index[global_frame.global_label < 2]
    global_frame.to_csv(directory / "train_global.csv.gz", compression="gzip")
    local_dataset = CachedDetail(routed, dataset.mean, dataset.std)
    local_rows = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for batch, (images, mask, names) in enumerate(DataLoader(local_dataset, **options), 1):
            images, mask = images.to(device, non_blocking=True), mask.to(device, non_blocking=True)
            z = original(images, mask).float()
            local_rows.append(pd.DataFrame({
                "image": names, "local56_probability": (z[:, 1] - z[:, 0]).double().sigmoid().cpu().numpy(),
                "local17_probability": bundle.detail_branch(images, mask)[:, 0].double().sigmoid().cpu().numpy(),
            }))
            if batch % 500 == 0:
                print(f"Train detail: {batch * options['batch_size']}/{len(local_dataset)}", flush=True)
    local = pd.concat(local_rows, ignore_index=True).set_index("image")
    if not local.index.is_unique or set(local.index) != set(routed):
        raise ValueError("Train specialist scores do not match the routed IDs.")
    frame = global_frame.join(local)
    frame.to_csv(directory / "train_predictions.csv.gz", compression="gzip")
    return frame, counts


def evaluate_train(frame, keys):
    y = frame.grade.to_numpy()
    route = frame.global_label.to_numpy() < 2
    p = frame[[f"p{i}" for i in range(5)]].to_numpy()
    return {key: soft_scores(y, split_mass(p, route, frame[f"{key}_probability"].to_numpy())) for key in keys}


def evaluate_val(frame, hierarchy_path, policies, train, counts, output):
    y = frame.grade.to_numpy()
    p = frame[[f"p{i}" for i in range(5)]].to_numpy()
    g = frame.global_label.to_numpy()
    route = g < 2
    new_p = np.empty_like(p)
    hard, tuned = np.empty_like(y), np.empty_like(y)
    by_case = frame[["patient_id", "grade", "fold", "global_label"]].copy()
    choices, thresholds = [], []
    fixed = policies.loc[policies.variant.eq("nested_fixed_05")].set_index("fold")
    for k, (fit, test) in enumerate(split(y, frame.patient_id.to_numpy(), np.arange(len(y)), 5, 42), 1):
        if not frame.fold.iloc[test].eq(k).all() or fixed.loc[k, "threshold"] != .5:
            raise ValueError("Archived fixed-threshold patient folds do not match.")
        key = fixed.loc[k, "checkpoint"]
        choices.append(key)
        q = frame[f"{key}_probability"].to_numpy()
        prob = split_mass(p, route, q)
        threshold = optimize_binary_threshold(y[fit] > 0, 1 - prob[fit, 0], min_specificity=.90)["threshold"]
        new_p[test] = prob[test]
        hard[test] = np.where(route[test], q[test] >= .5, g[test])
        tuned[test] = 1 - prob[test, 0] >= threshold
        thresholds.append({"fold": k, "checkpoint": key, "specialist_threshold": .5, "binary_threshold": threshold})
        by_case.loc[by_case.fold.eq(k), "checkpoint"] = key
    archived = pd.read_csv(hierarchy_path / "decisions.csv.gz", dtype={"image": str}).set_index("image")
    if not np.array_equal(hard, archived.nested_fixed_05.reindex(frame.index).to_numpy()):
        raise ValueError("Reconstructed labels differ from the archived fixed-threshold hierarchy.")
    if not np.allclose(new_p.sum(1), 1, atol=1e-12, rtol=0) or not np.array_equal(new_p[:, 2:], p[:, 2:]):
        raise ValueError("The five-class probability mass was not preserved.")
    label = summarize(y, hard, g)
    hard_binary = binary_operating_metrics(y > 0, hard > 0, .5)
    binary = binary_operating_metrics(y > 0, tuned, .5)
    del hard_binary["threshold"], binary["threshold"]
    hard_binary["binary_accuracy"] = (hard_binary["tn"] + hard_binary["tp"]) / len(y)
    binary["binary_accuracy"] = (binary["tn"] + binary["tp"]) / len(y)
    continuous = soft_scores(y, new_p)
    by_case[[f"hierarchy_p{i}" for i in range(5)]] = new_p
    by_case["binary_score"] = 1 - new_p[:, 0]
    by_case["hierarchy_label"] = hard
    by_case["tuned_binary_label"] = tuned
    by_case.to_csv(output / "validation_oof_probabilities.csv.gz", compression="gzip")
    result = {
        "train_fold_model_mean": {name: float(np.mean([train[key][name] for key in choices])) for name in continuous},
        "train_per_checkpoint": train, "validation_continuous": continuous,
        "validation_label_metrics": label, "validation_hard_binary_metrics": hard_binary,
        "validation_tuned_binary_metrics": binary,
        "parameters_by_checkpoint": counts, "folds": thresholds,
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2, default=lambda x: x.item()), encoding="utf-8")
    table = []
    for key in ("NLL", "ROC-AUC", "PR-AUC"):
        table.append((f"Train {key} (mean of outer-fold models)", result["train_fold_model_mean"][key], None, None))
        table.append((f"Validation {key} (continuous)", None, continuous[key], continuous[key]))
    for key in ("balanced_accuracy", "precision", "recall", "specificity", "f1", "f2", "binary_accuracy", "fn", "fp", "tn", "tp"):
        table.append((key, None, hard_binary[key], binary[key]))
    for key in ("macro_f1", "accuracy", "qwk"):
        table.append((key, None, label[key], None))
    for name in counts:
        table.append((f"parameters ({name})", str(counts[name]), str(counts[name]), str(counts[name])))
    pd.DataFrame(table, columns=["metric", "train_eval", "val_hierarchical", "val_binary_f2_threshold"], dtype=object).to_csv(
        output / "comparison_metrics.csv", index=False,
    )
    print(json.dumps(result, indent=2, default=lambda x: x.item()))


def main(source, hierarchy, output, train_cache=None):
    torch.set_num_threads(2)
    frame, audit, digest = load_inputs(source)
    roster, checked = read_dataset("clean_dataset")
    if digest != checked:
        raise ValueError("Unexpected manifest change.")
    policies = pd.read_csv(hierarchy / "fold_thresholds.csv")
    if set(policies.loc[policies.variant.eq("nested_fixed_05"), "checkpoint"]) != {"local17", "local56"}:
        raise ValueError("This evaluation expects the two archived fixed-threshold specialists.")
    output.mkdir(parents=True, exist_ok=False)
    train_roster = roster.loc[roster.split.eq("train")]
    bundle_path = hierarchy / "lens_dual_tiny_dr01_hierarchy.pt"
    verify_bundle(bundle_path, audit)
    if train_cache is None:
        train, counts = collect_train(train_roster, audit, output, bundle_path)
    else:
        train = pd.read_csv(train_cache / "train_predictions.csv.gz", dtype={"image": str, "patient_id": str},
                            float_precision="round_trip").set_index("image")
        expected = train_roster.set_index("image").reindex(train.index)
        if (not train.index.is_unique or set(train.index) != set(train_roster.image)
                or not train.grade.eq(expected.level).all() or not train.patient_id.eq(expected.patient_id).all()):
            raise ValueError("Cached train IDs or labels do not match the manifest.")
        counts = json.loads((train_cache / "metrics.json").read_text())["parameters_by_checkpoint"]
    evaluate_val(frame, hierarchy, policies, evaluate_train(train, counts), counts, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    from src.classification.result_paths import resolve_result_path, result_run_directory, training_method

    for name in ("source", "hierarchy"):
        parser.add_argument(name, type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--train-cache", type=Path, help="Reuse the saved deterministic train inference from a completed run.")
    args = parser.parse_args()
    output = args.output or result_run_directory(training_method(task_checkpoint=True, hierarchy=True),
                                               "lens_dual_tiny_dr01", "hierarchy_validation")
    main(resolve_result_path(args.source), resolve_result_path(args.hierarchy), output,
         resolve_result_path(args.train_cache) if args.train_cache else None)
