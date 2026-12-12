"""Replay a strict DR0/DR1 hierarchy on the archived patient-disjoint fold predictions."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
import torch

from src.classification.binary_operating_points import MAX_BINARY_THRESHOLD, f2_from_counts
from src.classification.detail_transfer import SOURCE_RUN as DUAL_RUN
from src.classification.dr01_specialist import SOURCE_RUN as GLOBAL_RUN
from src.classification.evaluation import read_dataset, sha256_file
from src.classification.lens_dr01_hierarchy import MODEL_NAME, load_lens_dr01_hierarchy
from src.classification.result_paths import resolve_result_path, result_run_directory, training_method
from src.eyepacs_paths import CLASSIFICATION_RESULTS


LOCAL_RUN = "20261207T215446Z-3aca4c49"
CHECKPOINTS = {
    "global": ("knowledge_distillation", "lens_tiny", "lens_tiny_5class_kd_f2", GLOBAL_RUN, "best_val_ce_model.pt", 72),
    "local08": ("fine_tuning", "lens_detail_dr01_finetune", "lens_detail_dr01_finetune", LOCAL_RUN, "best_tuned_f2_model.pt", 8),
    "local10": ("fine_tuning", "lens_detail_dr01_finetune", "lens_detail_dr01_finetune", LOCAL_RUN, "best_model.pt", 10),
    "local17": ("fine_tuning", "lens_detail_dr01_finetune", "lens_detail_dr01_finetune", LOCAL_RUN, "best_pr_auc_model.pt", 17),
    "local56": ("from_scratch", "lens_dual_tiny", "lens_dual_tiny_5class_f2", DUAL_RUN, "best_macro_f1_model.pt", 56),
}
LOCAL_KEYS = tuple(key for key in CHECKPOINTS if key != "global")
POLICIES = ("fixed_05", "macro_f1", "dr1_f1", "binary_f2_at_90")
CLASSES = np.arange(5)


def load_inputs(source):
    roster, digest = read_dataset("clean_dataset")
    val = roster.loc[roster.split.eq("val")].set_index("image")
    provenance = json.loads((source / "source_models.json").read_text())
    if provenance["split_sha256"] != digest or set(provenance["models"]) != set(CHECKPOINTS):
        raise ValueError("Archived checkpoints or manifest do not match the previous experiment.")
    verified = {}
    for key, (*parts, epoch) in CHECKPOINTS.items():
        checkpoint = CLASSIFICATION_RESULTS.joinpath(*parts)
        record = provenance["models"][key]
        filename = Path(record["filename"])
        if (filename.name != checkpoint.name or (key != "local56" and filename.parts[-4:] != checkpoint.parts[-4:])
                or record["epoch"] != epoch or sha256_file(checkpoint) != record["sha256"]):
            raise ValueError(f"Checkpoint identity mismatch: {key}")
        payload = torch.load(checkpoint, weights_only=True, map_location="cpu", mmap=True)
        if payload["epoch"] != epoch or payload["split_sha256"] != digest:
            raise ValueError(f"Checkpoint metadata mismatch: {key}")
        verified[key] = {"filename": str(checkpoint), "epoch": epoch, "sha256": record["sha256"]}
    dtype = {"image": str, "patient_id": str}
    pred = pd.read_csv(source / "validation_logits.csv", dtype=dtype, float_precision="round_trip").set_index("image")
    needed = ["image", "patient_id", "grade", "fold", "global_label", "nested_label", "nested_p0",
              "nested_overall_threshold", "B_local17_soft_label", "B_local17_soft_p0", "B_local17_soft_overall_threshold"]
    oof = pd.read_csv(source / "oof_predictions.csv.gz", dtype=dtype, usecols=needed).set_index("image")
    for frame in (pred, oof):
        if not frame.index.is_unique or set(frame.index) != set(val.index):
            raise ValueError("Prediction IDs do not match the complete validation cohort.")
        expected = val.reindex(frame.index)
        if not frame.patient_id.eq(expected.patient_id).all() or not frame.grade.eq(expected.level).all():
            raise ValueError("Patient IDs or grades disagree with the validation manifest.")
    if len(pred) != 4626 or pred.grade.lt(2).sum() != 3701:
        raise ValueError("Unexpected validation cohort size.")
    common = oof.reindex(pred.index)
    if (not np.array_equal(pred[[f"z{i}" for i in CLASSES]].to_numpy().argmax(axis=1), common.global_label.to_numpy())
            or not np.isfinite(pred.drop(columns=["patient_id"]).to_numpy()).all()):
        raise ValueError("Invalid cached scores or global decisions.")
    for key in LOCAL_KEYS:
        if not np.allclose(pred[f"{key}_probability"], expit(pred[f"{key}_logit"]), atol=2e-7, rtol=0):
            raise ValueError(f"Probability and logit do not match for {key}.")
    return pred.join(common.drop(columns=["patient_id", "grade"])), verified, digest


def decisions(global_labels, local_probabilities, threshold):
    return np.where(global_labels < 2, local_probabilities >= threshold, global_labels).astype(int)


def confusion(y, labels):
    return np.bincount(y * 5 + labels, minlength=25).reshape(5, 5)


def metrics(matrices):
    true = matrices.sum(axis=-1)
    predicted = matrices.sum(axis=-2)
    tp = np.diagonal(matrices, axis1=-2, axis2=-1)
    precision = tp / np.maximum(predicted, 1)
    recall = tp / np.maximum(true, 1)
    f1 = (2 * tp) / np.maximum(true + predicted, 1)
    tn, fp, fn, tp_dr = matrices[..., 0, 0], matrices[..., 0, 1:].sum(-1), matrices[..., 1:, 0].sum(-1), matrices[..., 1:, 1:].sum((-2, -1))
    count = true.sum(-1)
    distance = (CLASSES[:, None] - CLASSES[None, :]) ** 2
    expected = true[..., :, None] * predicted[..., None, :] / count[..., None, None]
    return {
        "precision": precision, "recall": recall, "f1": f1,
        "macro_f1": f1.mean(axis=-1), "accuracy": tp.sum(axis=-1) / count,
        "qwk": 1 - (matrices * distance).sum((-2, -1)) / (expected * distance).sum((-2, -1)),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp_dr, "binary_recall": tp_dr / np.maximum(tp_dr + fn, 1),
        "specificity": tn / np.maximum(tn + fp, 1), "binary_f2": f2_from_counts(tp_dr, fp, fn),
        "dr1_to_0": matrices[..., 1, 0], "dr0_to_1": matrices[..., 0, 1],
    }


def fit_threshold(y, labels, score, policy):
    if policy == "fixed_05":
        return .5
    routed = labels < 2
    local = score[routed]
    order = np.argsort(-local, kind="stable")
    sorted_scores = local[order]
    end = np.flatnonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])
    counts = np.eye(5, dtype=int)[y[routed][order]].cumsum(axis=0)[end]
    counts = np.vstack((np.zeros((1, 5), dtype=int), counts))
    thresholds = np.r_[MAX_BINARY_THRESHOLD, sorted_scores[end]]
    matrices = np.broadcast_to(confusion(y, np.where(routed, 0, labels)), (len(thresholds), 5, 5)).copy()
    matrices[:, :, 0] -= counts
    matrices[:, :, 1] += counts
    scores = metrics(matrices)
    objective = {"macro_f1": scores["macro_f1"], "dr1_f1": scores["f1"][:, 1], "binary_f2_at_90": scores["binary_f2"]}[policy]
    candidates = np.flatnonzero(scores["specificity"] >= .90) if policy == "binary_f2_at_90" else np.arange(len(thresholds))
    if not candidates.size:
        raise ValueError("Unchanged DR2–DR4 decisions make 90% specificity infeasible.")
    rank = np.lexsort((thresholds[candidates], scores["specificity"][candidates], objective[candidates]))
    return float(thresholds[candidates[rank[-1]]])


def split(y, groups, ids, n, seed):
    cv = StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=seed)
    for train, test in cv.split(ids, y[ids], groups[ids]):
        a, b = ids[train], ids[test]
        if set(groups[a]) & set(groups[b]) or set(y[b]) != set(CLASSES):
            raise ValueError("Invalid group fold.")
        yield a, b


def choose_checkpoints(y, labels, scores, folds):
    keys = tuple(sorted(scores))
    inner = {(key, policy): [[], []] for key in keys for policy in POLICIES}
    for train, test in folds:
        for (key, policy), collected in inner.items():
            threshold = fit_threshold(y[train], labels[train], scores[key][train], policy)
            matrix = confusion(y[test], decisions(labels[test], scores[key][test], threshold))
            m = metrics(matrix)
            objective = m["f1"][1] if policy == "dr1_f1" else m["binary_f2"] if policy == "binary_f2_at_90" else m["macro_f1"]
            collected[0].append(objective)
            collected[1].append(m["specificity"])
    winners = {}
    for policy in POLICIES:
        candidates = keys
        if policy == "binary_f2_at_90":
            feasible = [key for key in candidates if np.mean(inner[key, policy][1]) >= .90]
            if feasible:
                candidates = feasible
            else:
                best_specificity = max(np.mean(inner[key, policy][1]) for key in candidates)
                candidates = [key for key in candidates if np.mean(inner[key, policy][1]) == best_specificity]
        winners[policy] = max(candidates, key=lambda key: (np.mean(inner[key, policy][0]), np.mean(inner[key, policy][1])))
    return winners


def summarize(y, outcome, baseline, variant=None):
    scores = metrics(confusion(y, outcome))
    classes = {f"dr{i}_{key}": float(scores[key][i]) for key in ("precision", "recall", "f1") for i in CLASSES}
    for key in ("precision", "recall", "f1"):
        del scores[key]
    scores = {key: value.item() for key, value in scores.items()}
    return {
        **scores, **classes,
        "corrected_errors": int(((baseline != y) & (outcome == y)).sum()),
        "new_errors": int(((baseline == y) & (outcome != y)).sum()),
        "dr1_to_0_corrected": int(((y == 1) & (baseline == 0) & (outcome == 1)).sum()),
        "new_dr0_to_1": int(((y == 0) & (baseline != 1) & (outcome == 1)).sum()),
        "changed_global_dr2_dr4": int(((baseline >= 2) & (outcome != baseline)).sum()),
        "local_fraction": 0. if variant == "global" else 1. if variant in ("soft_nested", "soft_fixed") else float((baseline < 2).mean()),
    }


def save_bundle(output, verified, deployment):
    global_path = Path(verified["global"]["filename"])
    local_path = Path(verified[deployment["checkpoint"]]["filename"])
    config = json.loads((global_path.parent / "config.json").read_text())["training"]
    global_weights = torch.load(global_path, weights_only=True, map_location="cpu", mmap=True)["model_state_dict"]
    local_checkpoint = torch.load(local_path, weights_only=True, map_location="cpu", mmap=True)
    local_weights = local_checkpoint["model_state_dict"]
    original_detail = deployment["checkpoint"] == "local56"
    if original_detail:
        prefixes = (("detail_encoder.", "encoder."), ("detail_pool.", "pool."), ("local_classifier.", "classifier."))
        local_weights = {
            target + name.removeprefix(source): value
            for source, target in prefixes for name, value in local_weights.items() if name.startswith(source)
        }
    state = {f"global_branch.{name}": tensor for name, tensor in global_weights.items()}
    state.update({f"detail_branch.{name}": tensor for name, tensor in local_weights.items()})
    bundle = {
        "model_name": MODEL_NAME, "version": 1, "state_dict": state,
        "original_detail": original_detail, "local_dropout": local_checkpoint.get("classifier_dropout", .2),
        "global_architecture": {
            "kernel_sizes": tuple(config["lens_kernel_sizes"]), "expansion_ratio": config["lens_expansion_ratio"],
            "nested_fusion": config["lens_nested_fusion"], "spatial_attention": config["lens_spatial_attention"],
            "dropout": config["classifier_dropout"], "drop_path": config["lens_drop_path"],
        },
        "threshold": deployment["threshold"], "sources": {key: verified[key] for key in ("global", deployment["checkpoint"])},
    }
    pending = output / f"{MODEL_NAME}.pt.pending"
    torch.save(bundle, pending)
    model = load_lens_dr01_hierarchy(pending)
    if (model.threshold != deployment["threshold"] or any(p.requires_grad for p in model.parameters())
            or model.training or any(not torch.equal(value, state[name]) for name, value in model.state_dict().items())):
        raise ValueError("The reloaded hierarchy bundle did not preserve the checkpoint states.")
    pending.rename(output / f"{MODEL_NAME}.pt")


def run(source, output, bundle=False):
    data, verified, digest = load_inputs(source)
    y = data.grade.to_numpy()
    baseline = data.global_label.to_numpy()
    scores = {key: data[f"{key}_probability"].to_numpy() for key in LOCAL_KEYS}
    group = data.patient_id.to_numpy()
    ids = np.arange(len(y))
    predictions = {
        "global": baseline, "soft_nested": data.nested_label.to_numpy(), "soft_fixed": data.B_local17_soft_label.to_numpy(),
        **{f"{key}_{p}": np.empty_like(baseline) for key in LOCAL_KEYS for p in POLICIES},
        **{f"nested_{p}": np.empty_like(baseline) for p in POLICIES},
    }
    policies = []
    folds = list(split(y, group, ids, 5, 42))
    for k, (fit, test) in enumerate(folds, 1):
        if not (data.fold.iloc[test] == k).all() or (data.fold.iloc[fit] == k).any():
            raise ValueError("Regenerated outer fold disagrees with the archived patient assignment.")
        chosen = choose_checkpoints(y, baseline, scores, split(y, group, fit, 3, 42 + k))
        for key in LOCAL_KEYS:
            for policy in POLICIES:
                val = fit_threshold(y[fit], baseline[fit], scores[key][fit], policy)
                labels = decisions(baseline[test], scores[key][test], val)
                name = f"{key}_{policy}"
                predictions[name][test] = labels
                policies.append({"fold": k, "variant": name, "checkpoint": key, "threshold": val})
                if key == chosen[policy]:
                    nested = f"nested_{policy}"
                    predictions[nested][test] = labels
                    policies.append({"fold": k, "variant": nested, "checkpoint": key, "threshold": val})
    for name, result in predictions.items():
        if name.startswith(("local", "nested_")) and np.any((baseline >= 2) & (result != baseline)):
            raise ValueError(f"Hierarchy changed a global DR2–DR4 decision: {name}")
    rows = {name: summarize(y, result, baseline, name) for name, result in predictions.items()}
    fold_metrics = [{"variant": name, "fold": k, **summarize(y[test], result[test], baseline[test], name)}
                    for k, (_, test) in enumerate(folds, 1) for name, result in predictions.items()]
    matrices = {name: confusion(y, result).tolist() for name, result in predictions.items()}
    ranking = {}
    for name, column in (("global", "p0"), ("soft_nested", "nested_p0"), ("soft_fixed", "B_local17_soft_p0")):
        score = 1 - data[column].to_numpy()
        ranking[name] = {"binary_roc_auc_pooled": roc_auc_score(y > 0, score),
                         "binary_pr_auc_pooled": average_precision_score(y > 0, score)}
        if name != "global":
            prior_thresholds = data[f"{'nested' if name == 'soft_nested' else 'B_local17_soft'}_overall_threshold"]
            binary = metrics(confusion(y.clip(0, 1), (score >= prior_thresholds.to_numpy()).astype(int)))
            ranking[name]["previous_binary_threshold_metrics"] = {
                key: binary[key].item() for key in ("tn", "fp", "fn", "tp", "binary_f2", "binary_recall", "specificity")
            }
    chosen = choose_checkpoints(y, baseline, scores, folds)["macro_f1"]
    threshold = fit_threshold(y, baseline, scores[chosen], "macro_f1")
    candidate, reference = rows["nested_macro_f1"], rows["global"]
    deployment = {
        "passes": (candidate["macro_f1"] > reference["macro_f1"] and candidate["dr1_f1"] > reference["dr1_f1"]
                   and candidate["binary_f2"] >= reference["binary_f2"] and candidate["specificity"] >= .90),
        "selection_policy": "macro_f1", "checkpoint": chosen, "threshold": threshold,
        "full_validation_exploratory": summarize(y, decisions(baseline, scores[chosen], threshold), baseline),
        "guard": "Nested macro F1 and DR1 F1 improve; hard binary F2 holds or improves; specificity is at least 90%.",
    }
    output.mkdir(parents=True, exist_ok=False)
    pd.DataFrame.from_dict(rows, orient="index").rename_axis("variant").to_csv(output / "label_metrics.csv")
    pd.DataFrame(fold_metrics).to_csv(output / "fold_metrics.csv", index=False)
    pd.DataFrame(policies).to_csv(output / "fold_thresholds.csv", index=False)
    data[["patient_id", "grade", "fold"]].assign(**predictions).to_csv(output / "decisions.csv.gz", compression="gzip")
    for filename, value in (("confusion_matrices.json", matrices), ("continuous_baselines.json", ranking),
                            ("audit.json", {"models": verified, "split_sha256": digest, "images": len(y),
                                            "patients": int(data.patient_id.nunique()), "routed": int((baseline < 2).sum()),
                                            "deployment": deployment})):
        (output / filename).write_text(json.dumps(value, indent=2), encoding="utf-8")
    if bundle and deployment["passes"]:
        save_bundle(output, verified, deployment)
    print(pd.DataFrame.from_dict(rows, orient="index")[["macro_f1", "dr1_f1", "qwk", "binary_f2", "specificity"]])
    print(json.dumps(deployment, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--bundle", action="store_true", help="Export both frozen branches if the hierarchy passes.")
    args = parser.parse_args()
    method = training_method(task_checkpoint=True, hierarchy=True)
    output = args.output or result_run_directory(method, MODEL_NAME, "hierarchy_768")
    run(resolve_result_path(args.source), output, args.bundle)
