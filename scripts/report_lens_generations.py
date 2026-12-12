"""Fit train-only LensNet probes and summarize validation and activation measurements."""

import argparse
from itertools import pairwise
import json
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, cohen_kappa_score, confusion_matrix, f1_score,
    log_loss, precision_recall_curve, precision_recall_fscore_support, roc_auc_score, roc_curve,
)
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from audit_lens_generations import CASES, OUT, ROOT, add_v2_kd_cases, directory, roster
from benchmark_lens_v2 import profile


REPORT = ROOT / "docs/classification/lensnet_generations"
GRADES = np.arange(5)
CORE = ("tiny", "tiny_f2", "kd", "dual", "v2_60", "cm_59")
STAGES = [f"s{i}" for i in range(1, 5)]
COMBINATIONS = ("s3_gap", "s4_gap", "s34_gap", "all_gap", "fusion", "fusion_s34", "s34_high")
CONTROL_FEATURES = ("s34_gap", "fusion", "embedding")


def metrics(y, probability, *, weights=None):
    pred = probability.argmax(1)
    binary = y[:, None] == GRADES
    auc = roc_auc_score(binary, probability, average=None, sample_weight=weights)
    ap = average_precision_score(binary, probability, average=None, sample_weight=weights)
    return {
        "accuracy": accuracy_score(y, pred, sample_weight=weights),
        "macro_f1": f1_score(y, pred, labels=GRADES, average="macro", sample_weight=weights),
        "qwk": cohen_kappa_score(y, pred, labels=GRADES, weights="quadratic", sample_weight=weights),
        "macro_auc": auc.mean(), "macro_ap": ap.mean(),
        "ce": log_loss(y, probability, labels=GRADES, sample_weight=weights),
    }


def class_rows(y, prob):
    pred = prob.argmax(1)
    precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=GRADES, zero_division=0)
    for k in GRADES:
        yield dict(grade=k, precision=precision[k], recall=recall[k], f1=f1[k], support=support[k],
                   auc=roc_auc_score(y == k, prob[:, k]), ap=average_precision_score(y == k, prob[:, k]))


def adjacent_rows(y, logits):
    for low, high in pairwise(GRADES):
        pair = (y == low) | (y == high)
        target = y[pair] == high
        score = logits[pair, high] - logits[pair, low]
        yield dict(pair=f"{low}-{high}", auc=roc_auc_score(target, score),
                   ap=average_precision_score(target, score),
                   balanced_accuracy_at_zero=((score[target] > 0).mean() + (score[~target] <= 0).mean()) / 2)


def fit(x, y, *evaluation, balanced=True):
    model = LogisticRegression(C=.1, class_weight="balanced" if balanced else None,
                               solver="lbfgs", max_iter=3000, tol=1e-4)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x, y)
    return [model.predict_proba(z) for z in evaluation]


def representation(data, name):
    if name in data.files:
        return data[name]
    parts = {
        "s34_gap": ("s3_gap", "s4_gap"),
        "all_gap": tuple(f"{stage}_gap" for stage in STAGES),
        "fusion_s34": ("fusion", "s3_gap", "s4_gap"),
        "s34_high": ("s3_gap", "s4_gap", "s1_grid", "s2_grid"),
        "high_grid": ("s1_grid", "s2_grid"),
        "attention_minus_gap": ("attention", "gap"),
    }
    if name == "attention_minus_gap":
        return data["attention"] - data["gap"]
    return np.concatenate([data[part] for part in parts[name]], axis=1)


def main_probes(key, train_y, val_y):
    report = []
    spectra = []
    pair_report = []
    predictions = {}
    with np.load(OUT / f"{key}_train.npz") as train, np.load(OUT / f"{key}_val.npz") as val:
        stem = ["stem_pre_gap", "stem_post_gap", "stem_pre_grid", "stem_post_grid"]
        common = stem + [name for stage in STAGES for name in (stage + "_gap", stage + "_grid")]
        common += ["fusion", "embedding", "s34_gap", "all_gap", "s34_high", "high_grid"]
        if "gap" in train.files:
            common += ["gap", "attention", "attention_minus_gap", "fusion_s34"]
            common += [f"{tap}{i}_{pool}" for tap, count in (("proj", 4), ("td", 3))
                       for i in range(1, count + 1) for pool in ("gap", "grid")]
        else:
            common += ["v1_attention1", "v1_attention2"]
        for name in common:
            raw, val_raw = (representation(data, name) for data in (train, val))
            scaler = StandardScaler().fit(raw)
            train_x, val_x = scaler.transform(raw), scaler.transform(val_raw)
            pca = PCA(svd_solver="covariance_eigh").fit(train_x)
            variances = pca.explained_variance_
            raw_variance = np.var(raw, axis=0, dtype=np.float64)
            prob = variances / variances.sum()
            nonzero = prob[prob > 0]
            spectra.append(dict(key=key, feature=name, dim=raw.shape[1], rank_entropy=np.exp(-(nonzero * np.log(nonzero)).sum()),
                                participation_ratio=1 / (prob @ prob), dims90=np.searchsorted(np.cumsum(prob), .9) + 1,
                                variance_48=prob[:48].sum(), variance_96=prob[:96].sum(),
                                mean_rms_train=np.sqrt(np.mean(raw**2, axis=1)).mean(),
                                mean_rms_val=np.sqrt(np.mean(val_raw**2, axis=1)).mean(),
                                relative_mean_shift=np.linalg.norm(val_x.mean(0)) / np.sqrt(raw.shape[1]),
                                mean_channel_sd=np.sqrt(raw_variance).mean()))
            settings = [24, 48] if raw.shape[1] >= 48 else [24]
            if name in COMBINATIONS or name in {"embedding", "gap", "attention", "attention_minus_gap", "td1_gap"}:
                settings += [None]
                if raw.shape[1] >= 96:
                    settings += [96]
            for dim in settings:
                if dim is None:
                    x, z = train_x, val_x
                else:
                    projection = pca.components_[:dim].T
                    x = (train_x - pca.mean_) @ projection
                    z = (val_x - pca.mean_) @ projection
                    projected_scaler = StandardScaler().fit(x)
                    x, z = projected_scaler.transform(x), projected_scaler.transform(z)
                for balanced in ([True, False] if dim == 48 and name in CONTROL_FEATURES else [True]):
                    kind = f"pca{dim}" if dim else "native_dim"
                    identity = dict(key=key, feature=name, dimension=kind, balanced=balanced, dim=x.shape[1])
                    train_prob, val_prob = fit(x, train_y, x, z, balanced=balanced)
                    report.append({**identity, "split": "train_fit", **metrics(train_y, train_prob)})
                    report.append({**identity, "split": "val", **metrics(val_y, val_prob)})
                    if dim == 48 and balanced:
                        predictions[name] = val_prob
                        for item in class_rows(val_y, val_prob):
                            pair_report.append({**identity, "task": "one_vs_rest", **item})
                        for item in adjacent_rows(val_y, np.log(val_prob.clip(1e-12))):
                            pair_report.append({**identity, "task": "grade_adjacent", **item})
                    if balanced and dim == 48:
                        for low, high in (list(pairwise(GRADES)) if name in CONTROL_FEATURES else [(0, 1)]):
                            tr, va = np.isin(train_y, [low, high]), np.isin(val_y, [low, high])
                            _, pair_prob = fit(x[tr], train_y[tr], x[tr], z[va])
                            target = val_y[va] == high
                            pair_report.append({**identity, "task": "pair_probe", "pair": f"{low}-{high}",
                                                "auc": roc_auc_score(target, pair_prob[:, 1]),
                                                "ap": average_precision_score(target, pair_prob[:, 1])})
                        tr, va = train_y >= 2, val_y >= 2
                        _, tail = fit(x[tr], train_y[tr], x[tr], z[va])
                        tail_ap = average_precision_score(val_y[va, None] == GRADES[2:], tail, average=None)
                        pair_report.append({**identity, "task": "dr234_probe", "ap": tail_ap.mean(),
                                            "f1": f1_score(val_y[va], tail.argmax(1) + 2, average="macro"),
                                            "qwk": cohen_kappa_score(val_y[va], tail.argmax(1) + 2, weights="quadratic")})
    for suffix, rows in (("probes", report), ("spectra", spectra), ("probe_classes", pair_report)):
        pd.DataFrame(rows).to_csv(OUT / f"{key}_{suffix}.csv", index=False)
    np.savez(OUT / f"{key}_probe_predictions.npz", **predictions)


def format_stats(x):
    return dict(zip(("p05", "p25", "median", "p75", "p95"), np.quantile(x, [.05, .25, .5, .75, .95]), strict=True)) | {
        "mean": np.mean(x), "sd": np.std(x),
    }


def activation_summary(key, labels):
    rows = []
    for split, y in labels.items():
        with np.load(OUT / f"{key}_{split}.npz") as data:
            names = [name for name in data.files if name.endswith(("_rms", "_samples"))
                     or name.startswith(("gate", "attention_"))]
            extra = {}
            if "gap" in data.files:
                gap, attention = data["gap"], data["attention"]
                norm = lambda x: np.linalg.norm(x, axis=1)
                extra["attention_gap_cosine"] = ((gap * attention).sum(1) / (norm(gap) * norm(attention))).clip(-1, 1)
                extra["attention_gap_relative_difference"] = norm(attention - gap) / norm(gap)
                for i in (1, 2):
                    extra[f"gate{i}_weighted_over_context"] = data[f"gate{i}_weighted_rms"] / data[f"gate{i}_context_rms"]
                    extra[f"gate{i}_weighted_over_lateral"] = data[f"gate{i}_weighted_rms"] / data[f"gate{i}_lateral_rms"]
            for name in names + list(extra):
                values = extra[name] if name in extra else data[name]
                for grade in ("all", *GRADES):
                    x = values if grade == "all" else values[y == grade]
                    rows.append(dict(key=key, split=split, grade=grade, feature=name, **format_stats(x)))
    return rows


def bootstrap_pair(y, patients, a, b, iterations=400):
    _, patient_idx = np.unique(patients, return_inverse=True)
    count = patient_idx.max() + 1
    rng = np.random.default_rng(42)
    changes = {metric: [] for metric in ("macro_ap", "macro_f1", "qwk")}
    target = y[:, None] == GRADES
    predicted = [prob.argmax(1) for prob in (a, b)]
    for _ in range(iterations):
        weights = np.bincount(rng.integers(count, size=count), minlength=count)[patient_idx]
        ap = [average_precision_score(target, p, average="macro", sample_weight=weights) for p in (a, b)]
        f1 = [f1_score(y, p, average="macro", labels=GRADES, sample_weight=weights) for p in predicted]
        qwk = [cohen_kappa_score(y, p, labels=GRADES, weights="quadratic", sample_weight=weights) for p in predicted]
        for values, (first, second) in zip(changes.values(), (ap, f1, qwk), strict=True):
            values.append(first - second)
    return {f"{metric}_{tail}": point for metric, values in changes.items()
            for tail, point in zip(("lo", "hi"), np.quantile(values, [.025, .975]), strict=True)}


def plot_histories(keys):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
    columns = ("train_5class_ce", "val_5class_ce", "val_5class_macro_f1",
               "val_5class_qwk", "val_binary_pr_auc", "learning_rate")
    histories = []
    additional = {
        "kd": ("kd_ce",), "dual": ("dual_ce", "dual_macro"),
        "v2_60": ("v2_39", "v2_51"), "cm_59": ("cm_42", "cm_47", "cm_62"),
    }
    for key in keys:
        frame = pd.read_csv(directory(key) / "history.csv")
        artifact = json.loads((OUT / f"{key}.json").read_text())
        other_epochs = [
            json.loads((OUT / f"{other}.json").read_text())["epoch"]
            for other in additional.get(key, ()) if (OUT / f"{other}_val.npz").is_file()
        ]
        histories.append(pd.concat((frame, pd.Series(key, name="model", index=frame.index)), axis=1))
        for ax, column in zip(axes.flat, columns, strict=True):
            if column not in frame:
                continue
            line, = ax.plot(frame.epoch, frame[column], label=key, linewidth=1.35)
            epoch = artifact["epoch"]
            ax.scatter(epoch, frame.loc[frame.epoch == epoch, column], color=line.get_color(), s=13)
            extra = frame.loc[frame.epoch.isin(other_epochs)]
            ax.scatter(extra.epoch, extra[column], edgecolor=line.get_color(), facecolor="none", s=16)
            ax.set(title=column, xlabel="Epoka")
            ax.grid(alpha=.22)
    for ax in axes.flat:
        ax.axvline(44.5, color="gray", alpha=.55, linestyle="--", linewidth=1)
    axes.flat[0].legend(fontsize=8, ncol=2)
    fig.savefig(REPORT / "learning.svg")
    plt.close(fig)
    pd.concat(histories, ignore_index=True).to_csv(REPORT / "learning_history.csv", index=False)


def plot_native(matrices, classes):
    keys = [key for key in CORE if key in matrices]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
    for key, ax in zip(keys, axes.flat):
        cm = np.asarray(matrices[key])
        normalized = cm / cm.sum(1, keepdims=True)
        ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
        ax.set(title=key, xlabel="Predykcja", ylabel="Etykieta", xticks=GRADES, yticks=GRADES)
        for i, j in np.ndindex(cm.shape):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if normalized[i, j] > .60 else "black")
    fig.savefig(REPORT / "confusion.svg")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for ax, metric in zip(axes, ("auc", "ap", "f1"), strict=True):
        for key in keys:
            part = classes[classes.key == key]
            ax.plot(part.grade, part[metric], "o-", label=key)
        ax.set(title=metric.upper(), xticks=GRADES, xticklabels=[f"DR{k}" for k in GRADES], ylim=(0, 1))
        ax.grid(alpha=.22)
    axes[0].legend(fontsize=8)
    fig.savefig(REPORT / "classes.svg")
    plt.close(fig)


def plot_probes(probes):
    selected = probes[(probes.split == "val") & (probes.dimension == "pca48") & probes.balanced]
    features = ["s1_gap", "s2_gap", "s3_gap", "s4_gap", "proj3_gap", "proj4_gap", "td3_gap",
                "td2_gap", "td1_gap", "gap", "attention", "embedding", "fusion", "s34_gap", "all_gap", "fusion_s34", "s34_high"]
    keys = [key for key in ("tiny_f2", "kd", "cm_47", "cm_59", "cm_62", "v2_39", "v2_51", "v2_60")
            if key in selected.key.unique()]
    fig, axes = plt.subplots(1, 2, figsize=(17, 7), layout="constrained")
    for ax, metric in zip(axes, ("macro_ap", "macro_f1"), strict=True):
        mat = selected.pivot(index="key", columns="feature", values=metric).reindex(index=keys, columns=features)
        rendered = ax.imshow(mat, aspect="auto", cmap="viridis")
        ax.set(title=f"{metric} · PCA 48", xticks=range(len(features)), yticks=range(len(keys)), yticklabels=keys)
        ax.set_xticklabels(features, rotation=65, ha="right")
        for i, j in np.ndindex(mat.shape):
            if np.isfinite(mat.iat[i, j]):
                color = "black" if rendered.norm(mat.iat[i, j]) > .64 else "white"
                ax.text(j, i, f"{mat.iat[i, j]:.2f}", ha="center", va="center", fontsize=7, color=color)
    fig.savefig(REPORT / "probes.svg")
    plt.close(fig)
    keys = [key for key in keys if key.startswith("v2_")]
    if not keys:
        return
    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    for index, key in enumerate(keys):
        with np.load(OUT / f"{key}_val.npz") as npz:
            for gate in ("gate1_samples", "gate2_samples"):
                axes[0, index].hist(npz[gate].ravel(), bins=np.linspace(0, 2, 51), density=True, histtype="step", label=gate)
            axes[0, index].set(title=key, xlabel="Waga kontekstu", ylabel="Gęstość")
            axes[0, index].legend(fontsize=8)
            average_map = npz["attention_maps"].mean(0).reshape(8, 8)
        im = axes[1, index].imshow(average_map, cmap="magma")
        axes[1, index].set(title="Średnia masa uwagi · walidacja")
        fig.colorbar(im, ax=axes[1, index])
    fig.savefig(REPORT / "gates_attention.svg")
    plt.close(fig)


def native_analysis(keys, val):
    y = val.level.to_numpy()
    predictions = {}
    native, classes, adjacent, matrices = [], [], [], {}
    quality = []
    sources = []
    val = val.assign(p_reject=pd.to_numeric(val.p_reject, errors="coerce"))
    val["reject_band"] = pd.cut(val.p_reject, [-np.inf, .1, .3, .5, np.inf], right=False)
    for key in keys:
        artifact = json.loads((OUT / f"{key}.json").read_text())
        with np.load(OUT / f"{key}_val.npz") as data:
            np.testing.assert_array_equal(data["images"], val.image)
            logits = data["logits"]
        probability = softmax(logits, axis=1).astype(np.float64)
        probability /= probability.sum(1, keepdims=True)
        pred = probability.argmax(1)
        sources.append(dict(key=key, epoch=artifact["epoch"], checkpoint=str(
            (directory(key) / CASES[key][2]).relative_to(ROOT)
        ), sha256=artifact["sha256"], manifest_sha256=artifact["manifest_sha256"]))
        predictions[key] = probability
        row = dict(key=key, epoch=artifact["epoch"], **metrics(y, probability), parameters=artifact["parameters"])
        row.update(artifact["saved_metrics"])
        native.append(row)
        classes.extend(dict(key=key, **item) for item in class_rows(y, probability))
        adjacent.extend(dict(key=key, **item) for item in adjacent_rows(y, logits))
        matrices[key] = confusion_matrix(y, pred, labels=GRADES).tolist()
        for field in ("eyeq_quality", "reject_band"):
            for group, part in val.groupby(field, observed=True, dropna=False):
                for grade in ("all", *GRADES):
                    idx = part.index if grade == "all" else part.index[part.level == grade]
                    if len(idx):
                        quality.append(dict(key=key, source=field, group=group, grade=grade,
                                            n=len(idx), error_rate=(pred[idx] != y[idx]).mean(),
                                            severe_error_rate=(np.abs(pred[idx] - y[idx]) >= 2).mean()))
    classes = pd.DataFrame(classes)
    for suffix, data in (("checkpoints", native), ("classes", classes), ("adjacent", adjacent), ("quality", quality)):
        pd.DataFrame(data).to_csv(REPORT / f"{suffix}.csv", index=False)
    (REPORT / "confusion.json").write_text(json.dumps(matrices, indent=2), encoding="utf-8")
    pd.DataFrame(sources).to_csv(REPORT / "checkpoint_manifest.csv", index=False)
    plot_native(matrices, classes)
    disagreement, samples = [], []
    if "v2_60" in predictions:
        new = predictions["v2_60"].argmax(1)
        for other in ("tiny", "tiny_f2", "kd", "cm_59"):
            if other not in predictions:
                continue
            old = predictions[other].argmax(1)
            for grade in GRADES:
                for category, mask in {
                    "v1_only": (old == y) & (new != y), "v2_only": (old != y) & (new == y),
                    "both_correct": (old == y) & (new == y), "both_wrong": (old != y) & (new != y),
                }.items():
                    selection = (y == grade) & mask
                    disagreement.append(dict(v1=other, grade=grade, category=category, n=selection.sum()))
                    if category in ("v1_only", "v2_only"):
                        samples.append(val.loc[selection, ["image", "patient_id", "level", "eyeq_quality", "p_reject"]]
                                       .assign(v1=other, group=category, pred_v1=old[selection], pred_v2=new[selection]))
    pd.DataFrame(disagreement).to_csv(REPORT / "disagreement.csv", index=False)
    if samples:
        pd.concat(samples, ignore_index=True).to_csv(OUT / "disagreement_cases.csv", index=False)
    return predictions


def plot_roc_pr(y, native):
    fig, axes = plt.subplots(2, 5, figsize=(18, 7), layout="constrained")
    for label in GRADES:
        target = y == label
        top, bottom = axes[:, label]
        for key in ("tiny_f2", "kd_ce", "dual_macro", "v2_60", "cm_59"):
            if key not in native:
                continue
            score = native[key][:, label]
            fpr, tpr, _ = roc_curve(target, score)
            precision, recall, _ = precision_recall_curve(target, score)
            line, = top.plot(fpr, tpr, label=key)
            bottom.plot(recall, precision, color=line.get_color())
        top.plot([0, 1], [0, 1], "--", color="gray", alpha=.5)
        bottom.axhline(target.mean(), ls="--", color="gray", alpha=.5)
        top.set(title=f"ROC · DR{label}", xlabel="FPR", ylabel="TPR")
        bottom.set(title=f"PR · DR{label}", xlabel="Recall", ylabel="Precision")
    axes[0, 0].legend(fontsize=8, loc="lower right")
    fig.savefig(REPORT / "roc_pr.svg")
    plt.close(fig)


def interventions(labels):
    scores, by_class = [], []
    for key in ("v2_39", "v2_51", "v2_60"):
        path = OUT / f"{key}_interventions_val.npz"
        if not path.exists():
            continue
        with np.load(path) as data, np.load(OUT / f"{key}_val.npz") as reference:
            np.testing.assert_array_equal(data["images"], reference["images"])
            np.testing.assert_array_equal(data["checkpoint_sha256"], reference["checkpoint_sha256"])
            np.testing.assert_allclose(data["native"], reference["logits"], atol=1e-6, rtol=0)
            original = data["native"].argmax(1)
            for kind in ("native", "constant_one", "image_mean", "no_context_gate1",
                         "no_context_gate2", "no_context", "uniform_attention"):
                p = softmax(data[kind].astype(np.float64), axis=1)
                scores.append(dict(key=key, intervention=kind, **metrics(labels, p),
                                   changed_rate=(p.argmax(1) != original).mean()))
                by_class.extend(dict(key=key, intervention=kind, **row) for row in class_rows(labels, p))
    if scores:
        pd.DataFrame(scores).to_csv(REPORT / "interventions.csv", index=False)
        pd.DataFrame(by_class).to_csv(REPORT / "interventions_classes.csv", index=False)


def summarize(keys, rows, bootstrap):
    labels = {split: np.asarray([int(row["level"]) for row in group]) for split, group in rows.items()}
    val = pd.DataFrame(rows["val"]).assign(level=labels["val"])
    native = native_analysis(keys, val)
    if {"v2_60", "cm_59"} <= set(keys):
        configs = {key: json.loads((directory(key) / "config.json").read_bytes()) for key in CORE}
        v2, matched = configs["v2_60"], configs["cm_59"]
        differences = {name: {"v2": v2.get(name), "capacity_matched": matched.get(name)}
                       for name in sorted(v2.keys() | matched.keys()) if name != "training" and v2.get(name) != matched.get(name)}
        differences["training"] = {
            name: {"v2": v2["training"].get(name), "capacity_matched": matched["training"].get(name)}
            for name in sorted(v2["training"].keys() | matched["training"].keys())
            if v2["training"].get(name) != matched["training"].get(name)
        }
        (REPORT / "configuration_diff.json").write_text(json.dumps(differences, indent=2) + "\n", encoding="utf-8")
        costs = []
        for name in ("lens_tiny", "lens_v2_tiny", "lens_v1_capacity_matched"):
            result = profile(name)
            for part in ("total", *result["groups"]):
                group = result if part == "total" else result["groups"][part]
                costs.append(dict(model=name, part=part, parameters=group["params"], macs=group["macs"]))
        pd.DataFrame(costs).to_csv(REPORT / "architecture_cost.csv", index=False)
    plot_roc_pr(labels["val"], native)
    interventions(labels["val"])
    plot_histories([key for key in CORE if key in keys])
    probe_keys = [key for key in keys if (OUT / f"{key}_probes.csv").exists()]
    if not probe_keys:
        return
    probes = pd.concat([pd.read_csv(OUT / f"{key}_probes.csv") for key in probe_keys], ignore_index=True)
    probes.to_csv(REPORT / "probes.csv", index=False)
    for name in ("spectra", "probe_classes"):
        pd.concat([pd.read_csv(OUT / f"{key}_{name}.csv") for key in probe_keys],
                  ignore_index=True).to_csv(REPORT / f"{name}.csv", index=False)
    activations = pd.DataFrame([row for key in probe_keys for row in activation_summary(key, labels)])
    activations.to_csv(REPORT / "activations.csv", index=False)
    plot_probes(probes)
    train_results = []
    for key in probe_keys:
        with np.load(OUT / f"{key}_train.npz") as cache:
            p = softmax(cache["logits"].astype(np.float64), axis=1)
        for split, probabilities in (("train", p), ("val", native[key])):
            train_results.append(dict(key=key, split=split, **metrics(labels[split], probabilities)))
    pd.DataFrame(train_results).to_csv(REPORT / "native_train_val.csv", index=False)
    if bootstrap:
        comparisons = []
        patient = val.patient_id.to_numpy()
        for a, b in (("v2_60", "cm_59"), ("v2_60", "tiny_f2"), ("v2_60", "kd_ce"), ("v2_60", "dual_macro")):
            if a in native and b in native:
                comparisons.append(dict(scope="native", a=a, b=b, **bootstrap_pair(labels["val"], patient, native[a], native[b])))
        if "v2_60" in probe_keys:
            with np.load(OUT / "v2_60_probe_predictions.npz") as data:
                for a, b in (("proj3_gap", "s3_gap"), ("proj4_gap", "s4_gap"), ("td3_gap", "proj3_gap"),
                             ("td1_gap", "td3_gap"), ("fusion", "gap"), ("attention", "gap"),
                             ("s34_gap", "fusion"), ("fusion_s34", "fusion"), ("s34_high", "s34_gap"),
                             ("embedding", "fusion")):
                    comparisons.append(dict(scope="v2_60/pca48", a=a, b=b,
                                            **bootstrap_pair(labels["val"], patient, data[a], data[b])))
        pd.DataFrame(comparisons).to_csv(REPORT / "paired_patient_bootstrap.csv", index=False)


def compare_v2_kd(run, keys):
    features = {"s1_gap", "s2_gap", "s3_gap", "s4_gap", "embedding"}
    destination = OUT / "comparisons" / run.name
    result = []
    for key in keys:
        table = pd.read_csv(OUT / f"{key}_probes.csv")
        checkpoint = json.loads((OUT / f"{key}.json").read_text(encoding="utf-8"))
        matched = table.feature.isin(features) & table.dimension.eq("pca48") & table.balanced
        result.append(table.loc[matched].assign(epoch=checkpoint["epoch"], checkpoint_sha256=checkpoint["sha256"]))
    destination.mkdir(parents=True, exist_ok=True)
    pd.concat(result, ignore_index=True).to_csv(destination / "probe_comparison.csv", index=False)
    print(destination / "probe_comparison.csv", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", nargs="*", choices=tuple(CASES))
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--bootstrap", action="store_true")
    parser.add_argument("--v2-kd-run", type=Path, help="Compare V2 KD snapshots against the archived V2 CE and V1 KD probes.")
    args = parser.parse_args()
    rows = roster()
    labels = [np.asarray([int(row["level"]) for row in rows[split]]) for split in ("train", "val")]
    REPORT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=4):
        if args.v2_kd_run:
            keys = ["v2_39", "v2_51", "v2_60", "kd", *add_v2_kd_cases(args.v2_kd_run)]
            for key in keys:
                if not (OUT / f"{key}_probes.csv").is_file():
                    if not all((OUT / f"{key}_{split}.npz").is_file() for split in ("train", "val")):
                        parser.error(f"Extract train and validation features for {key} before comparing.")
                    print(f"Fitting frozen probes for {key}", flush=True)
                    main_probes(key, *labels)
            compare_v2_kd(directory(keys[-1]), keys)
            return
        if args.probe is not None:
            for key in args.probe or CASES:
                if CASES[key][3] and (OUT / f"{key}_train.npz").exists() and not (OUT / f"{key}_probes.csv").exists():
                    print(f"Fitting frozen probes for {key}", flush=True)
                    main_probes(key, *labels)
        if args.report:
            available = [key for key in CASES if (OUT / f"{key}_val.npz").exists()]
            summarize(available, rows, args.bootstrap)


if __name__ == "__main__":
    main()
