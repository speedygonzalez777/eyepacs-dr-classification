"""Compare 768 and 1024 Lens hierarchies on the same patient-level validation folds."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from compare_lens_dr01_hierarchy import (
    LOCAL_KEYS, POLICIES, choose_checkpoints, confusion, decisions, fit_threshold, load_inputs, metrics, split, summarize,
)
from complete_lens_dr01_hierarchy_metrics import soft_scores, split_mass
from src.classification.binary_operating_points import binary_operating_metrics, optimize_binary_threshold


def align(path, frame, partial=None):
    seen = pd.read_csv(path, dtype={"image": str}, float_precision="round_trip").set_index("image")
    wanted = frame.index if partial is None else frame.index[partial]
    if not seen.index.is_unique or set(seen.index) != set(wanted) or not np.isfinite(seen.to_numpy()).all():
        raise ValueError(f"{path} does not match the expected cohort.")
    return seen.reindex(frame.index)


def rows_from(directory, cohort, frame):
    route = frame.global_label.lt(2)
    if cohort == "val":
        route |= frame.grade.lt(2)
    return frame.join(align(directory / f"{cohort}_dual.csv.gz", frame)).join(
        align(directory / f"{cohort}_detail.csv.gz", frame, route),
    )


def score(y, outcome, p, reference, q=None):
    ranked = soft_scores(y, p)
    binary = binary_operating_metrics(y > 0, outcome > 0, .5)
    pair = y < 2
    conditional = p[:, 1] / np.maximum(p[:, :2].sum(1), np.finfo(float).tiny)
    labels = summarize(y, outcome, reference)
    return {
        **labels, "val_nll": ranked["NLL"], "roc_auc": ranked["ROC-AUC"], "pr_auc": ranked["PR-AUC"],
        **{f"binary_{k}": value for k, value in binary.items() if k != "threshold"},
        "dr01_pair_roc_auc": roc_auc_score(y[pair], conditional[pair]),
        "dr01_pair_pr_auc": average_precision_score(y[pair], conditional[pair]),
        "dr01_dr_roc_auc": roc_auc_score(y[pair], 1 - p[pair, 0]),
        "dr01_dr_pr_auc": average_precision_score(y[pair], 1 - p[pair, 0]),
        **({
            "specialist_roc_auc": roc_auc_score(y[pair], q[pair]),
            "specialist_pr_auc": average_precision_score(y[pair], q[pair]),
        } if q is not None else {}),
    }


def transition(y, before, after):
    return {
        "corrected_vs_768": int(((before != y) & (after == y)).sum()),
        "new_errors_vs_768": int(((before == y) & (after != y)).sum()),
        "dr1_to_0_corrected_vs_768": int(((y == 1) & (before == 0) & (after == 1)).sum()),
        "new_dr0_to_1_vs_768": int(((y == 0) & (before != 1) & (after == 1)).sum()),
    }


def paired_intervals(y, groups, before, after, samples=1200):
    patients, inverse = np.unique(groups, return_inverse=True)
    matrices = np.zeros((2, len(patients), 5, 5), dtype=np.int64)
    for i, labels in enumerate((before, after)):
        np.add.at(matrices[i], (inverse, y, labels), 1)
    rng = np.random.default_rng(42)
    effects = np.empty((samples, 3))
    for i in range(samples):
        selection = rng.integers(len(patients), size=len(patients))
        value = metrics(matrices[:, selection].sum(axis=1))
        effects[i] = [np.diff(value["macro_f1"])[0], np.diff(value["f1"][:, 1])[0], np.diff(value["binary_f2"])[0]]
    return {key: np.quantile(effects[:, col], [.025, .975]).tolist()
            for col, key in enumerate(("macro_f1", "dr1_f1", "binary_f2"))}


def evaluate_resolution(y, g, p, groups, pools, folds, full_choices, bounds):
    configs = {f"{key}_{policy}": (key, policy) for key in pools for policy in POLICIES}
    nested = {f"nested_{policy}": (None, policy) for policy in POLICIES}
    out = {}
    for name in (*configs, *nested):
        out[name] = {"labels": np.empty(len(y), dtype=int), "q": np.empty(len(y)),
                     "checkpoint": np.empty(len(y), dtype=object)}
    for k, (fit, test) in enumerate(folds, 1):
        winners = choose_checkpoints(y, g, pools, split(y, groups, fit, 3, 42 + k))
        for name, (key, policy) in {**configs, **nested}.items():
            key = key or winners[policy]
            q = pools[key]
            threshold = fit_threshold(y[fit], g[fit], q[fit], policy)
            chunk = out[name]
            chunk["labels"][test] = decisions(g[test], q[test], threshold)
            chunk["q"][test] = q[test]
            chunk["checkpoint"][test] = key
            bounds.append({"protocol": "oof", "variant": name, "fold": k, "checkpoint": key,
                           "threshold": threshold, "fit_patients": len(set(groups[fit])), "val_patients": len(set(groups[test]))})
    for value in out.values():
        value["p"] = split_mass(p, g < 2, value["q"])
        if np.any((g >= 2) & (g != value["labels"])) or not np.array_equal(value["p"][:, 2:], p[:, 2:]):
            raise ValueError("The hierarchy changed a preserved global decision or probability.")
    exploratory = {}
    for name, (key, policy) in {**configs, **nested}.items():
        key = key or full_choices[policy]
        q = pools[key]
        threshold = fit_threshold(y, g, q, policy)
        exploratory[name] = {"labels": decisions(g, q, threshold), "p": split_mass(p, g < 2, q), "q": q,
                             "checkpoint": np.repeat(key, len(y))}
        bounds.append({"protocol": "exploratory_full_validation", "variant": name, "fold": 0, "checkpoint": key,
                       "threshold": threshold, "fit_patients": len(set(groups)), "val_patients": len(set(groups))})
    return out, exploratory


def paired_overlap(y, g, local, folds, pools):
    pair = y < 2
    result = []
    for target in (.5, .90, .95):
        gd, ld = np.zeros(len(y), dtype=bool), np.zeros(len(y), dtype=bool)
        for fit, test in folds:
            fit = fit[pair[fit]]
            test = test[pair[test]]
            key = local["checkpoint"][test[0]]
            l = pools[key]
            thresholds = [
                .5 if target == .5 else optimize_binary_threshold(y[fit], q[fit], objective="recall",
                                                                  min_specificity=target)["threshold"]
                for q in (g, l)
            ]
            gd[test], ld[test] = g[test] >= thresholds[0], l[test] >= thresholds[1]
        for grade in (0, 1):
            use = y == grade
            correct_g, correct_l = gd[use] == grade, ld[use] == grade
            result.append({
                "policy": "fixed_05" if target == .5 else f"spec_{target}",
                "grade": grade, "both": int((correct_g & correct_l).sum()), "global_only": int((correct_g & ~correct_l).sum()),
                "local_only": int((~correct_g & correct_l).sum()), "neither": int((~correct_g & ~correct_l).sum()),
                "oracle": float((correct_g | correct_l).mean()),
                "global_specificity": float((~gd[y == 0]).mean()), "local_specificity": float((~ld[y == 0]).mean()),
            })
    return result


def figures(directory, y, plotted):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, axis = plt.subplots(2, 2, figsize=(10, 7.5), layout="constrained")
    for j, pair in enumerate((np.ones(len(y), dtype=bool), y < 2)):
        for name, result in plotted.items():
            p = result["p"][pair]
            rank = (p[:, 1] / np.maximum(p[:, :2].sum(1), np.finfo(float).tiny)) if j else (1 - p[:, 0])
            a, b, _ = roc_curve(y[pair] > 0, rank)
            axis[j, 0].plot(a, b, label=name)
            a, b, _ = precision_recall_curve(y[pair] > 0, rank)
            axis[j, 1].plot(b, a, label=name)
        suffix = "DR0/DR1" if j else "DR0 kontra DR1–DR4"
        axis[j, 0].set(title=f"ROC · {suffix}", xlabel="False positive rate", ylabel="Recall")
        axis[j, 1].set(title=f"PR · {suffix}", xlabel="Recall", ylabel="Precision")
    axis[0, 1].legend(frameon=False, fontsize=8)
    fig.savefig(directory / "roc-pr.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(8, 8), layout="constrained")
    for ax, (name, value) in zip(axes.flat, plotted.items(), strict=True):
        matrix = confusion(y, value["labels"])
        ax.imshow(matrix, cmap="Blues", norm=matplotlib.colors.AsinhNorm())
        for i in range(5):
            for j in range(5):
                ax.text(j, i, matrix[i, j], ha="center", va="center", color="white" if matrix[i, j] > 130 else "black")
        ax.set(title=name, xlabel="Klasa przewidziana", ylabel="Klasa rzeczywista", xticks=range(5), yticks=range(5))
    fig.savefig(directory / "macierze.png", dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for ax, (name, value) in zip(axes, list(plotted.items())[-2:], strict=True):
        for grade, color in ((0, "#36778e"), (1, "#ba543a")):
            ax.hist(value["q"][y == grade], bins=30, range=(0, 1), density=True, histtype="stepfilled",
                    alpha=.55, label=f"DR{grade}", color=color)
        ax.set(title=name, xlabel="P(DR1) specjalisty", ylabel="Gęstość")
        ax.legend(frameon=False)
    fig.savefig(directory / "rozklady.png", dpi=140)
    plt.close(fig)
    colors = ("#617085", "#8d7f58", "#457e91", "#318b74")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    summaries = [score(y, value["labels"], value["p"], plotted["LensNet-Tiny"]["labels"])
                 for value in plotted.values()]
    for ax, measures in zip(axes, ((("macro_f1", "Macro F1"), ("dr1_f1", "F1 DR1"), ("qwk", "QWK")),
                                   (("binary_f2", "F2 binarne"), ("accuracy", "Accuracy 5 klas"), ("roc_auc", "ROC-AUC"))),
                            strict=True):
        x = np.arange(len(measures), dtype=float)
        for i, (name, row) in enumerate(zip(plotted, summaries, strict=True)):
            ax.bar(x + (i - 1.5) * .19, [row[key] for key, _ in measures], .19, label=name, color=colors[i])
        ax.set(xticks=x, xticklabels=[title for _, title in measures], ylim=(0, 1))
    axes[-1].legend(frameon=False, fontsize=8)
    fig.savefig(directory / "porownanie.png", dpi=140)
    plt.close(fig)


def evaluate(source, old_directory, train_archive, output, train_ready=False):
    val, _, _ = load_inputs(source)
    val = rows_from(output, "val", val)
    y = val.grade.to_numpy()
    groups = val.patient_id.to_numpy()
    g = val.global_label.to_numpy()
    p = val[[f"p{i}" for i in range(5)]].to_numpy()
    dual_p = val[[f"dual_p{i}" for i in range(5)]].to_numpy()
    folds = list(split(y, groups, np.arange(len(y)), 5, 42))
    if any(not val.fold.iloc[test].eq(k).all() for k, (_, test) in enumerate(folds, 1)):
        raise ValueError("Refolded patients differ from the archived assignments.")
    new_keys = tuple(sorted(c.removesuffix("_probability") for c in val if c.startswith("ep") and c.endswith("_probability")))
    roster = {"768": LOCAL_KEYS, "1024": new_keys}
    train_results = {}
    if train_ready:
        train = pd.read_csv(train_archive / "train_predictions.csv.gz", dtype={"image": str, "patient_id": str},
                            float_precision="round_trip").set_index("image")
        train = rows_from(output, "train", train)
        if (output / "train_detail_768_missing.csv.gz").is_file():
            train = train.join(align(output / "train_detail_768_missing.csv.gz", train, train.global_label.lt(2)))
        ty, tp = train.grade.to_numpy(), train[[f"p{i}" for i in range(5)]].to_numpy()
        train_results = {"global": soft_scores(ty, tp), "original_dual": soft_scores(ty, train[[f"dual_p{i}" for i in range(5)]].to_numpy())}
        for key in (*LOCAL_KEYS, *new_keys):
            if f"{key}_probability" in train:
                train_results[key] = soft_scores(ty, split_mass(tp, train.global_label.to_numpy() < 2,
                                                                train[f"{key}_probability"].to_numpy()))
    paths = {}
    tables, matrices, thresholds, overlap, prediction_rows = [], {}, [], [], []
    previous = pd.read_csv(old_directory / "decisions.csv.gz", dtype={"image": str}).set_index("image").reindex(val.index)
    core = {"global": {"labels": g, "p": p}, "original_dual": {"labels": dual_p.argmax(1), "p": dual_p}}
    for name, v in core.items():
        metric = score(y, v["labels"], v["p"], g)
        metric["local_fraction"] = float(name == "original_dual")
        tables.append({"protocol": "reference", "resolution": name, "variant": name, **metric,
                       "train_nll": train_results.get(name, {}).get("NLL")})
        matrices[name] = confusion(y, v["labels"]).tolist()
    global_q = val.global_dr01_probability.to_numpy()
    for resolution, candidates in roster.items():
        pools = {key: val[f"{key}_probability"].to_numpy() for key in candidates}
        chosen = choose_checkpoints(y, g, pools, folds)
        bounds = []
        nested, exploratory = evaluate_resolution(y, g, p, groups, pools, folds, chosen, bounds)
        paths[resolution] = (nested, exploratory, chosen)
        thresholds.extend({"resolution": resolution, **row} for row in bounds)
        overlap.extend({"resolution": resolution, **row}
                       for row in paired_overlap(y, global_q, nested["nested_fixed_05"], folds, pools))
        for protocol, curves in (("oof", nested), ("exploratory", exploratory)):
            for name, v in curves.items():
                if resolution == "768" and protocol == "oof" and name.startswith("nested_"):
                    if not np.array_equal(v["labels"], previous[name].to_numpy()):
                        raise ValueError(f"768 {name} differs from its archived decisions.")
                measure = score(y, v["labels"], v["p"], g, v["q"])
                if resolution == "1024":
                    old_curves = paths["768"][1 if protocol == "exploratory" else 0]
                    policy = name.partition("_")[2]
                    counterpart = old_curves[f"nested_{policy}"]
                    measure.update(transition(y, counterpart["labels"], v["labels"]))
                keys = [v["checkpoint"][test[0]] for _, test in folds]
                if all(key in train_results for key in keys):
                    measure["train_nll"] = float(np.mean([train_results[key]["NLL"] for key in keys]))
                recorded = "fixed_checkpoint_threshold" if protocol == "oof" and name.endswith("fixed_05") and not name.startswith("nested_") else protocol
                tables.append({"protocol": recorded, "resolution": resolution, "variant": name, **measure})
                matrices[f"{protocol}:{resolution}:{name}"] = confusion(y, v["labels"]).tolist()
                if protocol == "oof" and name.startswith("nested_"):
                    frame = pd.DataFrame(v["p"], columns=[f"p{i}" for i in range(5)], index=val.index)
                    frame["label"], frame["q"], frame["checkpoint"] = v["labels"], v["q"], v["checkpoint"]
                    frame["resolution"], frame["variant"] = resolution, name
                    prediction_rows.append(frame.join(val[["patient_id", "grade", "fold", "global_label"]]))
    summary = pd.DataFrame(tables)
    main_rows = summary.loc[summary.protocol.eq("oof") & summary.variant.isin(("nested_fixed_05", "nested_macro_f1"))]
    before = main_rows.loc[main_rows.resolution.eq("768")].set_index("variant")
    after = main_rows.loc[main_rows.resolution.eq("1024")].set_index("variant")
    gains = after[["macro_f1", "dr1_f1", "qwk", "binary_f2"]] - before[["macro_f1", "dr1_f1", "qwk", "binary_f2"]]
    passing = gains.loc[(gains.macro_f1 > 0) & (gains.dr1_f1 > 0) & (gains.qwk >= -.005) & (after.specificity >= .90)]
    selected = "nested_fixed_05" if "nested_fixed_05" in passing.index else "nested_macro_f1"
    if len(passing) == 2 and after.loc["nested_macro_f1", "macro_f1"] > after.loc["nested_fixed_05", "macro_f1"] + .002:
        selected = "nested_macro_f1"
    fit = next(row for row in thresholds if row["resolution"] == "1024" and row["variant"] == selected
               and row["protocol"] == "exploratory_full_validation")
    route_counts = {f"DR{i}": {"total": int((y == i).sum()), "routed": int(((y == i) & (g < 2)).sum())}
                    for i in range(5)}
    intervals = {
        policy: paired_intervals(y, groups, paths["768"][0][policy]["labels"], paths["1024"][0][policy]["labels"])
        for policy in ("nested_fixed_05", "nested_macro_f1")
    }
    summary.to_csv(output / "comparison_metrics.csv", index=False)
    pd.DataFrame(thresholds).to_csv(output / "fold_thresholds.csv", index=False)
    pd.DataFrame(overlap).to_csv(output / "complementarity.csv", index=False)
    routed_high = val.loc[val.grade.ge(2) & val.global_label.lt(2), ["patient_id", "grade", "fold", "global_label"]].copy()
    for resolution in roster:
        routed_high[f"label_{resolution}"] = paths[resolution][0]["nested_fixed_05"]["labels"][val.index.get_indexer(routed_high.index)]
    routed_high.to_csv(output / "routed_dr2_dr4.csv")
    pd.concat(prediction_rows).to_csv(output / "oof_probabilities.csv.gz", compression="gzip")
    (output / "confusion_matrices.json").write_text(json.dumps(matrices, indent=2))
    (output / "decision.json").write_text(json.dumps({
        "deployment_pass": not passing.empty, "policy": selected, "checkpoint": fit["checkpoint"], "threshold": fit["threshold"],
        "route_counts": route_counts, "train_estimates": train_results,
        "paired_patient_bootstrap_95ci": intervals,
        "deployed_comparison_to_768_ep17_at_point5": transition(
            y, paths["768"][0]["local17_fixed_05"]["labels"], paths["1024"][1][selected]["labels"],
        ),
        "guard": "Positive OOF Macro F1 and DR1 F1, QWK drop at most .005, observed specificity at least .90; prefer fixed .5 for near ties.",
    }, indent=2))
    archive = json.loads((output / "source_models.json").read_text())
    study = []
    pair = y < 2
    for key in new_keys:
        q = val.loc[pair, f"{key}_probability"].to_numpy()
        targets = y[pair]
        for record in archive["specialists"][key]:
            logged = record["metrics"]
            study.append({
                "epoch": record["epoch"], "saved_as": record["policy"],
                "logged_train_unweighted_bce": logged["train_unweighted_bce"],
                "logged_val_unweighted_bce": logged["val_unweighted_bce"],
                "logged_val_dr01_roc_auc": logged["val_dr01_roc_auc"], "logged_val_dr01_pr_auc": logged["val_dr01_pr_auc"],
                "logged_val_tuned_f2": logged["val_binary_tuned_f2"],
                "logged_val_recall_at_95_specificity": logged["val_binary_spec95_recall"],
                "replay_val_roc_auc": roc_auc_score(targets, q), "replay_val_pr_auc": average_precision_score(targets, q),
                "replay_val_bce": -float(np.log(np.maximum(np.where(targets, q, 1 - q), np.finfo(float).tiny)).mean()),
            })
    pd.DataFrame(study).to_csv(output / "checkpoint_metrics.csv", index=False)
    figures(output, y, {**{"LensNet-Tiny": core["global"], "Dual ep. 56": core["original_dual"]},
                        **{f"Hierarchia {size}": paths[size][0]["nested_fixed_05"] for size in roster}})
    print(summary.loc[summary.protocol.eq("reference") | (summary.protocol.eq("oof") & summary.variant.str.startswith("nested_")),
                      ["protocol", "resolution", "variant", "macro_f1", "dr1_f1", "binary_f2", "specificity", "val_nll"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "previous_hierarchy", "train_archive", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--train-ready", action="store_true")
    args = parser.parse_args()
    from src.classification.result_paths import resolve_result_path

    evaluate(*(resolve_result_path(path) for path in
               (args.source, args.previous_hierarchy, args.train_archive, args.output)), args.train_ready)
