"""Compare saved embeddings and swap readout heads without training."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from scripts.replay_lens_detail_multitask import FOCUS
from src.classification.binary_operating_points import binary_operating_metrics, optimize_binary_threshold
from src.classification.detail_multitask_data import PROBES, cohorts, validation_archive


K = 31


def neighbor_scores(embedding, labels, folds):
    features = normalize(embedding)
    scores = np.empty(len(labels))
    for fold in np.unique(folds):
        test = folds == fold
        references = features[~test]
        similarity = features[test] @ references.T
        nearest = np.argpartition(similarity, -K, axis=1)[:, -K:]
        weights = 1 / np.maximum(1 - np.take_along_axis(similarity, nearest, axis=1), .001)
        scores[test] = (labels[~test][nearest] * weights).sum(axis=1) / weights.sum(axis=1)
    return scores


def binary_metrics(truth, probability):
    fixed = binary_operating_metrics(truth, probability, .5)
    return {
        "roc_auc": float(roc_auc_score(truth, probability)),
        "pr_auc": float(average_precision_score(truth, probability)),
        "recall_90": optimize_binary_threshold(truth, probability, objective="recall", min_specificity=.90)["recall"],
        "recall_95": optimize_binary_threshold(truth, probability, objective="recall", min_specificity=.95)["recall"],
        **{f"fixed_05_{name}": fixed[name] for name in ("precision", "recall", "specificity", "f1", "f2")},
    }


def paired_rank_interval(labels, patients, before, after, samples=500):
    order = np.argsort(patients, kind="stable")
    _, indices = np.unique(patients[order], return_index=True)
    blocks = np.split(order, indices[1:])
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(samples):
        used = np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))])
        differences.append([
            metric(labels[used], after[used]) - metric(labels[used], before[used])
            for metric in (roc_auc_score, average_precision_score)
        ])
    bounds = np.quantile(differences, [.025, .975], axis=0).T.tolist()
    return dict(zip(("roc_auc", "pr_auc"), bounds, strict=True))


def assess(archive, output):
    source_scores = pd.read_csv(PROBES / "probe_probabilities.csv.gz", dtype={"image": str},
                                float_precision="round_trip").set_index("image").reindex(archive.index)
    y = archive.grade.to_numpy()
    folds = archive.fold.to_numpy()
    routed = archive.global_label.to_numpy() < 2
    pair = y < 2
    rows = []
    comparisons = {}

    def report(epoch, readout, pair_score, severity_score):
        for task, labels, scores, mask in (
            ("dr01", y[pair] == 1, pair_score, pair),
            ("severity_all", y >= 2, severity_score, np.ones_like(pair)),
            ("severity_routed", y[routed] >= 2, severity_score[routed], routed),
        ):
            rows.append({"epoch": epoch, "readout": readout, "task": task, **binary_metrics(labels, scores)})
            comparisons[(epoch, readout, task)] = (labels, scores, archive.patient_id.to_numpy()[mask])

    report("source", "own_heads", source_scores.replay_dr01_probability.to_numpy()[pair],
           source_scores.severity_mlp.to_numpy())
    with np.load(output / "representation.npz", allow_pickle=False) as data, threadpool_limits(limits=2):
        order = pd.Index(data["image"]).get_indexer(archive.index)
        if (order < 0).any() or len(order) != len(data["image"]):
            raise ValueError("Feature archive differs from the validation roster.")
        for epoch in ("source", *FOCUS):
            prefix = "source" if epoch == "source" else f"epoch_{epoch:02d}"
            embeddings = data[f"{prefix}_embedding"][order]
            report(epoch, "knn_oof", neighbor_scores(embeddings[pair], y[pair] == 1, folds[pair]),
                   neighbor_scores(embeddings, y >= 2, folds))
            if epoch != "source":
                for kind in ("own", "source_readout", "epoch_readout"):
                    logits = data[f"{prefix}_{kind}"][order].astype(np.float64)
                    report(epoch, kind, expit(logits[pair, 0]), expit(logits[:, 1]))
    table = pd.DataFrame(rows)
    table.to_csv(output / "representation_metrics.csv", index=False)
    protocol = {"neighbors": K, "metric": "cosine distance, inverse distance weighting",
                "holdout": "archived 5 patient folds", "source_readout": "source heads on fine-tuned embedding",
                "epoch_readout": "fine-tuned heads on source embedding", "own": "fine-tuned heads on fine-tuned embedding",
                "operating_points": "Recall at specificity measured on pooled validation scores"}
    intervals = {}
    for before, after in (("knn_oof", "knn_oof"), ("own_heads", "source_readout"), ("own_heads", "own")):
        for task in ("dr01", "severity_all", "severity_routed"):
            labels, reference, patients = comparisons[("source", before, task)]
            current = comparisons[(10, after, task)][1]
            intervals[f"{before}_to_{after}_{task}"] = paired_rank_interval(labels, patients, reference, current)
    protocol["epoch_10_minus_source_patient_bootstrap_95ci"] = intervals
    (output / "representation_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rosters, digest = cohorts()
    assess(validation_archive(rosters["val"], digest), args.output)
