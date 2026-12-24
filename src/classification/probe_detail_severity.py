"""Fit two severity readouts on the same frozen representation and full train split."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from src.classification.binary_operating_points import optimize_binary_threshold
from src.classification.detail_multitask import MultitaskLoss, severity_head
from src.classification.detail_multitask_data import LOCAL_SHA, atomic_save, validation_archive
from src.classification.detail_multitask_eval import nested_selection
from src.classification.training import binary_validation_metrics, count_parameters
from src.classification.training_progress import TrainingProgress, report_binary_metrics, report_epoch_start


PROBE_EPOCHS = 30


def grade_counts(rows):
    return rows.level.value_counts().reindex(range(5), fill_value=0).tolist()


def severity_metrics(y, probability, routed):
    target = y >= 2
    result = {}
    settings = ((np.ones(len(y), dtype=bool), "all"), (routed, "routed"))
    for selected, label in settings:
        truth, score = target[selected], probability[selected]
        result[label] = {
            "roc_auc": float(roc_auc_score(truth, score)),
            "pr_auc": float(average_precision_score(truth, score)),
            "spec90": optimize_binary_threshold(truth, score, objective="recall", min_specificity=.90),
            "spec95": optimize_binary_threshold(truth, score, objective="recall", min_specificity=.95),
        }
    return result


def run_probes(cache, rosters, digest, output):
    val = validation_archive(rosters["val"], digest)
    insertion_order = pd.Index(rosters["val"].image)
    selection = insertion_order.get_indexer(val.index)
    if (selection < 0).any():
        raise ValueError("Invalid cached validation embedding index.")
    train_features, val_features = cache["train"]["embedding"], cache["val"]["embedding"][selection]
    val_pair = cache["val"]["dr01"][selection].double().sigmoid().numpy()
    # Keep the established epoch-15 decisions in the severity-only comparison.
    # The cache replay is also compared to those archived logits for audit.
    archived_pair = val.ep15_probability.to_numpy()
    has_pair = np.isfinite(archived_pair)
    dr01_pair = np.where(has_pair, archived_pair, val_pair)
    y = val.grade.to_numpy()
    routed = val.global_label.to_numpy() < 2
    objective = MultitaskLoss(grade_counts(rosters["train"]))
    targets = torch.tensor(rosters["train"].level.ge(2).to_numpy(), dtype=torch.float32)
    candidates, results = {}, {}
    case_probabilities = val[["patient_id", "grade", "fold", "global_label"]].assign(
        dr01_probability=dr01_pair, replay_dr01_probability=val_pair,
    )
    val_targets = torch.from_numpy(y >= 2).double()
    history = []
    for kind in ("linear", "mlp"):
        torch.manual_seed(42)
        head = severity_head(kind)
        loader = DataLoader(TensorDataset(train_features, targets), batch_size=256, shuffle=True,
                            generator=torch.Generator().manual_seed(42))
        optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
        print(f"Severity probe: {kind}", flush=True)
        for epoch in range(1, PROBE_EPOCHS + 1):
            report_epoch_start(epoch, PROBE_EPOCHS, count_parameters(head)[1])
            total, seen = 0., 0
            with TrainingProgress(len(loader)) as progress:
                for features, labels in loader:
                    optimizer.zero_grad(set_to_none=True)
                    loss = F.binary_cross_entropy_with_logits(
                        head(features).flatten(), labels, pos_weight=objective.severity_pos_weight,
                    )
                    loss.backward()
                    optimizer.step()
                    total += float(loss.detach()) * len(labels)
                    seen += len(labels)
                    progress.update(total / seen)
            with torch.no_grad():
                logits = head(val_features).flatten().double()
                val_loss = F.binary_cross_entropy_with_logits(logits, val_targets).item()
                metrics = binary_validation_metrics(val_targets.numpy(), logits.sigmoid().numpy(), .90)
            train_loss = total / seen
            report_binary_metrics(train_loss, val_loss, metrics)
            history.append({"probe": kind, "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                            **{f"val_{key}": value for key, value in metrics.items()}})
        with torch.no_grad():
            severity = head(val_features).flatten().double().sigmoid().numpy()
            train_bce = F.binary_cross_entropy_with_logits(head(train_features).flatten(), targets).item()
        case_probabilities[f"severity_{kind}"] = severity
        candidates[kind] = (dr01_pair, severity)
        results[kind] = {"train_bce": train_bce, **severity_metrics(y, severity, routed)}
        atomic_save({
            "kind": kind, "epochs": PROBE_EPOCHS, "source_sha256": LOCAL_SHA,
            "split_sha256": digest, "state_dict": head.state_dict(),
        }, output / f"severity_{kind}.pt")
    nested, thresholds, oof = nested_selection(val, candidates, fixed_pair=.5)
    pd.DataFrame(history).to_csv(output / "history.csv", index=False)
    case_probabilities.to_csv(output / "probe_probabilities.csv.gz")
    thresholds.to_csv(output / "probe_fold_thresholds.csv", index=False)
    oof.to_csv(output / "probe_oof.csv.gz")
    report = {
        "train_images": len(targets), "val_images": len(y), "epochs": PROBE_EPOCHS,
        "archived_pair_replay": {
            "compared": int(has_pair.sum()),
            "max_abs_delta": float(np.max(np.abs(val_pair[has_pair] - archived_pair[has_pair]))),
            "changed_point_5_decisions": int(((val_pair[has_pair] >= .5) != (archived_pair[has_pair] >= .5)).sum()),
        },
        "severity": results, **nested,
    }
    (output / "probe_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("severity", "deployment", "archived_pair_replay")}, indent=2))
