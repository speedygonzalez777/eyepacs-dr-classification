"""Console reporting shared by classification training presets."""
from tqdm import tqdm

from src.classification.checkpoint_selection import TUNED_THRESHOLD


class TrainingProgress:
    def __init__(self, total):
        self.bar = tqdm(total=total, desc="Training", leave=False)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.bar.close()

    def track(self, batches):
        with self:
            yield from batches

    def update(self, loss):
        self.bar.set_postfix(train_loss=f"{loss:.4f}")
        self.bar.update()


def report_epoch_start(epoch, total, trainable=None):
    heading = f"\nEpoch {epoch}/{total}"
    if trainable is not None:
        heading += f"\nTrainable parameters: {trainable:,}"
    print(heading, flush=True)


def report_epoch_metrics(scores, *lines):
    print("\n".join(lines).format_map(scores), flush=True)


def report_checkpoint(filename, monitor=None, score=None, *, best_path=None):
    if monitor is None:
        print(f"Saved {filename}", flush=True)
    elif best_path is None:
        print(f"Saved {filename} ({monitor} {score:.4f})", flush=True)
    else:
        print(f"Saved best checkpoint ({monitor}: {score:.4f}): {best_path}", flush=True)


def report_early_stopping(monitor, *, epoch=None, best=None):
    if epoch is None:
        print(f"Early stopping on {monitor}.", flush=True)
    else:
        print(f"Early stopping at epoch {epoch}. Best {monitor}: {best:.4f}", flush=True)


def report_patience(stale, min_delta, patience):
    if stale:
        print(f"Epochs without monitored improvement greater than {min_delta:.4f}: {stale}/{patience}", flush=True)


def report_five_class_metrics(scores):
    training_loss = scores.get(
        "train_total_loss", scores.get("train_dr01_bce", scores.get("train_loss", scores.get("train_5class_ce"))),
    )
    report_epoch_metrics(
        {**scores, "training_loss": training_loss},
        "Train loss: {training_loss:.4f}",
        "Val loss: {val_5class_ce:.4f}",
        "Binary val loss: {val_binary_bce:.4f}",
        "ROC-AUC: {val_binary_roc_auc:.4f} | PR-AUC: {val_binary_pr_auc:.4f} | "
        "Balanced acc: {val_binary_balanced_accuracy:.4f} | Precision: {val_binary_precision:.4f} | "
        "Recall: {val_binary_recall:.4f} | Specificity: {val_binary_specificity:.4f} | "
        "F1: {val_binary_f1:.4f} | F2: {val_binary_f2:.4f}",
        "5-class accuracy: {val_5class_accuracy:.4f} | Macro F1: {val_5class_macro_f1:.4f}",
        "TN: {val_binary_tn:.4f} | FP: {val_binary_fp:.4f} | FN: {val_binary_fn:.4f} | TP: {val_binary_tp:.4f}",
    )
    if "train_ce_loss" in scores:
        components = ["Train CE: {train_ce_loss:.4f}"]
        if "train_kd_loss" in scores:
            components.append("Train KD: {train_kd_loss:.4f}")
        report_epoch_metrics(scores, " | ".join(components))
    if TUNED_THRESHOLD in scores:
        report_epoch_metrics(
            scores, "Tuned threshold: {val_binary_tuned_threshold:.8f} | F2: {val_binary_tuned_f2:.4f} | "
            "Recall: {val_binary_tuned_recall:.4f} | Specificity: {val_binary_tuned_specificity:.4f}",
        )


def report_dr01_metrics(scores):
    lines = [
        "Train weighted BCE {train_weighted_bce:.4f} | Train BCE {train_unweighted_bce:.4f} | "
        "Val BCE {val_unweighted_bce:.4f} | ROC-AUC {val_dr01_roc_auc:.4f} | PR-AUC {val_dr01_pr_auc:.4f}",
    ]
    if "val_dr01_tuned_f1" in scores:
        lines.append("F1 tuned {val_dr01_tuned_f1:.4f} | F2 tuned {val_binary_tuned_f2:.4f} | "
                     "Recall at spec. 90% {val_binary_spec90_recall:.4f} | at 95% {val_binary_spec95_recall:.4f}")
    report_epoch_metrics(scores, *lines)
