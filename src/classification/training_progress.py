"""Console reporting for training loops."""
from tqdm import tqdm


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

    def update(self, loss=None):
        if loss is not None:
            self.bar.set_postfix(train_loss=f"{loss:.4f}")
        self.bar.update()


def report_epoch_start(epoch, total, trainable):
    separator = "\n" if epoch > 1 else ""
    print(f"{separator}Epoch {epoch}/{total}\nTrainable parameters: {trainable:,}", flush=True)


def report_losses(train_loss, val_loss=None):
    lines = [f"Train loss: {train_loss:.4f}"]
    if val_loss is not None:
        lines.append(f"Val loss: {val_loss:.4f}")
    print("\n".join(lines), flush=True)


def report_checkpoint(path, monitor, score):
    print(f"Saved best checkpoint ({monitor}: {score:.4f}): {path}", flush=True)


def report_early_stopping(monitor, *, epoch, best):
    print(f"Early stopping at epoch {epoch}. Best {monitor}: {best:.4f}", flush=True)


_BINARY_METRICS = (
    ("ROC-AUC", "roc_auc"), ("PR-AUC", "pr_auc"), ("Balanced acc", "balanced_accuracy"),
    ("Precision", "precision"), ("Recall", "recall"), ("Specificity", "specificity"),
    ("F1", "f1"), ("F2", "f2"),
)
_COUNTS = (("TN", "tn"), ("FP", "fp"), ("FN", "fn"), ("TP", "tp"))
_TUNED = (("F2", "f2"), ("Recall", "recall"), ("Specificity", "specificity"))


def _metric_line(scores, prefix, fields):
    return " | ".join(f"{label}: {scores[prefix + key]:.4f}" for label, key in fields)


def _report_classification(scores, fixed_prefix, tuned_prefix, *, grades=False):
    lines = []
    if grades:
        lines.append(f"Binary val loss: {scores['val_binary_bce']:.4f}")
    lines.append(_metric_line(scores, fixed_prefix, _BINARY_METRICS))
    if grades:
        lines.append(f"5-class accuracy: {scores['val_5class_accuracy']:.4f} | Macro F1: {scores['val_5class_macro_f1']:.4f}")
    lines.append(_metric_line(scores, fixed_prefix, _COUNTS))
    lines.append(f"Tuned threshold: {scores[tuned_prefix + 'threshold']:.8f} | "
                 + _metric_line(scores, tuned_prefix, _TUNED))
    print("\n".join(lines), flush=True)


def report_five_class_metrics(scores):
    loss_key = next(key for key in ("train_total_loss", "train_dr01_bce", "train_loss", "train_5class_ce")
                    if key in scores)
    report_losses(scores[loss_key], scores["val_5class_ce"])
    _report_classification(scores, "val_binary_", "val_binary_tuned_", grades=True)


def report_binary_metrics(train_loss, val_loss, scores):
    report_losses(train_loss, val_loss)
    _report_classification(scores, "", "tuned_")


def report_dr01_metrics(train_loss, val_loss, scores):
    report_losses(train_loss, val_loss)
    fixed = {**scores, "val_binary_fixed_roc_auc": scores["val_dr01_roc_auc"],
             "val_binary_fixed_pr_auc": scores["val_dr01_pr_auc"]}
    _report_classification(fixed, "val_binary_fixed_", "val_binary_tuned_")


def report_update(arm, step, total, train_loss):
    print(f"{arm} | Update {step}/{total} | Train loss: {train_loss:.4f}", flush=True)


def report_update_early_stopping(arm, update, monitor, best):
    print(f"{arm} | Early stopping at update {update}. Best {monitor}: {best:.4f}", flush=True)
