"""Track the best checkpoint and the independent early-stopping reference."""
from dataclasses import dataclass, field
import math


BCE_MONITOR = "val_binary_bce"
F2_MONITOR = "val_binary_tuned_f2"
GRADE_CE_MONITOR = "val_5class_ce"
MACRO_F1_MONITOR = "val_5class_macro_f1"
DR01_AUC_MONITOR = "val_dr01_roc_auc"
DR01_BCE_MONITOR = "val_dr01_bce"
DR01_AP_MONITOR = "val_dr01_pr_auc"
DR01_F1_MONITOR = "val_dr01_tuned_f1"
TUNED_THRESHOLD = "val_binary_tuned_threshold"
CHECKPOINT_MONITORS = (BCE_MONITOR, F2_MONITOR, DR01_AUC_MONITOR, MACRO_F1_MONITOR)


@dataclass
class CheckpointSelection:
    monitor: str
    min_delta: float
    patience: int
    warmup_epochs: int
    best: float | None = field(init=False, default=None)
    patience_reference: float = field(init=False, default=-math.inf)
    stale_epochs: int = field(init=False, default=0)

    def __post_init__(self):
        if self.monitor not in (*CHECKPOINT_MONITORS, DR01_AP_MONITOR, DR01_F1_MONITOR):
            raise ValueError(f"Unsupported checkpoint monitor: {self.monitor}")
        if not math.isfinite(self.min_delta) or self.min_delta < 0 or self.patience < 1 or self.warmup_epochs < 0:
            raise ValueError("Early stopping requires finite nonnegative min delta, positive patience and nonnegative warmup.")

    def update(self, score: float, epoch: int) -> tuple[bool, bool]:
        if not math.isfinite(score):
            raise ValueError("Checkpoint selection requires a finite score.")
        direction = -1 if self.monitor == BCE_MONITOR else 1
        value = direction * score
        improved = self.best is None or value > direction * self.best
        if improved:
            self.best = score
        if value > self.patience_reference + self.min_delta:
            self.patience_reference = value
            self.stale_epochs = 0
        elif epoch > self.warmup_epochs:
            self.stale_epochs += 1
        return improved, self.stale_epochs >= self.patience

    def reset_patience(self):
        self.stale_epochs = 0
        self.patience_reference = -math.inf

    def state_dict(self):
        return {"best": self.best, "patience_reference": self.patience_reference, "stale_epochs": self.stale_epochs}

    def load_state_dict(self, state):
        self.best = state["best"]
        self.patience_reference = state["patience_reference"]
        self.stale_epochs = state["stale_epochs"]
