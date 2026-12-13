"""Paired test of a fresh DetailPooling on frozen pre/post-DDR patch vectors."""
from hashlib import sha256
import json
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch
from torch import nn
import torch.nn.functional as F

from src.classification.detail_lesion_transfer import paired_report, readout
from src.classification.detail_patch_cache import ARMS, CACHE, EXPORT, PRETRAIN, blocks, load_patches, roster
from src.classification.evaluation import sha256_file
from src.classification.grade_resume import (
    capture_rng, commit_epoch, initialize_run, load_run, repair_epoch, restore_rng, write_run_metadata,
)
from src.classification.lens_dual import DetailPooling
from src.classification.result_paths import new_run_id
from src.classification.train_convnext_tiny_5class import _score_grades
from src.classification.train_lens_v4 import ranking
from src.classification.training_progress import TrainingProgress, report_epoch_start, report_five_class_metrics
from src.eyepacs_paths import CLASSIFICATION_RESULTS


ROOT = CLASSIFICATION_RESULTS / "fine_tuning/lens_detail"
SETTINGS = dict(epochs=20, seed=42, batch_size=256, lr=.001, weight_decay=.01, dropout=.2,
                min_lr=.00005, weight01=.5, weight23=.25, selection="final_epoch")
DEVICE = torch.device("cuda")


class PoolClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = DetailPooling()
        self.head = nn.Sequential(nn.Dropout(SETTINGS["dropout"]), nn.Linear(256, 5))

    def forward(self, patches, valid):
        features, _ = self.pool(patches, valid)
        return self.head(features), features


def init_model():
    torch.manual_seed(SETTINGS["seed"])
    model = PoolClassifier()
    initial = sha256(b"".join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    return model.to(DEVICE), initial


def objective(logits, labels):
    # All losses use the same five logits. Pair supervision is conditional on the true pair.
    ce = F.cross_entropy(logits, labels)
    total = ce
    for low, weight in ((0, SETTINGS["weight01"]), (2, SETTINGS["weight23"])):
        inside = (labels == low) | (labels == low+1)
        pair = F.cross_entropy(logits[:, low:low+2], (labels-low).clamp(0, 1), reduction="none")
        total = total + weight * (pair * inside).sum() / inside.sum().clamp_min(1)
    return total, ce


def train_epoch(model, optimizer, data, epoch):
    x, valid, labels = data
    model.train()
    order = torch.randperm(len(labels), generator=torch.Generator().manual_seed(SETTINGS["seed"]+epoch))
    batches = order.to(x.device).split(SETTINGS["batch_size"])
    total, hard, seen = 0., 0., 0
    with TrainingProgress(len(batches)) as progress:
        for i, index in enumerate(batches):
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(x[index], valid[index])
            loss, ce = objective(logits, labels[index])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            if epoch == 1 and not i:
                for layer in (model.pool.gate, model.pool.content, model.pool.attention,
                              model.pool.projection[0], model.head[1]):
                    if layer.weight.grad is None or not layer.weight.grad.count_nonzero():
                        raise RuntimeError("Missing gradient in trainable readout")
            optimizer.step()
            seen += len(index)
            total += float(loss.detach()) * len(index)
            hard += float(ce.detach()) * len(index)
            progress.update(total / seen)
    return total / seen, hard / seen


@torch.inference_mode()
def predict(model, data):
    x, valid, _ = data
    model.eval()
    outputs = [model(x[i:i+512], valid[i:i+512]) for i in range(0, len(x), 512)]
    logits, features = [torch.cat(parts).cpu() for parts in zip(*outputs, strict=True)]
    if not logits.isfinite().all() or not features.isfinite().all():
        raise FloatingPointError("Non-finite pooled predictions")
    return logits, features.numpy()


def scores(z, labels):
    y = labels.cpu()
    log_odds = torch.logsumexp(z[:, 1:] - z[:, :1], dim=1)
    batch = (F.cross_entropy(z, y, reduction="sum").item(),
             F.binary_cross_entropy_with_logits(log_odds, (y > 0).float(), reduction="sum").item(),
             z.argmax(1).numpy(), z.softmax(1)[:, 1:].sum(1).numpy(), (z[:, 1]-z[:, 0]).numpy())
    metrics = _score_grades([batch], y.numpy(), "val", None, .90, None)
    metrics.update(ranking(z, y.numpy()))
    return metrics


def train(arm, directory, data, provenance, resume):
    model, initial = init_model()
    cfg = SETTINGS
    name = f"lens_detail_5class_repool_{arm}"
    run = ROOT / name / directory
    meta = dict(experiment=name, run_id=directory, training=cfg, data=provenance,
                initial_sha256=initial, arm=arm, resume_training=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"], fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["epochs"], eta_min=cfg["min_lr"])
    history = []
    if resume and run.exists():
        saved, state, repair = load_run(run)
        if saved != meta:
            raise ValueError("Pool protocol or inputs changed")
        if repair:
            write_run_metadata(run, meta)
        if state is not None:
            ckpt = state["checkpoint"]
            history = state["history"]
            if (ckpt["experiment"] != name or ckpt["run_id"] != directory
                    or ckpt["epoch"] != len(history) or ckpt["data"] != provenance):
                raise ValueError("Mismatched pooling checkpoint")
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            opt.load_state_dict(ckpt["optimizer_state_dict"])
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            restore_rng(state["rng"], DEVICE)
            repair_epoch(run, state)
    else:
        initialize_run(run, meta)
    print("Run directory:", run, flush=True)
    start = perf_counter()
    for epoch in range(len(history)+1, cfg["epochs"]+1):
        count = sum(p.numel() for p in model.parameters())
        report_epoch_start(epoch, cfg["epochs"], count)
        loss, ce = train_epoch(model, opt, data["train"], epoch)
        logits, _ = predict(model, data["val"])
        metrics = scores(logits, data["val"][2])
        metrics.update(epoch=epoch, learning_rate=opt.param_groups[0]["lr"], trainable_parameters=count,
                       train_loss=loss, train_5class_ce=ce)
        report_five_class_metrics(metrics)
        selectors = {}
        for filename, key in (("best_macro_f1_model.pt", "val_5class_macro_f1"),
                              ("best_dr01_ap_model.pt", "val_dr01_pr_auc")):
            if not history or metrics[key] > max(item[key] for item in history):
                selectors[filename] = key
        history.append(metrics)
        scheduler.step()
        checkpoint = dict(epoch=epoch, run_id=directory, experiment=name, data=provenance,
                          split_sha256=provenance["split_sha256"], metrics=metrics,
                          model_state_dict=model.state_dict(), optimizer_state_dict=opt.state_dict(),
                          scheduler_state_dict=scheduler.state_dict())
        commit_epoch(run, checkpoint, history, selectors,
                     dict(metadata=meta, early_stopping=None, stopped=False, rng=capture_rng(DEVICE)))
    print(f"{arm} training time {perf_counter()-start:.1f}s", flush=True)
    # Use the same fixed final epoch, independent of validation and diagnostic checkpoints.
    logits, val = predict(model, data["val"])
    direct = (logits.argmax(1).numpy(), (logits[:, [1, 3]] - logits[:, [0, 2]]).T.numpy())
    features = {"train": predict(model, data["train"])[1], "val": val}
    refit = readout(features, data["train"][2].cpu().numpy())
    return direct, refit, initial


def recovery(rows, refit, draws):
    """Paired AP contrast between old and new pooling, using identical downstream probes."""
    old = pd.read_csv(EXPORT.with_name("transfer_predictions.csv"),
                      dtype={"image": str, "patient_id": str}, float_precision="round_trip")
    for field in ("image", "patient_id", "level"):
        if old[field].astype(str).tolist() != rows[field].astype(str).tolist():
            raise ValueError(f"Original transfer differs on {field}")
    pair = rows.level.to_numpy() < 2
    positive = rows.level.to_numpy()[pair] == 1
    _, patient = np.unique(rows.patient_id.to_numpy(), return_inverse=True)
    n = patient.max()+1
    # Group ties once. Each resample assigns the same frequency to both eyes.
    def prepare(scores):
        x = scores[pair]
        order = np.argsort(-x)
        groups = np.r_[0, np.flatnonzero(np.diff(x[order]))+1]
        return patient[pair][order], positive[order], groups

    def ap(weights, ranked):
        index, true, groups = ranked
        w = weights[index]
        tp = np.add.reduceat(w * true, groups)
        total = np.add.reduceat(w, groups)
        return float((tp * tp.cumsum() / total.cumsum().clip(min=1)).sum() / tp.sum())

    ranking_inputs = [prepare(old[arm+"_01"].to_numpy()) for arm in ARMS]
    ranking_inputs.extend(prepare(a[1][0]) for a in refit)
    baseline = json.loads(EXPORT.with_name("transfer.json").read_text())
    points = [ap(np.ones(n), item) for item in ranking_inputs]
    if not np.allclose(points[:2], [baseline[arm]["val_dr01_pr_auc"] for arm in ARMS], atol=1e-10, rtol=0):
        raise ValueError("Reference AP could not be reproduced")
    rng = np.random.default_rng(42)
    def contrast(values):
        a, b, c, d = values
        return np.array([c-a, d-b, (d-c)-(b-a)])
    bootstrap = [contrast([ap(weights, item) for item in ranking_inputs])
                 for weights in rng.multinomial(n, np.full(n, 1/n), size=draws)]
    ci = np.quantile(bootstrap, [.025, .975], axis=0).T.tolist()
    result = {k: dict(delta=v, ci95=limits) for k, v, limits in zip(
        ("detail", "pretrained", "gap_reduction"), contrast(points).tolist(), ci, strict=True)}
    return dict(original=points[:2], repooled=points[2:], **result)


def compare(resume_id=None):
    torch.set_num_threads(3)
    rows, info = roster()
    tables = {s: load_patches(r, info) for s, r in rows.items()}
    files = {path.name: sha256_file(path) for r in rows.values() for path, _ in blocks(r, info)}
    provenance = dict(**info, shards=files, pretrain=PRETRAIN)
    directory = resume_id or new_run_id()
    dest = CACHE / "comparison" / directory
    dest.mkdir(parents=True, exist_ok=resume_id is not None)
    print("Comparison:", dest, flush=True)
    direct, linear, initial = [], [], []
    for arm in ARMS:
        data = {s: (tables[s][arm].to(DEVICE), tables[s]["valid"].to(DEVICE),
                    torch.tensor(r.level.tolist(), dtype=torch.long, device=DEVICE)) for s, r in rows.items()}
        head, probe, digest = train(arm, directory, data, provenance, resume_id is not None)
        direct.append(head)
        linear.append(probe)
        initial.append(digest)
        del data
    if initial[0] != initial[1]:
        raise RuntimeError("Initial weights were not identical")
    pred = rows["val"][["image", "patient_id", "level"]].copy()
    report = dict(settings=SETTINGS, initial_sha256=initial[0], data=provenance, run_id=directory)
    for name, results in (("direct", direct), ("linear", linear)):
        for arm, (labels, margins) in zip(ARMS, results, strict=True):
            key = name + "_" + arm
            pred[key], pred[key+"_01"], pred[key+"_23"] = labels, margins[0], margins[1]
    pred.to_csv(dest / "predictions.csv", index=False)
    report["ap01_recovery"] = recovery(rows["val"], linear, 2000)
    for name, results in (("direct", direct), ("linear", linear)):
        print(f"Patient bootstrap: {name}", flush=True)
        report[name] = paired_report(rows["val"], results, 2000)
        if name == "linear":
            np.testing.assert_allclose([report[name][arm]["val_dr01_pr_auc"] for arm in ARMS],
                                       report["ap01_recovery"]["repooled"], atol=1e-10, rtol=0)
    tmp = dest / "comparison.json.tmp"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
    tmp.replace(dest / "comparison.json")
    print(dest / "comparison.json", flush=True)


if __name__ == "__main__":
    import argparse
    import re

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-id")
    args = parser.parse_args()
    if args.resume_id and not re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{8}", args.resume_id):
        parser.error("Expected a standard project run ID")
    with threadpool_limits(limits=3):
        compare(args.resume_id)
