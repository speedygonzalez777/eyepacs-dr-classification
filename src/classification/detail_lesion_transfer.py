"""Fixed downstream transfer audit. No EyePACS-driven selection of the external checkpoint."""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

from src.classification.detail_data import transfer_detail_inputs
from src.classification.detail_embedding_cache import cache_key, check_cache
from src.classification.detail_multitask_data import LOCAL_SHA, PROBES, image_loader, source_model
from src.classification.evaluation import sha256_file
from src.classification.grade_metrics import dr01_metrics
from src.classification.lesion_cache import cohorts
from src.classification.train_detail_lesions import EXPORT, NAME
from src.classification.train_lens_v4 import paired_stats


def baseline(rows, digest):
    split = rows.split.iloc[0]
    blocks = []
    for i in range(0, len(rows), 2048):
        path = PROBES / "embeddings" / f"{split}-{i:05d}.pt"
        block = torch.load(path, weights_only=True, map_location="cpu")
        check_cache(block, cache_key(rows.iloc[i:i+2048], digest))
        blocks.append(block["embedding"])
    return torch.cat(blocks).numpy()


@torch.inference_mode()
def extract(model, rows, workers):
    batches = image_loader(rows, batch_size=8, workers=workers)
    device = torch.device("cuda")
    mean, std = batches.dataset.mean.cuda(), batches.dataset.std.cuda()
    names, values = [], []
    for batch, _, ids in batches:
        inputs = transfer_detail_inputs(batch, device, mean, std)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            values.append(model.forward_embedding(*inputs).cpu().float())
        names.extend(ids)
    features = torch.cat(values)
    if names != rows.image.tolist() or features.shape != (len(rows), 256) or not features.isfinite().all():
        raise ValueError("Invalid Detail embeddings or ordering")
    return features.numpy()


def readout(features, labels):
    # Reproduce runs/lens-v4-pilot/complement.py with training-only standardization.
    scaler = StandardScaler().fit(features["train"])
    a, b = [scaler.transform(features[s]) for s in ("train", "val")]
    model = LogisticRegression(C=.01, max_iter=400).fit(a, labels)
    pred = model.predict(b)
    margins = []
    for lo in (0, 2):
        subset = np.isin(labels, [lo, lo+1])
        pair = LogisticRegression(C=.01, max_iter=400).fit(a[subset], labels[subset])
        margins.append(pair.decision_function(b))
    return pred, np.stack(margins)


def pair_scores(y, margins):
    scores = dr01_metrics(y, margins[0], "val")
    subset = np.isin(y, [2, 3])
    target = y[subset] == 3
    return {**scores, "val_dr23_pr_auc": float(average_precision_score(target, margins[1, subset])),
            "val_dr23_roc_auc": float(roc_auc_score(target, margins[1, subset]))}


def paired_report(rows, arms, draws):
    y = rows.level.to_numpy()
    patients = rows.patient_id.to_numpy()
    matrix, point, stats = paired_stats(y, patients, [a[0] for a in arms], draws or 1)
    grades = ["val_5class_macro_f1", "val_dr1_f1", "val_dr3_f1"]
    metrics = [{**dict(zip(grades, p.tolist(), strict=True)), **pair_scores(y, a[1])}
               for p, a in zip(point, arms, strict=True)]
    names = [name for name in metrics[0] if "auc" in name or "recall" in name]
    delta = {key: metrics[1][key] - metrics[0][key] for key in grades+names}
    intervals = {}
    if draws:
        # Same bootstrap draws as paired_stats. Thresholds re-estimated on each resample.
        _, ix = np.unique(patients, return_inverse=True)
        rng = np.random.default_rng(42)
        n = ix.max()+1
        differences = []
        for weights in rng.multinomial(n, np.full(n, 1/n), size=draws):
            idx = np.repeat(np.arange(len(y)), weights[ix])
            if len(np.unique(y[idx])) < 5:
                raise ValueError("Insufficient patients for bootstrap")
            values = [pair_scores(y[idx], a[1][:, idx]) for a in arms]
            differences.append([values[1][key] - values[0][key] for key in names])
        samples = np.column_stack((stats[:, 1]-stats[:, 0], differences))
        intervals = dict(zip(grades+names, np.quantile(samples, [.025, .975], axis=0).T.tolist(), strict=True))
    return dict(detail=metrics[0], pretrained=metrics[1], confusion_matrices=matrix.tolist(),
                delta=delta, patient_delta_ci95=intervals, draws=draws)


def compare(run, *, smoke=False):
    rows, digest = cohorts(3 if smoke else None)
    if set(rows["train"].patient_id) & set(rows["val"].patient_id):
        raise ValueError("Overlapping train/val patients")
    path = run / EXPORT
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if (payload["experiment"] != NAME or payload["data"]["split_sha256"] != digest or
            payload["data"]["source_sha256"] != LOCAL_SHA or payload["run_id"] != run.name
            or payload["smoke"] != smoke):
        raise ValueError("Mismatched encoder export or development split")
    model = source_model(digest).cuda().eval().requires_grad_(False)
    old = {s: extract(model, r, 0) if smoke else baseline(r, digest) for s, r in rows.items()}
    model.encoder.load_state_dict(payload["encoder_state_dict"], strict=True)
    new = {}
    for split, frame in rows.items():
        print(f"Extracting {split} Detail 1024 embeddings ({len(frame)})", flush=True)
        new[split] = extract(model, frame, 0 if smoke else 4)
    if np.array_equal(old["val"], new["val"]):
        raise ValueError("Export did not change the representation")
    with threadpool_limits(limits=3):
        arms = [readout(features, rows["train"].level.to_numpy()) for features in (old, new)]
        report = paired_report(rows["val"], arms, 0 if smoke else 2000)
    report.update(split_sha256=digest, source_sha256=LOCAL_SHA, encoder_sha256=sha256_file(path),
                  epoch=payload["epoch"], smoke=smoke, counts={k: len(v) for k, v in rows.items()})
    pred = rows["val"][["image", "patient_id", "level"]].copy()
    for prefix, (grades, scores) in zip(("detail", "pretrained"), arms, strict=True):
        pred[prefix], pred[f"{prefix}_01"], pred[f"{prefix}_23"] = grades, scores[0], scores[1]
    pred.to_csv(run / "transfer_predictions.csv", index=False)
    (run / "transfer.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print("Transfer report:", run / "transfer.json", flush=True)
