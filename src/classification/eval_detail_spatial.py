"""Fixed transfer experiment for pre-projection MA information, using only development patients."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

from src.classification.detail_lesion_transfer import pair_scores, readout
from src.classification.detail_patch_cache import ARMS, CACHE, EXPORT
from src.classification.detail_spatial import STORE
from src.classification.detail_spatial_cache import CHANNELS, load, sources
from src.classification.evaluation import sha256_file
from src.classification.lens_v4 import EXPERIMENTS, GLOBAL_DIM
from src.classification.lens_v4_data import load_head, read_vectors
from src.classification.train_lens_v4 import RESULTS
from src.classification.train_lens_v4_images import SOURCES


REPOOL = CACHE / "comparison/20261213T011633Z-511d2c40/predictions.csv"
IMAGE_RUN = RESULTS / "lens_v4_tiny_5class_image_split/20261212T223919Z-57cbc77d"
KS = (1, 2, 4, 8, 16)
DRAWS = 2000


def top_means(values, valid):
    """Nested top-k means across valid tiles. k=16 includes the whole available field."""
    ranked = values.masked_fill(~valid, -torch.inf).sort(dim=1, descending=True).values
    counts = valid.sum(1, keepdim=True)
    k = torch.tensor(KS, device=values.device)
    return ranked.masked_fill(~ranked.isfinite(), 0).cumsum(1)[:, k-1] / counts.clamp_min(1).minimum(k)


def peak_context(peaks, valid, hidden):
    """Keep local features from the four strongest distinct tiles."""
    top, index = peaks.masked_fill(~valid, -torch.inf).topk(4, dim=1)
    local = torch.gather(hidden, 1, index[:, :, None].expand(-1, -1, hidden.shape[-1]))
    context = (local*top.softmax(1)[:, :, None]).sum(1)
    return torch.cat((top_means(peaks, valid), context), 1)


def aggregate(data, source):
    x, valid = data[source], data["valid"]
    channels = CHANNELS[source]
    peaks = x[:, :, 0]
    out = {k: top_means(x[:, :, j], valid) for j, k in enumerate(("peak", "mean", "projected"))}
    if source != "decoder":
        out["raw"] = top_means(x[:, :, 3], valid)
    hidden = x[:, :, -2*channels:-channels]
    avg = x[:, :, -channels:].sum(1)/valid.sum(1, keepdim=True).clamp_min(1)
    out["context"] = peak_context(peaks, valid, hidden)
    out["uniform"] = torch.cat((out["mean"], avg), 1)
    return {k: v.numpy() for k, v in out.items()}


def metric(y, arm):
    pred, margins = arm
    grades = f1_score(y, pred, labels=range(5), average=None, zero_division=0)
    return dict(**pair_scores(y, margins), val_dr1_f1=float(grades[1]), val_dr3_f1=float(grades[3]),
                val_5class_macro_f1=float(grades.mean()), matrix=confusion_matrix(y, pred, labels=range(5)).tolist())


def archived(path, rows, prefix):
    saved = pd.read_csv(path, dtype={"image": str, "patient_id": str}, float_precision="round_trip")
    for col in ("image", "patient_id", "level"):
        if saved[col].astype(str).tolist() != rows[col].astype(str).tolist():
            raise ValueError(f"{path}: different {col}")
    return saved[prefix].to_numpy(), saved[[prefix+"_01", prefix+"_23"]].to_numpy().T


def v4_base(vectors, provenance):
    run, digest = SOURCES["split"]
    directory = RESULTS / EXPERIMENTS["split"] / run
    if sha256_file(directory / "last_checkpoint.pt") != digest:
        raise ValueError("Wrong V4 split head")
    model, meta, epoch = load_head(directory, last=True)
    if meta["data"] != provenance or meta["variant"] != "split" or epoch != 12:
        raise ValueError("Incompatible V4 split checkpoint")
    with torch.inference_mode():
        return {s: model(v).double().numpy() for s, v in vectors.items()}


def conditional(base, correction):
    """Change only p(1|0,1); retain p(0 or 1), classes 2-4 and the 23 margin."""
    z = base.copy()
    early = base[:, 1] - base[:, 0] + correction
    mass = np.logaddexp(base[:, 0], base[:, 1])
    z[:, 0] = mass - np.logaddexp(0., early)
    z[:, 1] = mass - np.logaddexp(0., -early)
    return z.argmax(1), np.stack((early, z[:, 3]-z[:, 2]))


def residual(features, base, y):
    # Fixed offset, no recalibration intercept. No validation labels in the fit.
    keep = y < 2
    scaler = StandardScaler().fit(features["train"][keep])
    x = scaler.transform(features["train"][keep]).astype(np.float64)
    offset = base["train"][keep, 1] - base["train"][keep, 0]
    labels = y[keep]

    def loss(beta):
        m = offset + x @ beta
        return (np.logaddexp(0., m)-labels*m).sum() + 50*beta@beta, x.T@(expit(m)-labels) + 100*beta

    result = minimize(loss, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True)
    if not result.success:
        raise RuntimeError(result.message)
    correction = scaler.transform(features["val"]) @ result.x
    fitted = dict(beta=result.x.tolist(), mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist())
    return conditional(base["val"], correction), fitted


def fit(rows, tables, vectors, provenance):
    y = rows["train"].level.to_numpy()
    base = v4_base(vectors, provenance)
    control = {s: v[:, GLOBAL_DIM:].numpy() for s, v in vectors.items()}
    predictions = {"detail": readout(control, y), "v4": conditional(base["val"], 0.),
                   "ddr_old_pool": archived(EXPORT.with_name("transfer_predictions.csv"), rows["val"], "pretrained"),
                   "ddr_new_pool": archived(REPOOL, rows["val"], "linear_pretrained"),
                   "detail_new_pool": archived(REPOOL, rows["val"], "linear_detail")}
    weights = {}
    for source in CHANNELS:
        sets = {s: aggregate(tables[s], source) for s in rows}
        for method in sets["train"]:
            name = f"{source}_{method}"
            features = {s: sets[s][method] for s in rows}
            predictions[name] = readout(features, y)
            if method in ("peak", "context", "projected"):
                combined = {s: np.column_stack((control[s], features[s])) for s in rows}
                predictions["detail+"+name] = readout(combined, y)
                predictions["v4+"+name], weights[name] = residual(features, base, y)
        print(f"Completed {source} readouts", flush=True)
    return predictions, weights


def image_reference(provenance):
    config = json.loads((IMAGE_RUN / "config.json").read_text())
    if config["data"] != provenance:
        raise ValueError("Image V4 used a different development roster or representation cache")
    checkpoint = torch.load(IMAGE_RUN / "best_macro_f1_model.pt", map_location="cpu", mmap=True, weights_only=True)
    if checkpoint["split_sha256"] != provenance["manifest_sha256"] or checkpoint["epoch"] != 10:
        raise ValueError("Image V4 checkpoint changed")
    m = checkpoint["metrics"]
    return {k: m[k] for k in ("val_dr01_pr_auc", "val_dr01_roc_auc", "val_grade_1_f1", "val_grade_3_f1",
                               "val_dr1_recall_at_specificity_90", "val_dr1_recall_at_specificity_95",
                               "val_pair_23_ap", "val_5class_macro_f1")}


KEYS = ("val_dr01_pr_auc", "val_dr23_pr_auc", "val_dr1_recall_at_specificity_90",
        "val_dr1_recall_at_specificity_95", "val_dr1_f1", "val_5class_macro_f1")


def resample(y, index, weights, arm):
    """Patient-weighted AP with ties and strict recall cutoffs recomputed per draw."""
    pred, margins = arm
    aps, recall = [], []
    for j, low in enumerate((0, 2)):
        ids = np.flatnonzero((y == low) | (y == low+1))
        order = ids[np.argsort(-margins[j, ids])]
        start = np.r_[0, np.flatnonzero(np.diff(margins[j, order]))+1]
        positive = y[order] == low+1
        curves = []
        for lo in range(0, len(weights), 64):
            w = weights[lo:lo+64, index[order]]
            pos = np.add.reduceat(w * positive, start, axis=1)
            tp = pos.cumsum(axis=1)
            total = np.add.reduceat(w, start, axis=1).cumsum(axis=1)
            curves.append((pos*tp/total.clip(min=1)).sum(axis=1)/tp[:, -1])
            if not j:
                fp = total-tp
                recall.append(np.stack([((fp <= (fp[:, -1:] * k)//100) * pos).sum(1)/tp[:, -1]
                                        for k in (10, 5)], axis=1))
        aps.append(np.concatenate(curves))
    counts = np.bincount(25*index + 5*y + pred, minlength=weights.shape[1]*25).reshape(-1, 25)
    matrices = (weights.astype(float) @ counts.astype(float)).reshape(-1, 5, 5)
    f = 2*matrices.diagonal(axis1=1, axis2=2)/(matrices.sum(1)+matrices.sum(2)).clip(min=1)
    return np.column_stack((*aps, np.vstack(recall), f[:, 1], f.mean(1)))


def intervals(frame, predictions, results):
    contrasts = [(f"{a}_peak", f"{a}_{b}") for a in CHANNELS for b in ("mean", "projected")]
    contrasts += [(f"{a}_peak", f"{a}_raw") for a in ARMS]
    contrasts += [("pretrained_peak", "detail_peak"), ("pretrained_peak", "ddr_new_pool"),
                  ("pretrained_context", "pretrained_uniform"), ("pretrained_context", "ddr_new_pool"),
                  ("decoder_context", "ddr_new_pool"), ("detail_context", "detail")]
    contrasts += [(f"{base}+{a}_{method}", base) for base in ("detail", "v4")
                  for a in CHANNELS for method in ("peak", "context")]
    contrasts += [(f"{base}+pretrained_peak", f"{base}+pretrained_projected") for base in ("detail", "v4")]
    y = frame.level.to_numpy()
    _, index = np.unique(frame.patient_id.to_numpy(), return_inverse=True)
    n = index.max()+1
    w = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=DRAWS)
    w = np.vstack((np.ones(n, dtype=int), w)).astype(np.int32)
    boot = {}
    for key in sorted({k for pair in contrasts for k in pair}):
        boot[key] = resample(y, index, w, predictions[key])
        np.testing.assert_allclose(boot[key][0], [results[key][k] for k in KEYS], atol=1e-10, rtol=0)
    out = {}
    for a, b in contrasts:
        delta = boot[a]-boot[b]
        limits = np.quantile(delta[1:], [.025, .975], axis=0).T.tolist()
        out[f"{a} vs {b}"] = {k: dict(delta=v, ci95=c) for k, v, c in zip(
            KEYS, delta[0].tolist(), limits, strict=True)}
    return out


def evaluate(run_id):
    torch.set_num_threads(3)
    directory = STORE / run_id
    rows, info = sources(run_id)
    tables = {s: load(frame, info, run_id) for s, frame in rows.items()}
    roster, vectors, provenance = read_vectors()
    for s, frame in rows.items():
        if not frame.equals(roster[s]):
            raise ValueError(f"{s} V4 roster mismatch")
    report = dict(encoder_info=info, run_id=run_id, image_v4=image_reference(provenance),
                  v4_split=SOURCES["split"][0], draws=DRAWS, top_k=list(KS))
    predictions, report["residuals"] = fit(rows, tables, vectors, provenance)
    frame = rows["val"]
    output = {col: frame[col].to_numpy() for col in ("image", "patient_id", "level")}
    results = report["results"] = {}
    for key, arm in predictions.items():
        output[key], output[key+"_01"], output[key+"_23"] = arm[0], arm[1][0], arm[1][1]
        results[key] = metric(frame.level.to_numpy(), arm)
        if key.startswith("v4+"):
            np.testing.assert_array_equal(predictions["v4"][1][1], arm[1][1])
    pd.DataFrame(output).to_csv(directory / "predictions.csv", index=False)
    summary = pd.DataFrame.from_dict(results, orient="index").drop(columns=["matrix"])
    summary.to_csv(directory / "metrics.csv")
    print(summary[list(KEYS)].round(5).to_string(), flush=True)
    report["contrasts"] = intervals(frame, predictions, results)
    path = directory / "comparison.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False))
    tmp.replace(path)
    print(path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    with threadpool_limits(limits=3):
        evaluate(parser.parse_args().run_id)
