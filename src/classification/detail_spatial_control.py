"""Incremental MA signal conditional on each encoder's own learned DetailPooling."""
import argparse
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from src.classification.detail_patch_cache import ARMS, blocks, load_patches, roster
from src.classification.detail_spatial_cache import STORE, load, sources
from src.classification.eval_detail_spatial import (
    DRAWS, KEYS, REPOOL, aggregate, archived, metric, readout, resample,
)
from src.classification.evaluation import sha256_file
from src.classification.train_detail_repool import ROOT, PoolClassifier, predict


def restore(rows):
    _, info = roster()
    tables = {s: load_patches(r, info) for s, r in rows.items()}
    files = {path.name: sha256_file(path) for r in rows.values() for path, _ in blocks(r, info)}
    models = {}
    for arm in ARMS:
        exp = f"lens_detail_5class_repool_{arm}"
        ck = torch.load(ROOT / exp / REPOOL.parent.name / "last_checkpoint.pt",
                        map_location="cpu", weights_only=True)["checkpoint"]
        if (ck["data"]["shards"] != files or ck["run_id"] != REPOOL.parent.name or ck["epoch"] != 20
                or ck["experiment"] != exp or ck["split_sha256"] != info["split_sha256"]):
            raise ValueError("Pool checkpoint or patch table changed")
        pool = PoolClassifier().cuda().requires_grad_(False)
        pool.load_state_dict(ck["model_state_dict"], strict=True)
        models[arm] = {s: predict(pool, (t[arm].cuda(), t["valid"].cuda(), None))[1] for s, t in tables.items()}
    return models


def evaluate(run_id):
    torch.set_num_threads(3)
    rows, info = sources(run_id)
    tables = {s: load(frame, info, run_id) for s, frame in rows.items()}
    pooled = restore(rows)
    y = rows["val"].level.to_numpy()
    train = rows["train"].level.to_numpy()
    predictions = {}
    comparisons = []
    for arm in ARMS:
        baseline = readout(pooled[arm], train)
        previous = archived(REPOOL, rows["val"], "linear_"+arm)
        np.testing.assert_array_equal(baseline[0], previous[0])
        np.testing.assert_allclose(baseline[1], previous[1], atol=1e-5, rtol=1e-5)
        predictions[arm] = baseline
        for source in ([arm] if arm == "detail" else [arm, "decoder"]):
            desc = {s: aggregate(tables[s], source) for s in rows}
            for mode in ("projected", "peak", "context", "uniform", "raw"):
                if mode not in desc["train"]:
                    continue
                features = {s: np.column_stack((pooled[arm][s], desc[s][mode])) for s in rows}
                key = f"{source}_{mode}"
                predictions[key] = readout(features, train)
                comparisons.append((key, arm))
            comparisons += [(source+"_peak", source+"_projected"), (source+"_context", source+"_uniform")]
    report = dict(repool_id=REPOOL.parent.name, run_id=run_id, draws=DRAWS, results={}, contrasts={})
    _, index = np.unique(rows["val"].patient_id.to_numpy(), return_inverse=True)
    n = index.max()+1
    w = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=DRAWS)
    w = np.vstack((np.ones(n, dtype=int), w)).astype(np.int32)
    boot = {}
    output = rows["val"][["image", "patient_id", "level"]].copy()
    for key, arm in predictions.items():
        out = report["results"][key] = metric(y, arm)
        boot[key] = resample(y, index, w, arm)
        np.testing.assert_allclose(boot[key][0], [out[k] for k in KEYS], atol=1e-10, rtol=0)
        output[key], output[key+"_01"], output[key+"_23"] = arm[0], arm[1][0], arm[1][1]
    boot["ddr_gain"] = boot["pretrained_context"] - boot["pretrained"]
    boot["detail_gain"] = boot["detail_context"] - boot["detail"]
    comparisons.append(("ddr_gain", "detail_gain"))
    for a, b in comparisons:
        delta = boot[a]-boot[b]
        limits = np.quantile(delta[1:], [.025, .975], axis=0).T.tolist()
        name = f"{a} vs {b}" if a != "ddr_gain" else "gap_reduction"
        report["contrasts"][name] = {k: dict(delta=v, ci95=c) for k, v, c in zip(
            KEYS, delta[0].tolist(), limits, strict=True)}
    dest = STORE / run_id
    output.to_csv(dest / "control_predictions.csv", index=False)
    (dest / "control.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(pd.DataFrame.from_dict(report["results"], orient="index")[list(KEYS)].round(5).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    with threadpool_limits(limits=3):
        evaluate(parser.parse_args().run_id)
