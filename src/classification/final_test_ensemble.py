"""Freeze the archived ensemble rules on clean validation, then replay their test inputs."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits
import torch

from src.classification import ensemble_cv as cv
from src.classification.evaluation import sha256_file
from src.classification.final_test_inventory import EXCEL_TESTED_RUNS, ENSEMBLE, ROOT, WORK, Run, checkpoint, key_digest, relative
from src.classification.final_test_replay import (
    benchmark, calibrate, grading_report, infer, native_model, precision,
)


def member_run(info):
    path = ROOT / info["path"]
    if sha256_file(path) != info["sha256"]:
        raise ValueError(f"Ensemble checkpoint mismatch: {path}")
    ck = checkpoint(path)
    meta = json.loads(path.with_name("config.json").read_bytes())
    kind = "joint" if meta.get("detail_joint_version") else (
        "v4_frozen" if meta.get("lens_v4_format") else "standard")
    return Run(path.parent, ck["experiment"], ck["run_id"], meta, [], relative(path),
               meta.get("training", {}), kind=kind, path=path, digest=info["sha256"], epoch=ck["epoch"])


def validation_inputs(run, validation):
    if run.folder == ENSEMBLE:
        roster, probabilities, logits = cv.inputs(run.folder)
    else:
        import pandas as pd
        roster_path = run.folder / "roster.csv"
        if sha256_file(roster_path) != run.meta["roster_sha256"]:
            raise ValueError("V4 fusion validation roster changed")
        roster = pd.read_csv(roster_path, dtype={"image": str, "patient_id": str})
        logits = {}
        for key, name in (("G", "global"), ("D", "detail")):
            path = run.folder / f"{name}.npy"
            if sha256_file(path) != run.meta["logits_sha256"][name]:
                raise ValueError("V4 fusion validation logits changed")
            logits[key] = np.load(path)
        probabilities = {key: softmax(z.astype(np.float64), axis=1) for key, z in logits.items()}
    for key in ("image", "patient_id", "level", "split"):
        np.testing.assert_array_equal(roster[key], validation[key])
    return probabilities


def apply_stack(x, method, params):
    # Same exported sklearn scaler and classification equation as verify_ensemble.check_stack.
    x = (np.log(x).reshape(len(x), -1) - params["mean"]) / params["scale"]
    if method == "mlp":
        a, b = map(np.array, params["coef"])
        u, v = params["bias"]
        scores = np.tanh(x @ a + u) @ b + v
    else:
        scores = x @ np.array(params["coef"]).T + params["bias"]
    return softmax(scores - params["power"] * np.log(params["prior"]), axis=1)


def apply_rule(inputs, method, params):
    p = cv.vote(inputs, np.asarray(params["weights"])) if "weights" in params else apply_stack(inputs, method, params)
    if "prior_power" in params:
        p = softmax(np.log(p) - params["prior_power"] * np.log(params["prior"]), axis=1)
    return p


def fit_rule(method, x, y, patients):
    if method == "soft":
        return x.mean(1), {"weights": [1 / x.shape[1]] * x.shape[1]}
    ids = np.arange(len(y))
    # One grouped inner calibration partition, using the original fold-zero seed.
    inner = cv.partition(y, patients, 3, 100 * cv.SEEDS[0])
    if method == "prior":
        from src.classification.ensemble_refine import prior_control

        cal, _, power = prior_control(x.mean(1), y, ids, ids[:1], inner)
        return cal, {"weights": [1 / x.shape[1]] * x.shape[1], "prior_power": power,
                     "prior": (np.bincount(y, minlength=5) / len(y)).tolist()}
    if method == "weighted":
        weights, choices = cv.weighted_candidates(x)
        cal = np.empty((len(x), 5))
        for fold in range(3):
            hold = inner == fold
            chosen, _ = cv.choose(y, weights, choices, ids[~hold])
            cal[hold] = cv.vote(x[hold], chosen)
        chosen, _ = cv.choose(y, weights, choices, ids)
        return cal, {"weights": chosen.tolist()}
    features = np.log(x).reshape(len(x), -1)
    # stack() fits on full validation after inner selection. Its hold argument is
    # prediction-only and receives one validation row as a placeholder here.
    with threadpool_limits(1):
        cal, predicted, params = cv.stack(features, y, ids, ids[:1], inner, method)
        if method == "mlp" and (params["warnings"] or any(row["inner_warnings"] for row in params["search"])):
            cal, predicted, params = cv.stack(features, y, ids, ids[:1], inner, method, limit=2000)
    if params["warnings"] or any(row["inner_warnings"] for row in params["search"]):
        raise RuntimeError(f"Final {method} meta-classifier failed to converge: {params['warnings']}")
    np.testing.assert_allclose(apply_stack(x[:1], method, params), predicted, rtol=1e-10, atol=1e-12)
    return cal, params


def protected_member(info, protected):
    path = Path(info["path"])
    identity = {info.get("run_id") or path.parent.name, path.parent.as_posix(), info["sha256"]}
    return bool(identity & (EXCEL_TESTED_RUNS | protected))


def member_cache_path(checkpoint_digest, images, manifest_digest):
    from src.classification.final_test_evaluation import PROTOCOL

    key = key_digest([PROTOCOL, checkpoint_digest, str(images), manifest_digest])
    return WORK / "members" / (key + ".npz")


def read_member_cache(checkpoint_digest, test, images, manifest_digest):
    path = member_cache_path(checkpoint_digest, images, manifest_digest)
    try:
        with np.load(path, allow_pickle=False) as stored:
            logits = stored["logits"]
            if (not np.array_equal(stored["images"], test.image.to_numpy(dtype=str))
                    or stored["checkpoint_sha256"].item() != checkpoint_digest
                    or stored["manifest_sha256"].item() != manifest_digest
                    or logits.shape != (len(test), 5) or not np.isfinite(logits).all()):
                return None
            return logits, json.loads(stored["benchmark"].item())
    except (OSError, KeyError, ValueError):
        return None


def write_member_cache(checkpoint_digest, test, images, manifest_digest, logits, cost):
    target = member_cache_path(checkpoint_digest, images, manifest_digest)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, suffix=".npz", delete=False) as stream:
        pending = Path(stream.name)
        np.savez_compressed(stream, logits=logits, images=test.image.to_numpy(dtype=str),
                            checkpoint_sha256=checkpoint_digest, manifest_sha256=manifest_digest,
                            benchmark=json.dumps(cost))
    try:
        pending.replace(target)
    finally:
        pending.unlink(missing_ok=True)


def member_predictions(info, clean_test, validation, images, workers, digest, protected):
    cached = read_member_cache(info["sha256"], clean_test, images, digest)
    if cached is not None:
        return cached
    if protected_member(info, protected):
        raise ValueError(f"Cached test predictions are required for an already-tested model: {info['path']}")
    run = member_run(info)
    device = torch.device("cuda")
    model = native_model(run, device)
    dtype = precision(run)
    from src.classification.final_test_replay import inputs
    args, _, _ = next(inputs(run, validation.iloc[:1], "val", images, 0, device, model))
    cost = benchmark(run, model, args, device, dtype)
    z, _, _, _ = infer(run, model, clean_test, "test", images, workers, device, dtype)
    write_member_cache(info["sha256"], clean_test, images, digest, z.numpy(), cost)
    return z.numpy(), cost


class FrozenEnsemble(torch.nn.Module):
    """Inference graph used to measure the complete ensemble under the common benchmark."""
    def __init__(self, models, dtypes, method, params):
        super().__init__()
        self.members = torch.nn.ModuleList(models)
        self.dtypes = dtypes
        self.method = method
        self.params = params

    def forward(self, *inputs):
        probabilities = []
        for model, args, dtype in zip(self.members, inputs, self.dtypes, strict=True):
            with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
                logits = model(*args)
            probabilities.append(logits.double().softmax(1))
        p = torch.stack(probabilities, dim=1)
        if "weights" in self.params:
            voted = (p * self.params["weights"][None, :, None]).sum(1)
            return (voted.log() - self.params["offset"]).softmax(1) if "offset" in self.params else voted
        x = (p.log().flatten(1) - self.params["mean"]) / self.params["scale"]
        if self.method == "mlp":
            a, b = self.params["coef"]
            u, v = self.params["bias"]
            logits = (x @ a + u).tanh() @ b + v
        else:
            logits = x @ self.params["coef"].T + self.params["bias"]
        return (logits - self.params["offset"]).softmax(1)


def measure_ensemble(run, validation, images, method, params):
    from src.classification.final_test_replay import inputs

    device = torch.device("cuda")
    models, dtypes, batches = [], [], []
    for member in run.members.values():
        native = member_run(member)
        model = native_model(native, device)
        batches.append(next(inputs(native, validation.iloc[:1], "val", images, 0, device, model))[0])
        models.append(model)
        dtypes.append(precision(native))

    def tensor(value):
        return torch.as_tensor(value, dtype=torch.float64, device=device)

    if "weights" in params:
        fixed = {"weights": tensor(params["weights"])}
        if "prior_power" in params:
            fixed["offset"] = tensor(params["prior"]).log() * params["prior_power"]
    else:
        fixed = {key: tensor(params[key]) for key in ("mean", "scale")}
        fixed["offset"] = tensor(params["prior"]).log() * params["power"]
        for key in ("coef", "bias"):
            fixed[key] = [tensor(value) for value in params[key]] if method == "mlp" else tensor(params[key])
    return benchmark(run, FrozenEnsemble(models, dtypes, method, fixed).eval(), tuple(batches), device, None)


def evaluate_ensemble(run, clean, digest, images, workers, protected=frozenset()):
    from src.classification.final_test_evaluation import PROTOCOL, atomic

    validation = clean.loc[clean.split.eq("val")].reset_index(drop=True)
    test = clean.loc[clean.split.eq("test")].reset_index(drop=True)
    prior_probabilities = validation_inputs(run, validation)
    keys = list(run.members)
    x = np.stack([prior_probabilities[key] for key in keys], axis=1)
    method = run.experiment.rsplit("_", 1)[-1]
    y = validation.level.to_numpy()
    patients = validation.patient_id.to_numpy()
    if method == "nested":
        chosen = None
        for combo in cv.COMBOS:
            if not set(combo) <= set(keys):
                continue
            values = np.stack([prior_probabilities[key] for key in combo], axis=1)
            for candidate in cv.METHODS:
                candidate_cal, candidate_fit = fit_rule(candidate, values, y, patients)
                score = cv.macro(y, candidate_cal.argmax(1))
                if chosen is None or score > chosen[0]:
                    chosen = score, combo, candidate, candidate_cal, candidate_fit
        _, combo, method, cal, params = chosen
        keys = list(combo)
        from dataclasses import replace
        run = replace(run, members={key: run.members[key] for key in keys})
    else:
        cal, params = fit_rule(method, x, y, patients)
    operating = calibrate(torch.from_numpy(np.log(cal)), y, True, .90)
    receipt = dict(protocol=PROTOCOL, sources=run.members, split_sha256=digest, method=method,
                   validation_only=True, validation_thresholds=operating, fit=params)
    receipt_path = WORK / "ensembles" / (key_digest(receipt) + ".json")
    atomic(receipt_path, lambda stream: json.dump(receipt, stream, indent=2))

    outputs, costs = [], []
    for key in keys:
        z, cost = member_predictions(run.members[key], test, validation, images, workers, digest, protected)
        outputs.append(softmax(z.astype(np.float64), axis=1))
        costs.append(cost)
    inputs = np.stack(outputs, axis=1)
    p = apply_rule(inputs, method, params)
    out = grading_report(torch.from_numpy(np.log(p)), test.level.to_numpy(), operating)
    coefficients = params.get("coef")
    if method == "mlp":
        extra = sum(np.asarray(w).size for w in coefficients)
        bias = sum(len(b) for b in params["bias"])
    elif method == "lr":
        extra, bias = np.asarray(coefficients).size, len(params["bias"])
    else:
        extra, bias = 5 * len(keys), 0
    parameters = sum(c["parameters"] for c in costs) + (extra + bias if coefficients is not None else 0)
    try:
        if any(protected_member(info, protected) for info in run.members.values()):
            raise ValueError("An already-tested member is reused from its prediction cache")
        measured = measure_ensemble(run, validation, images, method, params)
        measured.update(parameters=parameters, benchmark_precision="saved member precision, FP64 fusion")
        out.update(measured)
    except (RuntimeError, ValueError, OSError) as error:
        out.update(parameters=parameters,
                   gmac=None if any(c["gmac"] is None for c in costs) else sum(c["gmac"] for c in costs) + extra / 1e9,
                   benchmark_note=f"Sequential member MAC sum; joint benchmark unavailable: {error}")
    return out, relative(receipt_path)

