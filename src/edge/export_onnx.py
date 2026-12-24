"""Export pinned EyePACS five-grade classifiers and verify FP32 CPU parity."""

import argparse
import csv
from itertools import chain
import json
from pathlib import Path
import platform
import re
import tempfile
from time import perf_counter

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch

from src.classification.evaluation import read_dataset, sha256_file
from src.classification.final_test_backfill import pinned_run, verify_pinned_checkpoint
from src.classification.final_test_inventory import Artifacts, OUTPUT
from src.classification.final_test_replay import grade_probability, inputs, native_model
from src.edge.graph import profile_graph
from src.edge.runtime import MEAN, STD, cpu_session, predictions, prepare_inputs, prepare_raw
from src.eyepacs_paths import DATASET_ROOT, PROJECT_ROOT


DEFAULT_OUTPUT = PROJECT_ROOT / "runs/edge/raspberry-pi-3"
CPU = torch.device("cpu")
ATOL, RTOL = 1e-4, 1e-4


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def operating_points(row, saved):
    points = {}

    def add(name, value, score, comparison, source):
        if value not in (None, "", "N/A"):
            points[name] = dict(threshold=float(value), score=score, comparison=comparison, source=source)

    add("any_dr_standard", row["binary_threshold"], "any_dr_probability", ">=", "final_test_results.csv")
    add("any_dr_final_test_tuned", row["binary_tuned_threshold"], "any_dr_probability", ">=", "final_test_results.csv")
    metrics = saved.get("metrics", {})
    native = saved.get("binary_decision_threshold", metrics.get("val_binary_tuned_threshold"))
    add("any_dr_checkpoint_tuned", native, "any_dr_probability", ">=", "checkpoint validation")
    for specificity in (90, 95):
        key = f"dr01_threshold_at_specificity_{specificity}"
        add(f"dr01_final_test_spec_{specificity}", row[key], "dr01_logit_margin", ">", "final_test_results.csv")
        native = metrics.get(f"val_{key}")
        if native is not None and (not row[key] or float(row[key]) != float(native)):
            add(f"dr01_checkpoint_spec_{specificity}", native, "dr01_logit_margin", ">", "checkpoint validation")
    return points


def test_examples(run, model, row, images_dir, per_grade):
    rows, digest = read_dataset(row["dataset"])
    if digest != row["test_manifest_sha256"]:
        raise ValueError("The test manifest differs from the evaluated row")
    test = rows.loc[rows.split.eq("test")].sort_values("image")
    sample = test.groupby("level").head(per_grade).sort_values(["level", "image"])
    if list(sample.groupby("level").size()) != [per_grade] * 5:
        raise ValueError("The test split must have sufficient examples for every grade")
    for tensors, levels, names in inputs(run, sample, "test", images_dir, 0, CPU, model):
        for index, (grade, name) in enumerate(zip(levels.tolist(), names, strict=True)):
            yield tuple(tensor[index:index + 1] for tensor in tensors), grade, name


def fixture(size, masked):
    """Make deterministic benchmark pixels without packaging patient images."""
    rng = np.random.default_rng(42)
    rgb = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
    y, x = np.ogrid[:size, :size]
    support = (x - size / 2) ** 2 + (y - size / 2) ** 2 < (size * .40) ** 2
    rgb[~support] = 0
    return {"rgb": rgb, "support": support} if masked else {"rgb": rgb}


def compare(model, session, mode, metadata, args):
    with torch.inference_mode():
        expected = model(*args).numpy()
    reference = predictions(expected, metadata["operating_points"])
    if (reference["grade"] != int(expected.argmax(axis=1)[0])
            or abs(reference["any_dr_probability"] - grade_probability(torch.from_numpy(expected))[0]) > 1e-7):
        raise ValueError("Portable postprocessing disagrees with the native evaluator")
    feed = {spec["name"]: value.numpy() for spec, value in zip(metadata["inputs"], args, strict=True)}
    started = perf_counter()
    actual, = session.run(["grade_logits"], feed)
    milliseconds = (perf_counter() - started) * 1000
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL, equal_nan=False)
    got = predictions(actual, metadata["operating_points"])
    if got["grade"] != reference["grade"] or got["decisions"] != reference["decisions"]:
        raise ValueError(f"{mode} decisions differ: PyTorch {reference}, ONNX Runtime {got}")
    comparison = dict(logits=actual[0].tolist(), prediction=got, inference_ms=milliseconds,
                      max_abs_error=float(np.max(np.abs(actual - expected))))
    return dict(pytorch_logits=expected[0].tolist(), pytorch_prediction=reference, ort={mode: comparison})


def export_model(row, files, name, args):
    run = pinned_run(row, files, {})
    if run.task != "five_class" or run.kind not in {"standard", "continuation", "joint", "repool", "v4_image", "v4_frozen"}:
        raise ValueError("This exporter supports five-grade, single-image classifiers with optional Boolean support")
    if row["row_role"] != "final":
        # Explicit historical record IDs are allowed when they describe a single deployable classifier.
        print(f"Exporting {row['row_role']} record {row['record_id']}", flush=True)
    saved = verify_pinned_checkpoint(run, row)
    model = native_model(run, CPU).float()
    size = int(row["input_resolution"])
    masked = row["preprocessing"].endswith("_with_support")
    method = "crop_clahe_resize_with_support" if masked else row["preprocessing"]
    for source in (run.meta, run.training, saved):
        if source.get("image_size", size) != size or source.get("preprocessing", row["preprocessing"]) != row["preprocessing"]:
            raise ValueError("Image size or preprocessing differs from the evaluated row")
    parameters = sum(parameter.numel() for parameter in model.parameters())
    if parameters != int(row["parameters"]):
        raise ValueError(f"Model parameter count differs from the evaluated row: {parameters}")
    examples = test_examples(run, model, row, args.images_dir, args.samples_per_grade)
    first, _, _ = next(examples)
    examples.close()
    specs = [dict(name="image", shape=[1, 3, size, size], dtype="float32")]
    if masked:
        specs.append(dict(name="support", shape=[1, 1, size, size], dtype="bool"))
    if [(list(t.shape), str(t.numpy().dtype)) for t in first] != [(i["shape"], i["dtype"]) for i in specs]:
        raise ValueError("Native replay input does not match the declared contract")

    metadata = dict(
        schema_version=1, name=name, architecture=row["architecture"], precision="FP32",
        parameters=parameters, fp32_parameter_bytes=parameters * 4, inputs=specs,
        outputs=[dict(name="grade_logits", shape=[1, 5], dtype="float32", classes=list(range(5)),
                      decision="argmax along class dimension")],
        preprocessing=dict(method=method, native_method=row["preprocessing"], mean=MEAN, std=STD,
                           input_scaling=255, layout="NCHW", color_order="RGB", support_dtype="bool" if masked else None),
        operating_points=operating_points(row, saved), checkpoint=dict(
            record_id=row["record_id"], run_id=run.run_id, experiment=run.experiment, path=row["checkpoint_path"],
            sha256=run.digest, epoch=run.epoch, config_source=run.source, history_source=run.history_source,
            config_sha256=sha256_file(PROJECT_ROOT / run.source) if (PROJECT_ROOT / run.source).is_file() else None,
            selection_metric=row["selection_metric"], native_monitor=saved.get("checkpoint_monitor", run.meta.get("checkpoint_monitor")),
            test_macro_f1=float(row["5class_macro_f1"]), test_manifest=row["test_manifest"],
            test_manifest_sha256=row["test_manifest_sha256"], training_manifest_sha256=row["training_manifest_sha256"]),
        environment=dict(python=platform.python_version(), platform=platform.platform(), torch=torch.__version__,
                         numpy=np.__version__, onnx=onnx.__version__, onnxruntime=ort.__version__, opencv=cv2.__version__),
    )
    bundle = args.output / "bundle"
    reports = args.output / "validation"
    target, report = bundle / name, reports / f"{name}.json"
    if target.exists() or report.exists():
        raise FileExistsError(f"Export already exists for {name}. Choose a new output directory.")
    print(f"Exporting {name}: epoch {run.epoch}, {parameters:,} parameters, {size} px", flush=True)
    fixtures = fixture(size, masked)
    sample = tuple(torch.from_numpy(value) for value in prepare_inputs(
        fixtures["rgb"], fixtures.get("support"), metadata).values())
    with tempfile.TemporaryDirectory(dir=args.output, prefix=f".{name}-") as staging:
        stage = Path(staging) / name
        stage.mkdir()
        path = stage / "model.onnx"
        with torch.no_grad():
            # The TorchScript exporter traces the native fixed-size patch grid and emits opset 17 directly.
            torch.onnx.export(model, first, str(path), dynamo=False, opset_version=args.opset,
                              input_names=[i["name"] for i in specs], output_names=["grade_logits"])
        graph = onnx.load(path)
        onnx.helper.set_model_props(graph, {"checkpoint_sha256": run.digest, "record_id": row["record_id"],
                                            "checkpoint_epoch": str(run.epoch), "precision": "FP32"})
        onnx.save(graph, path)
        onnx.checker.check_model(str(path), full_check=True)
        metadata["graph"] = profile_graph(graph)
        metadata["onnx"] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        del graph
        accounting = metadata["graph"]
        accounting["accounting_graph"] = "export"
        if accounting["uncounted_mac_nodes"] or accounting["unresolved_activation_shapes"]:
            # Basic constant folding resolves shape arithmetic such as LensNet V1's channel split.
            folded_path = Path(staging) / "accounting.onnx"
            cpu_session(path, args.cpu_threads, optimization="basic", optimized_path=folded_path)
            folded = profile_graph(onnx.load(folded_path))
            for key in ("conv_matrix_macs", "macs_by_op", "uncounted_mac_nodes", "unresolved_activation_shapes",
                        "peak_live_tensor_bytes", "largest_activations"):
                accounting[key] = folded[key]
            accounting["accounting_graph"] = "ORT basic optimization"

        results = []
        # Each ORT session is released before the next optimization mode is loaded.
        for mode in ("disabled", "extended"):
            session = cpu_session(path, args.cpu_threads, optimization=mode)
            assert_signature(session, metadata)
            cases = [("synthetic", None, sample)]
            if masked:
                cases.append(("empty_support", None, (sample[0], torch.zeros_like(sample[1]))))
                partial = torch.zeros_like(sample[1])
                partial[..., size // 2, size // 2] = True
                cases.append(("partial_support", None, (sample[0], partial)))
            replay = test_examples(run, model, row, args.images_dir, args.samples_per_grade)
            for label, level, tensors in chain(cases, ((name, y, x) for x, y, name in replay)):
                raw = None
                if level is not None and mode == "extended":
                    started = perf_counter()
                    rgb, support = prepare_raw(args.images_dir / f"{label}.jpeg", metadata)
                    prepared = prepare_inputs(rgb, support, metadata)
                    raw = {"preprocessing_ms": (perf_counter() - started) * 1000}
                    for native, portable in zip(tensors, prepared.values(), strict=True):
                        np.testing.assert_array_equal(native.numpy(), portable)
                    raw["matches_native_replay_input"] = True
                comparison = compare(model, session, mode, metadata, tensors)
                results.append(dict(case=label, true_grade=level, raw_preprocessing=raw, **comparison))
            del session

        write_json(stage / "metadata.json", metadata)
        write_json(stage / "training_config.json", run.meta)
        staged_report = Path(staging) / report.name
        write_json(staged_report, dict(status="passed", model=name, environment=metadata["environment"],
                                       cpu_threads=args.cpu_threads, atol=ATOL, rtol=RTOL,
                                       sample_manifest=row["test_manifest"], comparisons=results))
        stage.rename(target)
        staged_report.rename(report)
    print(f"Validated {name}: {len(results)} comparisons", flush=True)


def assert_signature(session, metadata):
    def signature(values):
        return [(v.name, v.shape, v.type) for v in values]

    def declared(specs):
        names = {"float32": "tensor(float)", "bool": "tensor(bool)"}
        return [(spec["name"], spec["shape"], names[spec["dtype"]]) for spec in specs]

    if (signature(session.get_inputs()) != declared(metadata["inputs"])
            or signature(session.get_outputs()) != declared(metadata["outputs"])):
        raise ValueError("Exported signature differs from the static FP32 contract")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--preset", type=Path)
    source.add_argument("--record", help="Single record_id from the final-test CSV")
    parser.add_argument("--name", help="Bundle directory name when using --record")
    parser.add_argument("--results", type=Path, default=OUTPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--images-dir", type=Path, default=DATASET_ROOT / "train")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--samples-per-grade", type=int, default=1)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if args.cpu_threads < 1 or args.samples_per_grade < 1:
        parser.error("Use positive sample and thread counts")
    if bool(args.record) != bool(args.name):
        parser.error("--record and --name must be used together")
    if not args.images_dir.is_dir():
        parser.error("Supply the original EyePACS JPEG directory with --images-dir")
    preset = json.loads(args.preset.read_text(encoding="utf-8")) if args.preset else [
        dict(name=args.name, record_id=args.record)]
    if not preset or len({entry["name"] for entry in preset}) != len(preset):
        parser.error("Use unique model names in the preset")
    with args.results.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    args.output = args.output.resolve()
    for folder in ("bundle", "validation"):
        (args.output / folder).mkdir(parents=True, exist_ok=True)
    files = Artifacts()
    torch.set_num_threads(args.cpu_threads)
    for entry in preset:
        name = entry["name"]
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name):
            parser.error(f"Invalid model name: {name}")
        matches = [row for row in rows if row["record_id"] == entry["record_id"]]
        if len(matches) != 1 or matches[0]["checkpoint_sha256"] != entry.get("sha256", matches[0]["checkpoint_sha256"]):
            raise ValueError(f"Missing, duplicate or changed checkpoint record: {entry['record_id']}")
        export_model(matches[0], files, name, args)


if __name__ == "__main__":
    main()
