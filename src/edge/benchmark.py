"""Benchmark the same real EyePACS cohort in isolated ORT CPU workers."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import signal
import statistics
import subprocess
import sys
import time
import traceback

if __package__:
    from src.edge import telemetry
else:
    import telemetry


MODES = ("inference-only", "end-to-end")
STAGES = ("input_load_ms", "preprocessing_ms", "inference_ms", "postprocessing_ms", "total_ms")
PHASES = ("before_load", "after_load", "warmup", "workload", "finished")


def read_json(path):
    return Path(path).read_text(encoding="utf-8-sig")


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_cohort(bundle):
    cohort = json.loads(read_json(bundle / "cohort.json"))
    images = cohort["images"]
    if (cohort["schema_version"] != 1 or cohort["dataset"] != "clean_dataset" or cohort["split"] != "test"
            or Counter(eye["grade"] for eye in images) != dict.fromkeys(range(5), 4)
            or len({eye["id"] for eye in images}) != 20):
        raise ValueError("Expected 20 distinct clean_dataset test eyes, four per grade")
    return cohort


def process_eye(session, metadata, eye, bundle, group, mode):
    import numpy as np
    if __package__:
        from src.edge.runtime import predictions, prepare_inputs, prepare_raw
    else:
        from runtime import predictions, prepare_inputs, prepare_raw

    if mode == "inference-only":
        start_io = time.perf_counter_ns()
        with np.load(bundle / "prepared" / group / f"{eye['id']}.npz", allow_pickle=False) as arrays:
            feed = {spec["name"]: arrays[spec["name"]] for spec in metadata["inputs"]}
        for spec in metadata["inputs"]:
            array = feed[spec["name"]]
            if list(array.shape) != spec["shape"] or array.dtype != np.dtype(spec["dtype"]):
                raise ValueError(f"{eye['id']}: prepared input {spec['name']} has an unexpected shape or dtype")
        start = ready = time.perf_counter_ns()
        load_ms = (start - start_io) / 1e6
    else:
        start = time.perf_counter_ns()
        rgb, support = prepare_raw(bundle / "raw" / f"{eye['id']}.jpeg", metadata)
        feed = prepare_inputs(rgb, support, metadata)
        ready = time.perf_counter_ns()
        load_ms = None
    logits, = session.run(["grade_logits"], feed)
    inferred = time.perf_counter_ns()
    prediction = predictions(logits, metadata["operating_points"])
    done = time.perf_counter_ns()
    return dict(image_id=eye["id"], true_grade=eye["grade"], logits=logits[0].tolist(),
                prediction=prediction, input_load_ms=load_ms, preprocessing_ms=(ready - start) / 1e6,
                inference_ms=(inferred - ready) / 1e6, postprocessing_ms=(done - inferred) / 1e6,
                total_ms=(done - start) / 1e6)


def measure_worker(spec, directory):
    import numpy as np
    import onnxruntime as ort
    if __package__:
        from src.edge.runtime import cpu_session
    else:
        from runtime import cpu_session

    bundle = Path(spec["bundle"])
    model = bundle / spec["model"]
    cohort = load_cohort(bundle)
    metadata = json.loads(read_json(model / "metadata.json"))
    reference = json.loads(read_json(model / "reference.json"))
    if reference["onnx_sha256"] != metadata["onnx"]["sha256"] or reference["cohort_id"] != cohort["id"]:
        raise ValueError("Reference provenance differs from the model or cohort")
    if set(reference["images"]) != {eye["id"] for eye in cohort["images"]}:
        raise ValueError("Reference paths do not cover the complete benchmark cohort")
    diagnostic = spec["phase"] == "diagnostics"

    def snapshot(phase):
        if diagnostic:
            write_json(directory / f"{phase}.json", telemetry.memory(os.getpid()))

    snapshot("before_load")
    start = time.perf_counter_ns()
    session = cpu_session(model / "model.onnx", spec["threads"], arena=spec["arena"])
    load_ms = (time.perf_counter_ns() - start) / 1e6
    snapshot("after_load")
    identity = session.get_modelmeta().custom_metadata_map
    if (identity.get("checkpoint_sha256") != metadata["checkpoint"]["sha256"]
            or identity.get("record_id") != metadata["checkpoint"]["record_id"]):
        raise ValueError("ONNX model and its metadata refer to different checkpoints")
    images = cohort["images"]
    if spec["mode"] == "end-to-end":
        # Import OpenCV before timing. Decode, crop, CLAHE and normalization are timed per eye.
        import cv2
        cv2.setNumThreads(1)
    group = reference["prepared_group"]
    snapshot("warmup")
    for eye in images[:spec["warmup"]]:
        process_eye(session, metadata, eye, bundle, group, spec["mode"])
    snapshot("workload")
    if diagnostic:
        start_wall, start_cpu = time.perf_counter(), time.process_time()
    rows = [process_eye(session, metadata, eye, bundle, group, spec["mode"]) for eye in images]
    diagnostic_result = {}
    if diagnostic:
        diagnostic_result["workload_wall_s"] = time.perf_counter() - start_wall
        diagnostic_result["workload_process_cpu_s"] = time.process_time() - start_cpu
    snapshot("finished")
    for row in rows:
        expected = reference["images"][row["image_id"]]
        row["desktop"] = expected
        row["grade_match"] = row["prediction"]["grade"] == expected["prediction"]["grade"]
        row["decisions_match"] = row["prediction"]["decisions"] == expected["prediction"]["decisions"]
        actual_logits, reference_logits = np.array(row["logits"]), np.array(expected["logits"])
        row["logits_max_abs_error"] = float(np.max(np.abs(actual_logits - reference_logits)))
        row["logits_match"] = bool(np.allclose(actual_logits, reference_logits,
                                               atol=reference["atol"], rtol=reference["rtol"]))
    counts = {key: sum(row[key] for row in rows) for key in ("grade_match", "decisions_match", "logits_match")}
    required = ("grade_match", "decisions_match", "logits_match") if spec["mode"] == "inference-only" else (
        "grade_match", "decisions_match")
    status = "ok" if all(counts[key] == len(rows) for key in required) else "parity_failed"
    result = dict(status=status, worker_pid=os.getpid(), processed=len(rows), parity=counts,
                  max_abs_logit_error=max(row["logits_max_abs_error"] for row in rows),
                  runtime=dict(onnxruntime=ort.__version__, numpy=np.__version__, providers=session.get_providers(),
                               opencv=sys.modules["cv2"].__version__ if "cv2" in sys.modules else None))
    if diagnostic:
        return result | diagnostic_result
    return result | dict(model_load_ms=load_ms, timings=summarize_timings(rows), images=rows)


def summarize_timings(rows):
    import numpy as np

    summary = {}
    for key in STAGES:
        values = [row[key] for row in rows if row[key] is not None]
        if values:
            summary[key.removesuffix("_ms")] = dict(
                mean_ms=statistics.mean(values), median_ms=statistics.median(values), std_ms=statistics.pstdev(values),
                min_ms=min(values), max_ms=max(values), p95_ms=float(np.percentile(values, 95)),
                p99_ms=float(np.percentile(values, 99)), throughput_per_s=1000 * len(values) / sum(values)
                if sum(values) > 0 else None)
    return summary


def worker_entry(config, directory):
    # Workers have no stdout/stderr readers, and each publishes one result after the workload.
    try:
        result = measure_worker(json.loads(read_json(config)), directory)
    except Exception:
        write_json(directory / "worker-result.json", {"status": "failed", "error": traceback.format_exc()})
        return 1
    write_json(directory / "worker-result.json", result)
    return 0


def start_worker(config, directory):
    script = ["-m", "src.edge.benchmark"] if __package__ else [str(Path(__file__).resolve())]
    return subprocess.Popen([sys.executable, "-B", *script, "--worker", str(config), str(directory)],
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            start_new_session=os.name == "posix",
                            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0)


def stop_and_reap(process, cleanup_seconds=10):
    """Kill a live worker and always wait to collect its status within the grace period."""
    if process.poll() is None:
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        except ProcessLookupError:
            pass
    try:
        return process.wait(timeout=cleanup_seconds), True
    except subprocess.TimeoutExpired:
        # A kernel task in uninterruptible sleep can defer delivery of SIGKILL.
        return None, False


def timing_pass(process, spec):
    # The parent waits on process termination. No telemetry or file polling here.
    process.wait(timeout=spec["timeout_seconds"])
    return None


def diagnostic_pass(process, spec, directory, initial, samples):
    started = time.monotonic()
    previous_ticks = telemetry.cpu_ticks()
    while process.poll() is None:
        elapsed = time.monotonic() - started
        snapshot = telemetry.memory(process.pid)
        phase = next((name for name in reversed(PHASES) if (directory / f"{name}.json").exists()), "startup")
        temperature = telemetry.cpu_temperature()
        ticks = telemetry.cpu_ticks()
        samples.append(dict(elapsed_s=elapsed, phase=phase, temperature_c=temperature, memory=snapshot,
                            cpu_frequencies_khz=telemetry.cpu_frequencies(),
                            system_cpu_percent=telemetry.system_cpu_percent(previous_ticks, ticks)))
        previous_ticks = ticks
        reason = telemetry.guard(snapshot, initial["system_swap_used_kib"], temperature, spec)
        if reason:
            return reason
        remaining = spec["timeout_seconds"] - elapsed
        if remaining <= 0:
            raise subprocess.TimeoutExpired(process.args, spec["timeout_seconds"])
        # Waiting with a short deadline samples the process without a separate monitor thread.
        try:
            process.wait(timeout=min(spec["poll_seconds"], remaining))
        except subprocess.TimeoutExpired:
            continue
    return None


def diagnostic_summary(directory, spec, initial, before, swap_before, samples, reason):
    snapshots = {name: json.loads(read_json(path)) for name in PHASES
                 if (path := directory / f"{name}.json").is_file()}
    memory_values = [*snapshots.values(), *(sample["memory"] for sample in samples)]
    peak = max((value["peak_rss_kib"] for value in memory_values if value["peak_rss_kib"] is not None), default=None)
    if reason is None and peak is not None and spec["max_rss_mib"] and peak > spec["max_rss_mib"] * 1024:
        reason = f"OS high-water RSS {peak / 1024:.1f} MiB crossed {spec['max_rss_mib']} MiB"
    temperatures = [sample["temperature_c"] for sample in samples if sample["temperature_c"] is not None]
    cpu_values = [sample["system_cpu_percent"] for sample in samples if sample["system_cpu_percent"] is not None]
    write_json(directory / "sampled-resources.json", samples)
    return reason, dict(peak_rss_kib=peak, peak_temperature_c=max(temperatures, default=None),
                        mean_system_cpu_percent=statistics.mean(cpu_values) if cpu_values else None,
                        memory_by_phase=snapshots, before=before, after=telemetry.board_status(),
                        initial_system_memory=initial, final_system_memory=telemetry.memory(os.getpid()),
                        swap_pages_before=swap_before, swap_pages_after=telemetry.swap_pages(),
                        sampled_resources=f"{directory.name}/sampled-resources.json")


def supervise(spec, directory):
    directory.mkdir()
    config = directory / "settings.json"
    write_json(config, spec)
    diagnostic = spec["phase"] == "diagnostics"
    reason, result, reaped, returncode = None, {}, True, None
    status = None
    samples = []
    if diagnostic:
        before, initial, swap_before = telemetry.board_status(), telemetry.memory(os.getpid()), telemetry.swap_pages()
        reason = telemetry.guard(initial | {"rss_kib": None, "peak_rss_kib": None, "process_swap_kib": None},
                                 initial["system_swap_used_kib"], before["temperature_c"], spec)
    if reason is None:
        process = start_worker(config.resolve(), directory.resolve())
        try:
            reason = diagnostic_pass(process, spec, directory, initial, samples) if diagnostic else timing_pass(process, spec)
        except subprocess.TimeoutExpired:
            reason = f"Worker exceeded {spec['timeout_seconds']} seconds"
            status = "timeout"
        except KeyboardInterrupt:
            reason, status = "Interrupted by user", "interrupted"
        finally:
            returncode, reaped = stop_and_reap(process)
        path = directory / "worker-result.json"
        if path.is_file():
            result = json.loads(read_json(path))
        if not reaped:
            status = "cleanup_failed"
            reason = f"{reason or 'Worker termination failed'}. Worker did not exit within the cleanup grace period."
        elif reason is None and (not result or returncode != 0):
            status = "failed"
            reason = result.get("error", f"Worker exited with code {returncode} and no result")
    if diagnostic:
        reason, resources = diagnostic_summary(directory, spec, initial, before, swap_before, samples, reason)
        result["resources"] = resources
        if result.get("workload_wall_s"):
            result["workload_cpu_percent_one_core"] = 100 * result["workload_process_cpu_s"] / result["workload_wall_s"]
    if reason:
        result.update(status=status or "aborted", error=reason)
    result.update(worker_returncode=returncode, worker_reaped=reaped, settings=spec)
    write_json(directory / "result.json", result)
    return result


def write_csv(path, rows, fields=()):
    columns = list(dict.fromkeys([*fields, *(key for row in rows for key in row)]))
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def publish(output, device, cohort, runs, phase):
    images = []
    summary = []
    csv_summary = []
    for run in runs:
        settings = run["settings"]
        identity = {key: settings[key] for key in ("model", "mode", "threads", "warmup", "arena", "onnx_sha256")}
        images.extend(identity | image for image in run.get("images", []))
        summary.append({key: value for key, value in run.items() if key != "images"})
        row = identity | {key: run.get(key) for key in (
            "status", "error", "processed", "worker_pid", "worker_reaped", "worker_returncode",
            "model_load_ms", "max_abs_logit_error", "workload_wall_s", "workload_cpu_percent_one_core")}
        row.update(run.get("parity", {}))
        row.update({name: run.get("runtime", {}).get(name) for name in ("onnxruntime", "numpy", "opencv")})
        for stage, stats in run.get("timings", {}).items():
            row.update({f"{stage}_{stat}": value for stat, value in stats.items()})
        resources = run.get("resources", {})
        if resources:
            for key in ("peak_rss_kib", "peak_temperature_c", "mean_system_cpu_percent", "sampled_resources"):
                row[key] = resources[key]
            for label in ("before", "after"):
                row[f"{label}_throttling"] = resources[label]["throttling"]
                row[f"{label}_temperature_c"] = resources[label]["temperature_c"]
            for name in PHASES:
                for key in ("rss_kib", "available_kib", "process_swap_kib", "system_swap_used_kib"):
                    row[f"{name}_{key}"] = resources["memory_by_phase"].get(name, {}).get(key)
        csv_summary.append(row | {"platform": device["platform"], "python": device["python"], "cohort_id": cohort["id"]})
    basename = "benchmark" if phase == "timing" else "diagnostics"
    write_json(output / f"{basename}.json", dict(device=device, cohort=cohort, runs=summary))
    write_csv(output / f"{basename}.csv", csv_summary)
    if phase == "timing":
        write_json(output / "images.json", dict(cohort_id=cohort["id"], images=images))
        flat = []
        for image in images:
            row = {key: value for key, value in image.items() if key not in {"prediction", "desktop", "logits"}}
            for prefix, result in (("", image), ("desktop_", image["desktop"])):
                prediction = result["prediction"]
                row.update({prefix + key: value for key, value in prediction.items() if key != "decisions"})
                row.update({f"{prefix}logit_dr{grade}": logit for grade, logit in enumerate(result["logits"])})
                row.update({prefix + decision: value for decision, value in prediction["decisions"].items()})
            flat.append(row)
        write_csv(output / "images.csv", flat, ("model", "mode", "threads", "image_id", "true_grade", *STAGES))


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        return worker_entry(Path(sys.argv[2]), Path(sys.argv[3]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--models", nargs="+", help="Bundle model names. Defaults to the whole cohort model list.")
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--phase", choices=("timing", "diagnostics"), required=True)
    parser.add_argument("--threads", nargs="+", type=int, choices=(1, 2, 4), default=[1, 2, 4])
    parser.add_argument("--warmup", type=int, default=3, choices=range(21), metavar="N")
    parser.add_argument("--arena", action="store_true", help="Enable the ORT CPU memory arena and memory pattern")
    parser.add_argument("--timeout-seconds", type=float, default=900)
    parser.add_argument("--poll-seconds", type=float, default=.1, help="Diagnostic sampling interval")
    parser.add_argument("--max-rss-mib", type=float, default=550, help="Diagnostic limit. Set to 0 to disable.")
    parser.add_argument("--min-available-mib", type=float, default=128, help="Diagnostic limit. Set to 0 to disable.")
    parser.add_argument("--max-swap-growth-mib", type=float, default=32, help="Diagnostic limit. Set to 0 to disable.")
    parser.add_argument("--max-temperature-c", type=float, default=0, help="Diagnostic limit. Disabled at 0.")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    positive = (args.poll_seconds, args.timeout_seconds)
    limits = (args.max_rss_mib, args.min_available_mib, args.max_swap_growth_mib, args.max_temperature_c)
    if any(not math.isfinite(value) or value <= 0 for value in positive) or any(
        not math.isfinite(value) or value < 0 for value in limits
    ):
        parser.error("Use positive finite time settings and non-negative finite resource limits")
    args.bundle = args.bundle.resolve()
    cohort = load_cohort(args.bundle)
    models = list(dict.fromkeys(args.models or cohort["models"]))
    if any(model not in cohort["models"] for model in models):
        parser.error(f"Choose model names from {', '.join(cohort['models'])}")
    output = args.output or Path("edge-results", datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"))
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    device = dict(python=platform.python_version(), platform=platform.platform(), machine=platform.machine(),
                  processor=platform.processor(), cpu_count=os.cpu_count(),
                  board=telemetry.read_text("/proc/device-tree/model").rstrip("\0") or None)
    settings = {key: value for key, value in vars(args).items() if key not in {"models", "threads", "output", "bundle"}}
    settings["bundle"] = str(args.bundle)
    reports = []
    for model in models:
        metadata = json.loads(read_json(args.bundle / model / "metadata.json"))
        for threads in dict.fromkeys(args.threads):
            print(f"{model}: {args.mode}/{args.phase}, {threads} CPU thread(s)", flush=True)
            spec = settings | dict(model=model, threads=threads, onnx_sha256=metadata["onnx"]["sha256"])
            report = supervise(spec, output / f"{model}-{threads}t")
            reports.append(report)
            publish(output, device, cohort, reports, args.phase)
            print(f"  {report['status']}: {report.get('error', str(report.get('processed', 0)) + ' eyes')}", flush=True)
            if report["status"] == "interrupted":
                return 130
            if not report["worker_reaped"] or (report["status"] != "ok" and not args.continue_on_error):
                return 1
    return int(any(report["status"] != "ok" for report in reports))


if __name__ == "__main__":
    sys.exit(main())
