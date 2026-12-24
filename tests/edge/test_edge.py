"""Exercise the edge contract and the standalone worker without EyePACS data."""

import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from src.edge import benchmark, runtime, telemetry


def metadata():
    return dict(name="test-eye", inputs=[dict(name="image", shape=[1, 3, 4, 4], dtype="float32")],
                preprocessing=dict(mean=runtime.MEAN, std=runtime.STD),
                operating_points=dict(
                    binary=dict(score="any_dr_probability", comparison=">=", threshold=0.8),
                    dr01=dict(score="dr01_logit_margin", comparison=">", threshold=0.0)),
                checkpoint=dict(record_id="test/checkpoint", epoch=1, sha256="test-checkpoint"),
                onnx=dict(sha256="test-onnx"))


def test_preparation_preserves_rgb_order_and_boolean_mask():
    meta = metadata()
    meta["inputs"].append(dict(name="support", shape=[1, 1, 4, 4], dtype="bool"))
    rgb = np.broadcast_to(np.array([0, 100, 255], dtype=np.uint8), (4, 4, 3))
    mask = np.eye(4, dtype=bool)
    inputs = runtime.prepare_inputs(rgb, mask, meta)
    x = inputs["image"]
    assert x.dtype == np.float32
    assert x.flags.c_contiguous
    np.testing.assert_allclose(x[0, :, 0, 0],
                               (np.array([0, 100, 255]) / 255 - runtime.MEAN) / runtime.STD, atol=1e-6)
    np.testing.assert_array_equal(inputs["support"], mask[None, None])
    with pytest.raises(ValueError, match="Expected bool support"):
        runtime.prepare_inputs(rgb, mask.astype(np.uint8), meta)


def test_tied_decision_boundaries():
    values = runtime.predictions(np.zeros((1, 5), dtype=np.float32), metadata()["operating_points"])
    assert values["grade"] == 0
    assert values["any_dr_probability"] == pytest.approx(0.8)
    assert values["decisions"] == {"binary": True, "dr01": False}



def test_resource_limits_and_cpu_counters(monkeypatch):
    spec = dict(max_rss_mib=550, min_available_mib=128, max_swap_growth_mib=32, max_temperature_c=80)
    sample = dict(rss_kib=120 * 1024, peak_rss_kib=125 * 1024, available_kib=600 * 1024,
                  process_swap_kib=0, system_swap_used_kib=100 * 1024)
    baseline = sample["system_swap_used_kib"]
    assert telemetry.guard(sample, baseline, 70, spec) is None
    for field, mib, reason in (("rss_kib", 551, "rss_kib"), ("peak_rss_kib", 551, "peak_rss_kib"),
                               ("available_kib", 127, "available_kib"), ("process_swap_kib", 33, "process_swap_kib"),
                               ("system_swap_used_kib", 133, "System swap")):
        assert reason in telemetry.guard(sample | {field: mib * 1024}, baseline, 70, spec)
    assert "temperature" in telemetry.guard(sample, baseline, 81, spec)
    monkeypatch.setattr(telemetry, "read_text", lambda _: "cpu 10 2 3 81 4 0 0 0 2 0\n")
    assert telemetry.cpu_ticks() == (15, 100)
    assert telemetry.system_cpu_percent((15, 100), (25, 120)) == 50


def test_cohort_selection_is_order_independent():
    import pandas as pd
    from src.edge.prepare_benchmark import select_test_eyes

    table = pd.DataFrame([dict(level=grade, image=f"{sample:02}-{grade}", split="test")
                          for grade in range(5) for sample in range(5, 0, -1)])
    first = select_test_eyes(table)
    second = select_test_eyes(table.sample(frac=1, random_state=23))
    assert first.image.tolist() == second.image.tolist() == [f"{i:02}-{g}" for i in range(1, 5) for g in range(5)]


@pytest.fixture
def standalone_bundle(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    cv2 = pytest.importorskip("cv2")
    meta = metadata()
    meta["preprocessing"]["method"] = "crop_clahe_resize"
    helper = onnx.helper
    float32 = onnx.TensorProto.FLOAT
    graph = helper.make_graph(
        [helper.make_node("GlobalAveragePool", ["image"], ["pooled"]),
         helper.make_node("Flatten", ["pooled"], ["channels"]),
         helper.make_node("Gemm", ["channels", "weight", "bias"], ["grade_logits"])],
        "test", [helper.make_tensor_value_info("image", float32, [1, 3, 4, 4])],
        [helper.make_tensor_value_info("grade_logits", float32, [1, 5])],
        [helper.make_tensor("weight", float32, [3, 5], [0.] * 15),
         helper.make_tensor("bias", float32, [5], [0., 1., 2., 3., 4.])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    helper.set_model_props(model, {"checkpoint_sha256": meta["checkpoint"]["sha256"],
                                   "record_id": meta["checkpoint"]["record_id"]})
    onnx.checker.check_model(model, full_check=True)
    from src.edge.graph import profile_graph
    stats = profile_graph(model)
    assert stats["conv_matrix_macs"] == 15
    assert stats["peak_live_tensor_bytes"] == 204

    bundle = tmp_path / "bundle"
    model_dir = bundle / "test-eye"
    model_dir.mkdir(parents=True)
    raw = bundle / "raw"
    raw.mkdir()
    prepared = bundle / "prepared" / "test-preprocessing"
    prepared.mkdir(parents=True)
    for name in ("benchmark.py", "runtime.py", "telemetry.py"):
        shutil.copyfile(Path(benchmark.__file__).with_name(name), bundle / name)
    root = Path(benchmark.__file__).parents[1]
    shutil.copyfile(root / "data/preprocessing.py", bundle / "preprocessing.py")
    onnx.save(model, model_dir / "model.onnx")
    benchmark.write_json(model_dir / "metadata.json", meta)
    logits = np.arange(5, dtype=np.float32)[None, :]
    reference = dict(logits=logits[0].tolist(), prediction=runtime.predictions(logits, meta["operating_points"]))
    images = [dict(id=f"eye-{i}", grade=i % 5) for i in range(20)]
    benchmark.write_json(bundle / "cohort.json", dict(schema_version=1, dataset="clean_dataset", split="test",
                                                     id="test-cohort", models=["test-eye"], images=images))
    benchmark.write_json(model_dir / "reference.json",
                         dict(cohort_id="test-cohort", onnx_sha256=meta["onnx"]["sha256"], atol=1e-4, rtol=1e-4,
                              prepared_group=prepared.name, images={eye["id"]: reference for eye in images}))
    for eye in images:
        assert cv2.imwrite(str(raw / f"{eye['id']}.jpeg"), np.full((8, 8, 3), 100, dtype=np.uint8))
        np.savez(prepared / f"{eye['id']}.npz", image=np.zeros((1, 3, 4, 4), dtype=np.float32))
    return bundle


@pytest.mark.parametrize(("mode", "threads"), [("inference-only", ["1", "2", "4"]), ("end-to-end", ["4"])])
def test_standalone_timing(mode, threads, tmp_path, standalone_bundle):
    output = tmp_path / "timing"
    command = [sys.executable, str(standalone_bundle / "benchmark.py"), "--mode", mode, "--phase", "timing",
               "--threads", *threads, "--output", str(output)]
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((output / "benchmark.json").read_text(encoding="utf-8"))
    rows = json.loads((output / "images.json").read_text(encoding="utf-8"))["images"]
    assert len(rows) == 20 * len(threads)
    assert len({r["worker_pid"] for r in report["runs"]}) == len(threads)
    for run in report["runs"]:
        assert run["status"] == "ok" and run["worker_reaped"]
        assert run["parity"] == dict(grade_match=20, decisions_match=20, logits_match=20)
        assert run["settings"]["warmup"] == 3
        assert run["runtime"]["providers"] == ["CPUExecutionProvider"]
    assert not list(output.rglob("sampled-resources.json"))
    assert not list(output.rglob("before_load.json"))
    for row in rows:
        assert row["total_ms"] == pytest.approx(sum(row[key] for key in benchmark.STAGES[1:4]))
        if mode == "inference-only":
            assert row["preprocessing_ms"] == 0 and row["input_load_ms"] >= 0
        else:
            assert row["preprocessing_ms"] > 0 and row["input_load_ms"] is None
    with (output / "images.csv").open(newline="", encoding="utf-8") as stream:
        assert len(list(csv.DictReader(stream))) == len(rows)


def test_diagnostics_and_timeout(tmp_path, standalone_bundle):
    command = [sys.executable, str(standalone_bundle / "benchmark.py"), "--mode", "inference-only", "--threads", "4"]
    diagnostic = tmp_path / "diagnostics"
    result = subprocess.run([*command, "--phase", "diagnostics", "--min-available-mib", "0", "--max-rss-mib", "0",
                             "--max-swap-growth-mib", "0", "--output", str(diagnostic)],
                            cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((diagnostic / "diagnostics.json").read_text(encoding="utf-8"))["runs"][0]
    assert set(report["resources"]["memory_by_phase"]) == set(benchmark.PHASES)
    assert "timings" not in report and not (diagnostic / "images.csv").exists()
    assert report["workload_cpu_percent_one_core"] >= 0
    timeout = tmp_path / "timeout"
    result = subprocess.run([*command, "--phase", "timing", "--timeout-seconds", "0.001", "--output", str(timeout)],
                            cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode == 1
    run = json.loads((timeout / "benchmark.json").read_text(encoding="utf-8"))["runs"][0]
    assert run["status"] == "timeout"
    assert run["worker_reaped"] and run["worker_returncode"] is not None
    assert not list(timeout.rglob("sampled-resources.json"))


def test_timeout_kills_and_reaps_live_worker(tmp_path):
    marker = tmp_path / "started"
    script = "from pathlib import Path; import sys, time; Path(sys.argv[1]).touch(); time.sleep(60)"
    child = subprocess.Popen([sys.executable, "-c", script, str(marker)], start_new_session=benchmark.os.name == "posix")
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            benchmark.timing_pass(child, {"timeout_seconds": 1})
    finally:
        returncode, reaped = benchmark.stop_and_reap(child)
    assert marker.exists()
    assert reaped and returncode != 0 and child.poll() == returncode


def test_posix_cleanup_kills_group_then_waits(monkeypatch):
    calls = []

    def kill_group(pid, sig):
        calls.append(("killpg", pid, sig))

    def wait(timeout):
        calls.append(("wait", timeout))
        return -9

    monkeypatch.setattr(benchmark, "os", SimpleNamespace(name="posix", killpg=kill_group))
    monkeypatch.setattr(benchmark, "signal", SimpleNamespace(SIGKILL=9))
    process = SimpleNamespace(pid=1234, poll=lambda: None, wait=wait)
    assert benchmark.stop_and_reap(process) == (-9, True)
    assert calls == [("killpg", 1234, 9), ("wait", 10)]
