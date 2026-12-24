"""Build a transferable real-image benchmark bundle from existing ONNX exports."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import platform
import shutil
import tempfile

import cv2
import numpy as np
import onnxruntime as ort
import torch

from src.classification.evaluation import read_dataset, sha256_file
from src.classification.final_test_backfill import pinned_run, verify_pinned_checkpoint
from src.classification.final_test_inventory import Artifacts, OUTPUT
from src.classification.final_test_replay import inputs, native_model
from src.edge.benchmark import write_json
from src.edge.export_onnx import ATOL, RTOL, assert_signature
from src.edge.runtime import cpu_session, predictions, prepare_inputs, prepare_raw
from src.eyepacs_paths import DATASET_ROOT, PROJECT_ROOT


ROOT = PROJECT_ROOT / "runs/edge/raspberry-pi-3"
PRESET = PROJECT_ROOT / "configs/edge_raspberry_pi_3.json"
CPU = torch.device("cpu")


def select_test_eyes(rows):
    test = rows.loc[rows.split.eq("test")].sort_values("image")
    ranked = test.assign(rank=test.groupby("level").cumcount())
    selected = ranked.loc[ranked["rank"].lt(4)].sort_values(["rank", "level"])
    if (selected.level.value_counts().to_dict() != dict.fromkeys(range(5), 4)
            or not selected.image.is_unique):
        raise ValueError("Expected four distinct eyes per grade on the clean test split")
    return selected.reset_index(drop=True)


def content_id(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def prepared_group(metadata):
    contract = {key: metadata[key] for key in ("inputs", "preprocessing")}
    return content_id(contract)[:16]


def native_examples(run, model, sample, images_dir):
    for tensors, levels, names in inputs(run, sample, "test", images_dir, 0, CPU, model):
        for index, (label, name) in enumerate(zip(levels.tolist(), names, strict=True)):
            yield tuple(tensor[index:index + 1] for tensor in tensors), label, name


def prepare_reference(target, metadata, run, sample, cohort, images_dir, stage):
    group = prepared_group(metadata)
    prepared = stage / "prepared" / group
    generate = not prepared.is_dir()
    prepared.mkdir(parents=True, exist_ok=True)
    model = native_model(run, CPU).float()
    session = cpu_session(target / "model.onnx", 1, arena=False)
    assert_signature(session, metadata)
    references = {}
    examples = native_examples(run, model, sample, images_dir)
    for (tensors, label, name), eye in zip(examples, cohort["images"], strict=True):
        if (label, name) != (eye["grade"], eye["id"]):
            raise ValueError("Native replay order differs from the shared cohort")
        archive = prepared / f"{name}.npz"
        if generate:
            rgb, support = prepare_raw(stage / "raw" / f"{name}.jpeg", metadata)
            np.savez_compressed(archive, **prepare_inputs(rgb, support, metadata))
        with np.load(archive, allow_pickle=False) as arrays:
            feed = {spec["name"]: arrays[spec["name"]] for spec in metadata["inputs"]}
        for tensor, portable in zip(tensors, feed.values(), strict=True):
            np.testing.assert_array_equal(tensor.numpy(), portable, err_msg=f"{run.id} / {name} preprocessing")
        with torch.inference_mode():
            pytorch = model(*tensors).numpy()
        logits, = session.run(["grade_logits"], feed)
        np.testing.assert_allclose(logits, pytorch, atol=ATOL, rtol=RTOL, equal_nan=False, err_msg=f"{run.id} / {name}")
        reference = predictions(logits, metadata["operating_points"])
        native = predictions(pytorch, metadata["operating_points"])
        if (reference["grade"], reference["decisions"]) != (native["grade"], native["decisions"]):
            raise ValueError(f"{run.id} / {name}: desktop ONNX and PyTorch decisions differ")
        references[name] = dict(logits=logits[0].tolist(), prediction=reference,
                                pytorch_max_abs_error=float(np.abs(logits - pytorch).max()))
    return dict(cohort_id=cohort["id"], onnx_sha256=metadata["onnx"]["sha256"], prepared_group=group,
                atol=ATOL, rtol=RTOL, environment=dict(python=platform.python_version(), platform=platform.platform(),
                    onnxruntime=ort.__version__, numpy=np.__version__, opencv=cv2.__version__, torch=torch.__version__,
                    ort_threads=1, ort_arena=False, ort_optimization="extended"),
                images=references)


def build(source, destination, images_dir, preset_path):
    if destination.exists():
        raise FileExistsError(f"Destination already exists: {destination}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Missing original EyePACS JPEG directory: {images_dir}")
    preset = json.loads(preset_path.read_text(encoding="utf-8-sig"))
    with OUTPUT.open(encoding="utf-8-sig", newline="") as stream:
        final_rows = {row["record_id"]: row for row in csv.DictReader(stream)}
    rows, split_hash = read_dataset("clean_dataset")
    sample = select_test_eyes(rows)
    files = Artifacts()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".edge-bundle-") as directory:
        stage = Path(directory) / "bundle"
        raw = stage / "raw"
        raw.mkdir(parents=True)
        images = []
        for eye in sample.itertuples():
            jpeg = raw / f"{eye.image}.jpeg"
            shutil.copyfile(images_dir / jpeg.name, jpeg)
            images.append(dict(id=eye.image, grade=int(eye.level), jpeg_sha256=sha256_file(jpeg)))
        cohort = dict(schema_version=1, dataset="clean_dataset", split="test", manifest_sha256=split_hash,
                      selection="First four image IDs lexicographically in each grade, ordered by rank then grade",
                      id=content_id({"manifest_sha256": split_hash, "images": images}),
                      models=[entry["name"] for entry in preset], images=images)
        write_json(stage / "cohort.json", cohort)
        for entry in preset:
            name = entry["name"]
            model_dir = source / name
            metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8-sig"))
            row = final_rows[entry["record_id"]]
            if (metadata["name"] != name or metadata["checkpoint"]["record_id"] != entry["record_id"]
                    or metadata["checkpoint"]["sha256"] != entry["sha256"]
                    or metadata["checkpoint"]["test_manifest_sha256"] != split_hash
                    or metadata["precision"] != "FP32" or metadata["graph"]["opsets"] != {"ai.onnx": 17}
                    or row["test_manifest_sha256"] != split_hash):
                raise ValueError(f"ONNX provenance does not match the pinned record for {name}")
            target = stage / name
            target.mkdir()
            for filename in ("model.onnx", "training_config.json"):
                shutil.copyfile(model_dir / filename, target / filename)
            if sha256_file(target / "model.onnx") != metadata["onnx"]["sha256"]:
                raise ValueError(f"ONNX hash differs from the previous export for {name}")
            metadata.pop("benchmark_fixture", None)
            metadata.pop("benchmark_reference", None)
            write_json(target / "metadata.json", metadata)
            run = pinned_run(row, files, {})
            verify_pinned_checkpoint(run, row)
            reference = prepare_reference(target, metadata, run, sample, cohort, images_dir, stage)
            write_json(target / "reference.json", reference)
            difference = max(eye["pytorch_max_abs_error"] for eye in reference["images"].values())
            print(f"{name}: 20 desktop ORT/PyTorch predictions verified, max abs logit error {difference:.3g}", flush=True)

        for filename in ("benchmark.py", "runtime.py", "telemetry.py"):
            shutil.copyfile(Path(__file__).with_name(filename), stage / filename)
        shutil.copyfile(PROJECT_ROOT / "src/data/preprocessing.py", stage / "preprocessing.py")
        with (stage / "SHA256SUMS").open("w", encoding="utf-8", newline="\n") as checksums:
            for path in sorted(stage.rglob("*")):
                if path.is_file() and path.name != "SHA256SUMS":
                    checksums.write(f"{sha256_file(path)}  {path.relative_to(stage).as_posix()}\n")
        stage.rename(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-models", type=Path, default=ROOT / "bundle")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--images-dir", type=Path, default=DATASET_ROOT / "train")
    parser.add_argument("--preset", type=Path, default=PRESET)
    args = parser.parse_args()
    build(args.source_models.resolve(), args.output.resolve(), args.images_dir.resolve(), args.preset)


if __name__ == "__main__":
    main()
