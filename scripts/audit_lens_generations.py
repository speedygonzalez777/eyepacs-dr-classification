"""Extract frozen LensNet representations from the clean training and validation splits."""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.classification.dual_data import detail_cache, read_detail
from src.classification.lens_dual import DUAL_MODEL
from src.classification.lens_net_v2 import TopDownFusion
from src.classification.presets import LENS_V2_KD_EXPERIMENT
from src.classification.result_paths import resolve_result_path
from src.classification.train_convnext_tiny_5class import create_grade_model
from src.classification.training_config import TrainingConfig
from src.data.preprocessing import load_rgb_image
from src.eyepacs_paths import CLEAN_DATASET_MANIFEST, CLASSIFICATION_RESULTS, PREPROCESSED_ROOT


OUT = ROOT / "runs/lensnet-generations"
CAPACITY = "lens_v1_capacity_matched_5class/20261209T203341Z-e072ec24"
V2 = "lens_v2_tiny_5class/20261209T154709Z-57fbf6d5"
MACRO = "best_macro_f1_model.pt"
CE = "best_val_ce_model.pt"
F2 = "best_tuned_f2_model.pt"
BEST = "best_model.pt"
CASES = {
    "tiny": ("from_scratch", "lens_tiny/lens_tiny_5class/20261205T133403Z-c9b2e9f4", BEST, False),
    "tiny_f2": ("from_scratch", "lens_tiny/lens_tiny_5class_f2/20261205T174012Z-8c8c7ede", BEST, True),
    "kd": ("knowledge_distillation", "lens_tiny/lens_tiny_5class_kd_f2/20261206T162657Z-519f1bca", BEST, True),
    "kd_ce": ("knowledge_distillation", "lens_tiny/lens_tiny_5class_kd_f2/20261206T162657Z-519f1bca", CE, False),
    "dual": ("from_scratch", "lens_dual_tiny/lens_dual_tiny_5class_f2/dual-20261207T021419Z-baseline", BEST, False),
    "dual_macro": ("from_scratch", "lens_dual_tiny/lens_dual_tiny_5class_f2/dual-20261207T021419Z-baseline", MACRO, False),
    "dual_ce": ("from_scratch", "lens_dual_tiny/lens_dual_tiny_5class_f2/dual-20261207T021419Z-baseline", CE, False),
    "v2_39": ("from_scratch", f"lens_v2_tiny/{V2}", CE, True),
    "v2_51": ("from_scratch", f"lens_v2_tiny/{V2}", F2, True),
    "v2_60": ("from_scratch", f"lens_v2_tiny/{V2}", MACRO, True),
    "cm_47": ("resume", CAPACITY, CE, True),
    "cm_59": ("resume", CAPACITY, MACRO, True),
    "cm_62": ("resume", CAPACITY, F2, True),
    "cm_42": ("from_scratch", f"lens_v1_capacity_matched/{CAPACITY}", MACRO, False),
}


def directory(key):
    category, suffix, _, _ = CASES[key]
    if category == "resume":
        canonical = CLASSIFICATION_RESULTS / "from_scratch/lens_v1_capacity_matched" / suffix
        if (canonical / "resume_provenance.json").is_file():
            return canonical
        return ROOT / "runs/resume" / suffix
    canonical = CLASSIFICATION_RESULTS / category / suffix
    if key == "cm_42" and (canonical / "resume_provenance.json").is_file():
        return canonical / "segments/original"
    return canonical if canonical.is_dir() else CLASSIFICATION_RESULTS / "transfer_learning" / suffix


def add_v2_kd_cases(path):
    run = resolve_result_path(path)
    if not run.is_relative_to(ROOT):
        raise ValueError(f"V2 KD run must be within the project: {run}")
    metadata = json.loads((run / "config.json").read_text(encoding="utf-8"))
    if metadata["experiment"] != LENS_V2_KD_EXPERIMENT or metadata["run_id"] != run.name:
        raise ValueError(f"Expected a saved {LENS_V2_KD_EXPERIMENT} run: {run}")
    selections = [(f"e{epoch:02d}", f"epoch_{epoch:02d}.pt") for epoch in metadata["snapshot_epochs"]]
    cases = {
        f"v2kd_{run.name}_{label}": ("knowledge_distillation", run, filename, True)
        for label, filename in selections if (run / filename).is_file()
    }
    if not cases:
        raise FileNotFoundError(f"No V2 KD milestone snapshots are available in {run}")
    CASES.update(cases)
    return list(cases)


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def roster():
    rows = {"train": [], "val": []}
    with CLEAN_DATASET_MANIFEST.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if row["split"] in rows and row["keep"] == "1":
                rows[row["split"]].append(row)
    assert {row["patient_id"] for row in rows["train"]}.isdisjoint(
        row["patient_id"] for row in rows["val"]
    )
    assert all(len(group) == len({row["image"] for row in group}) for group in rows.values())
    return rows


def grid(x):
    b, c, h, w = x.shape
    return x.reshape(b, c, 2, h // 2, 2, w // 2).mean((3, 5), dtype=torch.float32)


def rms(x):
    return x[..., ::4, ::4].float().square().mean((1, 2, 3)).sqrt()


class FrozenEncoder:
    def __init__(self, key, digest, *, compact=False):
        run = directory(key)
        metadata = json.loads((run / "config.json").read_text(encoding="utf-8"))
        config = TrainingConfig(**metadata["training"])
        self.config = config
        self.dual = config.model_name == DUAL_MODEL
        path = run / CASES[key][2]
        payload = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        assert metadata["classes"] == list(range(5))
        assert metadata["data"]["split_sha256"] == digest == payload["split_sha256"]
        assert config.image_size == 512 and config.preprocessing == "crop_clahe_resize"
        if metadata["experiment"] == LENS_V2_KD_EXPERIMENT:
            identity = ("run_id", "experiment", "distillation_teacher", "architecture")
            if any(payload[field] != metadata[field] for field in identity):
                raise ValueError(f"Checkpoint identity differs from the V2 KD configuration: {path}")
            if path.stem.startswith("epoch_") and path.stem != f"epoch_{payload['epoch']:02d}":
                raise ValueError(f"Checkpoint contents disagree with the snapshot epoch: {path}")
        self.model = create_grade_model(False, config.classifier_dropout, config.model_name, config=config)
        self.model.load_state_dict(payload["model_state_dict"], strict=True)
        self.model.requires_grad_(False).eval().to(device="cuda", memory_format=torch.channels_last)
        self.record = {
            "checkpoint": str(path.relative_to(ROOT)), "sha256": sha256(path),
            "epoch": payload["epoch"], "parameters": sum(p.numel() for p in self.model.parameters()),
            "saved_metrics": payload["metrics"], "manifest_sha256": digest,
        }
        self.values = {}
        self.diagnostics = {}
        self.combine_dual_embeddings = compact and self.dual
        if compact:
            model = self.model.global_branch if self.dual else self.model
            for index, stage in enumerate(model.stages, 1):
                stage.register_forward_hook(self.gap_hook(f"s{index}_gap"))
            model.fusion.register_forward_hook(self.vector_hook("fusion"))
            model.classifier[-2].register_forward_hook(self.vector_hook("embedding"))
            if self.dual:
                self.model.correction[-2].register_forward_hook(self.vector_hook("correction_embedding"))
            return
        self.capture_maps = CASES[key][3]
        if not self.capture_maps:
            return
        model = self.model
        pre = 3 if isinstance(model.fusion, TopDownFusion) else 2
        model.stem[pre].register_forward_hook(self.map_hook("stem_pre"))
        model.stem.register_forward_hook(self.map_hook("stem_post"))
        for index, stage in enumerate(model.stages, 1):
            stage.register_forward_hook(self.map_hook(f"s{index}"))
        model.fusion.register_forward_hook(self.vector_hook("fusion"))
        model.classifier[-2].register_forward_hook(self.vector_hook("embedding"))
        if isinstance(model.fusion, TopDownFusion):
            for index, lateral in enumerate(model.fusion.laterals, 1):
                lateral.register_forward_hook(self.map_hook(f"proj{index}"))
            for index, refine in enumerate(model.fusion.refine, 1):
                refine.register_forward_hook(self.refine_hook(f"td{index}"))
            for index, gate in enumerate(model.fusion.gates, 1):
                gate.register_forward_hook(self.gate_hook(f"gate{index}"))
            model.fusion.attention_map.register_forward_hook(self.attention_hook)
        else:
            for index, attention in enumerate(model.fusion.attention, 1):
                attention.register_forward_hook(self.vector_hook(f"v1_attention{index}"))

    def gap_hook(self, name):
        def hook(_module, _args, x):
            self.values[name] = x.mean((2, 3), dtype=torch.float32)
        return hook

    def store_map(self, name, x):
        pooled = grid(x)
        self.values[name + "_gap"] = pooled.mean((2, 3))
        self.values[name + "_grid"] = pooled.flatten(1)
        self.diagnostics[name + "_rms"] = rms(x)

    def map_hook(self, name):
        def hook(_module, _args, x):
            self.store_map(name, x)
        return hook

    def vector_hook(self, name):
        def hook(_module, _args, x):
            self.values[name] = x.float()
        return hook

    def refine_hook(self, name):
        def hook(_module, args, x):
            self.store_map(name, args[0] + x)
            self.diagnostics[name + "_refine_rms"] = rms(x)
        return hook

    def gate_hook(self, name):
        def hook(_module, args, x):
            lateral, context = args
            gates = x[..., ::4, ::4].float().flatten(1)
            self.values[name + "_samples"] = gates
            for label, value in {
                "mean": gates.mean(1), "spatial_sd": gates.std(1, unbiased=False),
                "lt_05": (gates < .5).float().mean(1), "gt_15": (gates > 1.5).float().mean(1),
                "lateral_rms": rms(lateral), "context_rms": rms(context),
                "weighted_rms": rms(x * context),
            }.items():
                self.diagnostics[f"{name}_{label}"] = value
        return hook

    def attention_hook(self, _module, _args, x):
        weights = x.float().flatten(1).softmax(1)
        self.diagnostics["attention_entropy"] = -(weights * weights.clamp_min(1e-30).log()).sum(1)
        self.diagnostics["attention_effective_area"] = weights.square().sum(1).reciprocal() / weights.shape[1]
        self.diagnostics["attention_max"] = weights.max(1).values
        self.values["attention_grid"] = grid(weights.reshape_as(x)).flatten(1) * (x.shape[-1] * x.shape[-2]) / 4
        side = 8
        self.values["attention_maps"] = torch.nn.functional.adaptive_avg_pool2d(
            weights.reshape_as(x), side
        ).flatten(1) * (x.shape[-1] * x.shape[-2]) / side**2

    def __call__(self, *images):
        self.values.clear()
        self.diagnostics.clear()
        self.values["logits"] = self.model(*images).float()
        if self.combine_dual_embeddings:
            self.values["embedding"] = torch.cat(
                (self.values["embedding"], self.values.pop("correction_embedding")), dim=1,
            )
        if "td1_gap" in self.values:
            fusion = self.values["fusion"]
            self.values["gap"], self.values["attention"] = fusion.chunk(2, dim=1)
        combined = {**self.values, **{k: v[:, None] for k, v in self.diagnostics.items()}}
        widths = [v.shape[1] for v in combined.values()]
        cpu = torch.cat(list(combined.values()), dim=1).cpu().numpy()
        return dict(zip(combined, np.split(cpu, np.cumsum(widths)[:-1], axis=1), strict=True))


class FusionInterventions:
    """Re-run only the fusion and head after controlled changes to frozen features."""

    def __init__(self, encoder):
        self.encoder = encoder
        self.config, self.dual = encoder.config, encoder.dual
        self.record = encoder.record
        self.model = encoder.model
        self.intervention = "native"
        self.features = ()
        self.model.fusion.register_forward_pre_hook(self.remember_features)
        for index, gate in enumerate(self.model.fusion.gates, 1):
            gate.register_forward_hook(self.ablate_gate(index))
        self.model.fusion.attention_map.register_forward_hook(self.ablate_attention)

    def remember_features(self, _module, args):
        self.features = args[0]

    def ablate_gate(self, index):
        def hook(_module, _args, x):
            if self.intervention == "constant_one":
                return torch.ones_like(x)
            if self.intervention == "image_mean":
                return x.float().mean((2, 3), keepdim=True).to(x.dtype).expand_as(x)
            if self.intervention in {"no_context", f"no_context_gate{index}"}:
                return torch.zeros_like(x)
            return x
        return hook

    def ablate_attention(self, _module, _args, x):
        return torch.zeros_like(x) if self.intervention == "uniform_attention" else x

    def __call__(self, images):
        self.intervention = "native"
        values = {"native": self.model(images).float()}
        for kind in ("constant_one", "image_mean", "no_context_gate1", "no_context_gate2", "no_context", "uniform_attention"):
            self.intervention = kind
            values[kind] = self.model.classifier(self.model.fusion(self.features)).float()
        self.features = ()
        return {key: value.cpu().numpy() for key, value in values.items()}


def read_image(row, detail_size):
    image = load_rgb_image(PREPROCESSED_ROOT / "crop_clahe_resize_512" / f'{row["image"]}.png')
    assert image.shape == (512, 512, 3)
    if detail_size is None:
        return (image,)
    detail, support = read_detail(detail_cache(detail_size) / f'{row["image"]}.png', detail_size)
    return image, detail, support[..., None]


def decode(executor, rows, detail_size):
    return tuple(np.stack(items) for items in zip(*executor.map(lambda row: read_image(row, detail_size), rows)))


def extract(key, encoder, split, rows, decoder, prefetch, *, output_dir=OUT):
    destination = output_dir / f"{key}_{split}.npz"
    if destination.exists():
        with np.load(destination) as cached:
            if (str(cached["checkpoint_sha256"]) == encoder.record["sha256"]
                    and str(cached["manifest_sha256"]) == encoder.record["manifest_sha256"]
                    and np.array_equal(cached["images"], [row["image"] for row in rows])):
                return
        raise ValueError(f"Stale cache: {destination}")
    detail_size = encoder.config.lens_detail_size if encoder.dual else None
    mean = torch.tensor([.485, .456, .406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([.229, .224, .225], device="cuda").view(1, 3, 1, 1)
    size = 12 if encoder.dual else 24
    batches = [rows[start:start + size] for start in range(0, len(rows), size)]
    pending = prefetch.submit(decode, decoder, batches[0], detail_size)
    parts = {}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for index in tqdm(range(len(batches)), desc=f"{key} {split}", mininterval=45):
            arrays = pending.result()
            if index + 1 < len(batches):
                pending = prefetch.submit(decode, decoder, batches[index + 1], detail_size)
            inputs = tuple(torch.from_numpy(x).cuda().permute(0, 3, 1, 2) for x in arrays)
            inputs = tuple((x.float() / 255 - mean) / std if x.dtype == torch.uint8 else x for x in inputs)
            for name, value in encoder(*inputs).items():
                parts.setdefault(name, []).append(value)
    joined = {name: np.concatenate(chunks) for name, chunks in parts.items()}
    assert all(len(value) == len(rows) and np.isfinite(value).all() for value in joined.values())
    temporary = destination.with_suffix(".tmp.npz")
    np.savez(temporary, **joined, images=[row["image"] for row in rows],
             checkpoint_sha256=encoder.record["sha256"], manifest_sha256=encoder.record["manifest_sha256"])
    temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", choices=tuple(CASES), default=None)
    parser.add_argument("--split", choices=("both", "val", "train"), default="both")
    parser.add_argument("--interventions", action="store_true", help="Run frozen V2 fusion interventions on validation.")
    parser.add_argument("--v2-kd-run", type=Path, help="Extract available epoch 20, 40 and 60 V2 KD snapshots.")
    args = parser.parse_args()
    kd_cases = add_v2_kd_cases(args.v2_kd_run) if args.v2_kd_run else []
    if kd_cases and args.interventions:
        parser.error("--v2-kd-run is for representation extraction.")
    keys = [*(args.models or ()), *kd_cases] or CASES
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, digest = roster(), sha256(CLEAN_DATASET_MANIFEST)
    with ThreadPoolExecutor(12) as decoder, ThreadPoolExecutor(1) as prefetch:
        for key in keys:
            if args.interventions and not key.startswith("v2_"):
                continue
            encoder = FrozenEncoder(key, digest)
            (OUT / f"{key}.json").write_text(json.dumps(encoder.record, indent=2), encoding="utf-8")
            if args.interventions:
                extract(f"{key}_interventions", FusionInterventions(encoder), "val", rows["val"], decoder, prefetch)
                continue
            for split in ("val", "train"):
                if args.split in {"both", split} and (split == "val" or CASES[key][3]):
                    extract(key, encoder, split, rows[split], decoder, prefetch)
            del encoder


if __name__ == "__main__":
    main()
