"""Profile the LensNet models and benchmark brief BF16 training on clean_dataset/train."""
import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.classification.evaluation import read_dataset
from src.classification.lens_net_v2 import LENS_GENERATION_MODELS
from src.classification.lens_net_v3a import AdaptiveMultiscaleBlock, LENS_V3A
from src.classification.presets import FIVE_CLASS_CONFIGS, LENS_V2_KD_EXPERIMENT, LENS_V3A_KD_EXPERIMENT
from src.classification.train_convnext_tiny_5class import create_grade_model, load_distillation_teacher
from src.classification.training import create_dataloader, create_optimizer, set_seed, train_one_epoch


def profile(model_name):
    model = create_grade_model(pretrained=False, model_name=model_name).eval().to("meta")
    rows = {}
    original_bmm = torch.bmm
    bmm_macs = 0

    def count_bmm(left, right):
        nonlocal bmm_macs
        bmm_macs += left.numel() * right.size(-1)
        return original_bmm(left, right)

    def record(name):
        def hook(module, inputs, output):
            params = sum(param.numel() for param in module.parameters(recurse=False))
            macs = 0
            if isinstance(module, nn.Conv2d):
                macs = output.numel() * module.weight[0].numel()
            elif isinstance(module, nn.Linear):
                macs = output.numel() * module.in_features
            rows[name] = {"shape": list(output.shape), "params": params, "macs": macs}
        return hook

    for name, module in model.named_modules():
        if name and not isinstance(module, nn.ModuleList):
            module.register_forward_hook(record(name))
    with torch.inference_mode(), patch("torch.bmm", side_effect=count_bmm):
        logits = model(torch.empty(1, 3, 512, 512, device="meta"))
    assert tuple(logits.shape) == (1, 5)
    rows["fusion.bmm"] = {"params": 0, "macs": bmm_macs}
    groups = defaultdict(lambda: {"params": 0, "macs": 0})
    for name, row in rows.items():
        parts = name.split(".")
        group = ".".join(parts[:2]) if parts[0] in ("downsamples", "stages") else parts[0]
        for key in ("params", "macs"):
            groups[group][key] += row[key]
    total = {key: sum(row[key] for row in rows.values()) for key in ("params", "macs")}
    blend_macs = {}
    for name, module in model.named_modules():
        if isinstance(module, AdaptiveMultiscaleBlock):
            stage = ".".join(name.split(".")[:2])
            # A dot product of length three. Softmax, memory traffic and scalar ops are separate.
            blend_macs[stage] = blend_macs.get(stage, 0) + len(module.depthwise) * torch.Size(rows[name]["shape"]).numel()
    assert total["params"] == sum(param.numel() for param in model.parameters())
    return {**total, "groups": groups, "operations": rows, "blend_macs_by_stage": blend_macs,
            "macs_including_blend": total["macs"] + sum(blend_macs.values())}


class TimedLoader:
    def __init__(self, loader, warmup_batches):
        self.loader = loader
        self.batch_size = loader.batch_size
        self.warmup_batches = warmup_batches
        self.elapsed = None

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        batches = iter(self.loader)
        for index in range(len(self.loader)):
            if index == self.warmup_batches:
                torch.cuda.synchronize()
                start = perf_counter()
            yield next(batches)
        torch.cuda.synchronize()
        self.elapsed = perf_counter() - start


def benchmark(experiment, batch, rows, repeats, split_hash):
    device = torch.device("cuda")
    config = replace(FIVE_CLASS_CONFIGS[experiment], batch_size=batch)
    accumulation = config.effective_batch_size // batch
    measurements = []
    provenance = None
    for _ in range(repeats):
        set_seed(config.random_seed)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = create_grade_model(False, model_name=config.model_name, config=config).to(
            device=device, memory_format=torch.channels_last,
        )
        optimizer = create_optimizer(model, config)
        # Match the first epoch's warmup learning rate.
        for group in optimizer.param_groups:
            group["lr"] /= config.warmup_epochs
        criterion = nn.CrossEntropyLoss()
        if config.kd_teacher_run is not None:
            criterion, provenance = load_distillation_teacher(config, "clean_dataset", split_hash, device)
        loader = create_dataloader(rows, "train", config, use_grade_labels=True)
        timed = TimedLoader(loader, warmup_batches=64 // batch)
        loss = train_one_epoch(model, timed, criterion, optimizer, torch.amp.GradScaler(enabled=False), device,
                               amp_dtype=torch.bfloat16, accumulation_steps=accumulation)
        gradients = [(name, parameter.grad) for name, parameter in model.named_parameters()]
        assert all(grad is not None and torch.isfinite(grad).all() for _, grad in gradients)
        zero_gradient = [name for name, grad in gradients if not torch.count_nonzero(grad)]
        measurements.append({
            "images_per_second": (len(rows) - 64) / timed.elapsed,
            "seconds": timed.elapsed,
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
            "train_ce": loss["train_ce_loss"] if isinstance(loss, dict) else loss,
            "zero_gradient_parameters": zero_gradient,
        })
        del gradients, model, optimizer, timed, loader, criterion
    return {"accumulation_steps": accumulation, "teacher": provenance, "measurements": measurements,
            "median_images_per_second": median(m["images_per_second"] for m in measurements),
            "peak_allocated_mib": max(m["peak_allocated_mib"] for m in measurements),
            "peak_reserved_mib": max(m["peak_reserved_mib"] for m in measurements)}


@torch.inference_mode()
def benchmark_inference(experiment, batch_size):
    config = FIVE_CLASS_CONFIGS[experiment]
    set_seed(config.random_seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = create_grade_model(False, model_name=config.model_name, config=config).to(
        device="cuda", memory_format=torch.channels_last,
    ).eval()
    inputs = torch.randn(batch_size, 3, 512, 512, device="cuda").contiguous(memory_format=torch.channels_last)
    start = torch.cuda.Event(enable_timing=True)
    finish = torch.cuda.Event(enable_timing=True)
    times = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(10):
            logits = model(inputs)
        assert torch.isfinite(logits).all()
        for _ in range(40):
            start.record()
            model(inputs)
            finish.record()
            finish.synchronize()
            times.append(start.elapsed_time(finish))
    return {"batch_size": batch_size, "median_ms": median(times), "images_per_second": 1000 * batch_size / median(times),
            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    baselines = tuple(f"{name}_5class" for name in LENS_GENERATION_MODELS)
    parser.add_argument("--experiment", action="append", choices=(*baselines, LENS_V2_KD_EXPERIMENT, LENS_V3A_KD_EXPERIMENT),
                        help="Benchmark a selected preset. Repeat to compare against the CE control.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--batch-size", type=int, choices=(8, 16), action="append")
    parser.add_argument("--inference", action="store_true")
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    torch.set_num_threads(1)
    models = tuple(dict.fromkeys(FIVE_CLASS_CONFIGS[name].model_name for name in args.experiment)) if args.experiment else (
        "lens_tiny", "lens_base", *LENS_GENERATION_MODELS, LENS_V3A,
    )
    report = {"profiles": {name: profile(name) for name in models}}
    if not args.profile_only:
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("The benchmark requires native CUDA BF16.")
        torch.backends.cudnn.benchmark = False
        rows, split_hash = read_dataset("clean_dataset", development_only=True)
        train = rows.loc[rows.split.eq("train")].sample(n=384, random_state=42)
        report.update(gpu=torch.cuda.get_device_name(), total_mib=torch.cuda.get_device_properties(0).total_memory / 2**20,
                      initial_free_mib=torch.cuda.mem_get_info()[0] / 2**20,
                      manifest_sha256=split_hash, train_images=len(train), warmup_images=64, benchmark={})
        for experiment in args.experiment or baselines:
            name = experiment if args.experiment else FIVE_CLASS_CONFIGS[experiment].model_name
            report["benchmark"][name] = {}
            for batch in args.batch_size or (8, 16):
                result = benchmark(experiment, batch, train, args.repeats, split_hash)
                report["benchmark"][name][batch] = result
                print(name, batch, json.dumps(result), flush=True)
                args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if args.inference:
            report["inference"] = {
                name: [benchmark_inference(name, batch) for batch in (1, 16)]
                for name in args.experiment or baselines
            }
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    else:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
