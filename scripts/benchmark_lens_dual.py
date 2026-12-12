"""Compare LENS-Dual and the 512-pixel baselines using the same measurement protocol."""
import argparse
import gc
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn

from src.classification.dual_loss import DualGradeLoss
from src.classification.evaluation import read_dataset
from src.classification.lens_dual import DUAL_MODEL, patch_boxes
from src.classification.lens_net import SpatialAttentionPool
from src.classification.train_convnext_tiny_5class import create_grade_model


MODELS = (DUAL_MODEL, "lens_tiny", "convnextv2_pico", "convnext_tiny")


def inputs(batch, dual, device, random=False):
    factory = torch.randn if random else torch.zeros
    global_image = factory(batch, 3, 512, 512, device=device)
    if not dual:
        return (global_image,)
    return (global_image, factory(batch, 3, 768, 768, device=device),
            torch.ones(batch, 1, 768, 768, device=device, dtype=torch.bool))


def count(model_name):
    counts = []

    def hook(module, args, output):
        if isinstance(module, nn.Linear):
            counts.append(output.numel() * module.in_features)
        elif isinstance(module, nn.Conv2d):
            kh, kw = module.kernel_size
            counts.append(output.numel() * (module.in_channels // module.groups) * kh * kw)
        else:
            counts.append(args[0].numel() * 2)

    dual = model_name == DUAL_MODEL
    with torch.device("meta"), torch.inference_mode():
        model = create_grade_model(False, model_name=model_name).eval()
        for module in model.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d, SpatialAttentionPool)):
                module.register_forward_hook(hook)
        model(*inputs(1, dual, "meta"))
    params = sum(parameter.numel() for parameter in model.parameters())
    counts = {"parameters": params, "macs": sum(counts) + (len(patch_boxes(768, 768)) * 256 if dual else 0)}
    if dual:
        counts["submodules"] = {name: sum(p.numel() for p in module.parameters()) for name, module in model.named_children()}
    return counts


def peak_memory():
    return {"allocated_MiB": torch.cuda.max_memory_allocated() / 2**20,
            "reserved_MiB": torch.cuda.max_memory_reserved() / 2**20}


def inference(model_name, iterations):
    model = create_grade_model(False, model_name=model_name).to("cuda", memory_format=torch.channels_last).eval()
    images = inputs(1, model_name == DUAL_MODEL, "cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(10):
            model(*images)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        for _ in range(iterations):
            model(*images)
        torch.cuda.synchronize()
    return {"mean_ms": (perf_counter() - start) * 1000 / iterations, **peak_memory()}


def training(model_name, batch, steps, train_counts):
    dual = model_name == DUAL_MODEL
    model = create_grade_model(False, model_name=model_name).to("cuda", memory_format=torch.channels_last).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    images = inputs(batch, dual, "cuda", random=True)
    labels = torch.arange(batch, device="cuda") % 5
    criterion = DualGradeLoss(train_counts, .2).cuda() if dual else nn.CrossEntropyLoss()
    for step in range(steps + 1):
        optimizer.zero_grad(set_to_none=True)
        if step == 1:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
        for _ in range(32 // batch):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if dual:
                    heads = model.forward_heads(*images)
                    loss, *_ = criterion(heads.final, heads.local_logits, labels)
                else:
                    loss = criterion(model(*images).float(), labels)
            (loss / (32 // batch)).backward()
        optimizer.step()
    torch.cuda.synchronize()
    rate = 32 * steps / (perf_counter() - start)
    return {"images_per_second": rate, "train_seconds_per_epoch_simulated": sum(train_counts) / rate, **peak_memory()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts-only", action="store_true", help="Count parameters and MACs without CUDA.")
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--steps", type=int, default=6)
    args = parser.parse_args()
    if min(args.iterations, args.steps) < 1:
        parser.error("Provide positive iteration and step counts.")
    torch.set_num_threads(2)
    if not args.counts_only:
        if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported(including_emulation=False)):
            parser.error("The timing benchmark requires CUDA BF16.")
        torch.backends.cudnn.benchmark = False
        torch.manual_seed(42)
        rows, _ = read_dataset("clean_dataset")
        train_counts = rows.loc[rows.split.eq("train"), "level"].value_counts().reindex(range(5)).tolist()
        print(torch.cuda.get_device_name(), flush=True)
    for name in MODELS:
        print(name, "counts", json.dumps(count(name)), flush=True)
        if args.counts_only:
            continue
        print(name, "inference", json.dumps(inference(name, args.iterations)), flush=True)
        for batch in ((4, 8, 16) if name == DUAL_MODEL else (8,)):
            gc.collect()
            torch.cuda.empty_cache()
            try:
                print(name, f"train_batch_{batch}", json.dumps(training(name, batch, args.steps, train_counts)), flush=True)
            except torch.cuda.OutOfMemoryError:
                print(name, f"train_batch_{batch}", "out of memory", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
