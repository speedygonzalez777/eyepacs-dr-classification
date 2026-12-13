"""Short training benchmark on real paired training PNGs. No persisted updates."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class Window:
    def __init__(self, iterator, count):
        self.iterator, self.count = iterator, count

    def __len__(self):
        return self.count

    def __iter__(self):
        for _ in range(self.count):
            yield next(self.iterator)


def measure(cfg, original, loader, anchors, device):
    from copy import deepcopy
    import torch
    from src.classification.train_lens_v4_images import build_optimizer, configure_epoch, train_batches

    torch.manual_seed(cfg.seed)
    model = deepcopy(original).to(device)
    optimizer = build_optimizer(model)
    configure_epoch(optimizer, cfg, cfg.epochs)
    # Benchmark a fully open phase at the first full LR, not a head-only update.
    for group in optimizer.param_groups:
        group["lr"] = group["peak"]
    loader.sampler.epoch = 1
    iterator = iter(loader)
    train_batches(model, Window(iterator, cfg.accumulation), anchors, optimizer, device, cfg.accumulation)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = train_batches(model, Window(iterator, 3 * cfg.accumulation), anchors, optimizer, device, cfg.accumulation)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError("Non-finite model after optimizer steps")
    return dict(result, seconds=elapsed, images_s=result["train_images"]/elapsed,
                allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                reserved_mib=torch.cuda.max_memory_reserved()/2**20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", nargs="+", type=int, default=[2, 4, 8, 16])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--variant", choices=("flat_both","split"), default="split")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    import torch
    from src.classification.lens_v4_data import ROOT
    from src.classification.train_lens_v4_images import ImageConfig, initialize, make_loader, setup

    device = setup(42)
    free, total = torch.cuda.mem_get_info()
    # Leave room for the Windows desktop and the validation loader. Reject oversized arms.
    limit = min(.72, (free - 1.5 * 2**30)/total)
    if limit <= 0:
        raise RuntimeError("Not enough free GPU memory")
    torch.cuda.set_per_process_memory_fraction(limit)
    output = args.output or ROOT / f"image-benchmark-{args.variant}.json"
    output.parent.mkdir(exist_ok=True, parents=True)
    stats = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), workers=args.workers,
                 total_mib=total/2**20, free_mib=free/2**20, limit_mib=limit*total/2**20,
                 branch=args.variant, warmup_images=32, phase="all", results=[])
    original, rows, anchors, _, _ = initialize(ImageConfig(args.variant, sample=32, epochs=4), device)
    original.cpu()
    for b in args.batches:
        if b <= 0 or 32 % b:
            parser.error("Batch must divide 32")
        cfg = ImageConfig(args.variant, batch_size=b, accumulation=32//b, workers=args.workers,
                          sample=32, epochs=4)
        loader = make_loader(rows["train"], "train", b, args.workers, cfg.seed)
        torch.cuda.empty_cache()
        row = dict(batch=b, accumulation=cfg.accumulation)
        try:
            row.update(measure(cfg, original, loader, anchors, device))
            row["status"] = "ok"
        except torch.cuda.OutOfMemoryError:
            row["status"] = "oom_at_limit"
        finally:
            del loader
            original.cpu()
            gc.collect()
            torch.cuda.empty_cache()
        print(json.dumps(row), flush=True)
        stats["results"].append(row)
        output.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    if not any(r["status"] == "ok" for r in stats["results"]):
        raise RuntimeError("No stable batch at the selected memory budget")


if __name__ == "__main__":
    main()
