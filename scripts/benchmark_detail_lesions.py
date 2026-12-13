"""Short training throughput sweep using real DDR patches and complete optimizer steps."""
import argparse
import gc
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    import torch

    from src.classification.detail_lesion_data import CACHE, loader
    from src.classification.train_detail_lesions import Config, initialize, setup, step

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", nargs="+", type=int, default=[32, 64, 96, 128, 160, 192, 224, 256])
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--tag", default="benchmark")
    args = parser.parse_args()
    cfg = Config(workers=args.workers)
    device, rows, data = setup(cfg)
    gib = 1024**3
    free, total = torch.cuda.mem_get_info()
    budget = free - 1024**3
    torch.cuda.set_per_process_memory_fraction(budget / total)
    record = dict(gpu=torch.cuda.get_device_name(), free_gib=free/gib, total_gib=total/gib,
                  cap_gib=budget/gib, data=data, steps=args.steps, workers=args.workers, results=[])
    print(record, flush=True)
    for batch in args.batches:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(cfg.seed)
        batches = loader(rows["train"], batch, cfg.workers, cfg.seed, batch*(args.steps+6))
        model, opt = initialize(cfg, data, device)
        try:
            iterator = iter(batches)
            for _ in range(6):
                step(model, opt, next(iterator), device)
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(args.steps):
                loss = float(step(model, opt, next(iterator), device)[0])
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            result = dict(batch=batch, patches_s=batch*args.steps/elapsed, seconds=elapsed,
                          allocated_gib=torch.cuda.max_memory_allocated()/gib,
                          reserved_gib=torch.cuda.max_memory_reserved()/gib,
                          free_gib=torch.cuda.mem_get_info()[0]/gib, last_loss=loss)
        except torch.cuda.OutOfMemoryError:
            result = dict(batch=batch, status="would exceed dedicated memory budget")
        del batches, iterator, model, opt
        print(result, flush=True)
        record["results"].append(result)
        (CACHE / f"{args.tag}.json").write_text(json.dumps(record, indent=2))
        if "status" in result or (result["reserved_gib"] * gib > .94 * budget):
            break


if __name__ == "__main__":
    main()
