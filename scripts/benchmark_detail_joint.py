"""Short paired training and gradient budget check. No validation or selection."""
import argparse
from dataclasses import asdict
import gc
from itertools import islice
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def trial(rows, folds, digest, batch, joint, steps, warmup, scratch):
    import torch

    from src.classification import detail_joint as task

    cfg = (task.ScratchProtocol if scratch else task.Protocol)(batch=batch)
    task.setup(cfg.seed)
    torch.cuda.reset_peak_memory_stats()
    model, aux, initial = task.initialize(digest, joint, cfg)
    opt = task.optimizer_for(model, aux, cfg)
    task.schedule(opt, 1, cfg)
    eyes, external = task.loaders(rows["train"], folds["train"], cfg, joint)
    eyes.sampler.epoch = 1
    if joint:
        external.sampler.epoch = 1
    ei, di = iter(eyes), iter(external) if joint else None
    norm = task.normalization(task.DEVICE)
    logs = []
    for i in range(warmup+steps):
        if i == warmup:
            torch.cuda.synchronize()
            start = time.perf_counter()
        window = list(islice(ei, cfg.effective//cfg.batch))
        item = task.update(model, aux, opt, window, next(di) if joint else None,
                           norm, cfg, cfg.seed+100000+i)
        if joint and (item["classification_norm"] <= 0 or item["localization_norm"] <= 0
                      or item["ratio"] > cfg.target+1e-5 or item["stage_max"] > cfg.stage_cap+1e-5):
            raise RuntimeError(f"Gradient check failed: {item}")
        logs.append(item)
    torch.cuda.synchronize()
    elapsed = time.perf_counter()-start
    return dict(training=asdict(cfg), initial_sha256=initial, joint=joint,
                images_per_second=cfg.effective*steps/elapsed, ms_per_step=elapsed*1000/steps,
                allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                free_gib=torch.cuda.mem_get_info()[0]/2**30, updates=logs)


def main():
    import torch
    from src.classification import detail_joint as task

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", nargs="+", type=int, default=[8, 16])
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--tag", default="benchmark")
    parser.add_argument("--scratch", action="store_true")
    args = parser.parse_args()
    task.setup(42)
    rows, folds, digest = task.inputs()
    free, total = torch.cuda.mem_get_info()
    torch.cuda.set_per_process_memory_fraction((free-768*2**20)/total)
    results = dict(gpu=torch.cuda.get_device_name(), free_gib=free/2**30, steps=args.steps,
                   scratch=args.scratch,
                   warmup=args.warmup, split_sha256=digest, trials=[])
    task.WORK.mkdir(exist_ok=True, parents=True)
    for batch in args.batches:
        for joint in (False, True):
            gc.collect()
            torch.cuda.empty_cache()
            print("Starting", batch, joint, flush=True)
            try:
                result = trial(rows, folds, digest, batch, joint, args.steps, args.warmup, args.scratch)
                print({k: result[k] for k in ("images_per_second", "ms_per_step", "allocated_gib",
                                                "reserved_gib", "free_gib")}, result["updates"][0], flush=True)
            except torch.cuda.OutOfMemoryError:
                result = dict(batch=batch, joint=joint, error="dedicated memory budget exceeded")
                print(result, flush=True)
            results["trials"].append(result)
            tag = args.tag + "_scratch" if args.scratch else args.tag
            (task.WORK / f"{tag}.json").write_text(json.dumps(results, indent=2, allow_nan=False))
            if "error" in result:
                break


if __name__ == "__main__":
    main()
