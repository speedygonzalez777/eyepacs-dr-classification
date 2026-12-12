"""Verify a bounded multitask update and benchmark batch-8 CUDA BF16."""
import argparse
from itertools import islice
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.nn import functional as F

from src.classification.dataset import EyePACSDataset
from src.classification.detail_data import transfer_detail_inputs
from src.classification.detail_dr01 import DETAIL_FINETUNE_1024, load_detail_dr01
from src.classification.detail_multitask import DETAIL_MULTITASK_1024, MultitaskLoss, multitask_optimizer
from src.classification.detail_multitask_data import ARCHIVE, LOCAL_RUN, LOCAL_SHA, PROBES
from src.classification.detail_multitask_data import cohorts, image_loader, load_hierarchy, source_model
from src.classification.lens_dr01_hierarchy import load_lens_dr01_hierarchy
from src.classification.presets import EXPERIMENT_CONFIGS, IMAGES_DIR
from src.eyepacs_paths import CLASSIFICATION_RESULTS
from src.classification.probe_detail_severity import grade_counts
from src.classification.train_detail_multitask import initialized_model, predict_heads, train_window, validation_heads
from src.eyepacs_paths import PREPROCESSED_ROOT


def memory():
    return {"peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20}


def check_gradients(module):
    gradients = [p.grad for p in module.parameters()]
    if any(grad is None or not grad.isfinite().all() for grad in gradients):
        raise RuntimeError("Missing or non-finite gradient.")
    norm = torch.linalg.vector_norm(torch.stack([grad.norm() for grad in gradients])).item()
    if norm <= 0:
        raise RuntimeError("Zero gradient for an entire trainable group.")
    return norm


@torch.no_grad()
def timing(model, global_view, local_views, iterations):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    events = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i in range(iterations + 5):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            model(global_view, *local_views)
            end.record()
            if i >= 5:
                events.append((start, end))
        torch.cuda.synchronize()
    elapsed = [a.elapsed_time(b) for a, b in events]
    return {"median_ms": float(np.median(elapsed)), "p95_ms": float(np.percentile(elapsed, 95)), **memory()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=25)
    parser.add_argument("--output", type=Path, default=PROBES)
    args = parser.parse_args()
    if args.steps < 1 or args.iterations < 1:
        parser.error("Provide positive step and iteration counts.")
    torch.manual_seed(42)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    cfg = EXPERIMENT_CONFIGS[DETAIL_MULTITASK_1024]
    rosters, digest = cohorts()
    train = rosters["train"]
    # 32 actual training views spanning all grades, with the production augmentation policy.
    sample = train.groupby("level", group_keys=False).sample(n=7, random_state=42).sample(frac=1, random_state=42).iloc[:32]
    loader = image_loader(sample, batch_size=cfg.batch_size, workers=0, augmentation=True)
    mean, std = loader.dataset.mean.cuda(), loader.dataset.std.cuda()
    batches = list(islice(loader, 4))
    inputs = transfer_detail_inputs(batches[0][0], device, mean, std)
    labels = batches[0][1].cuda()
    criterion = MultitaskLoss(grade_counts(train)).cuda()

    model = source_model(digest).cuda().eval()
    source_path = CLASSIFICATION_RESULTS / "fine_tuning" / DETAIL_FINETUNE_1024 / DETAIL_FINETUNE_1024 / LOCAL_RUN / "best_pr_auc_model.pt"
    original, _ = load_detail_dr01(source_path, device)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        expected = original(*inputs).flatten()
    del original
    model.freeze_for_probe()
    model.train()
    frozen_state = {k: v.detach().clone() for k, v in model.state_dict().items() if not k.startswith("severity.")}
    probe = torch.optim.AdamW(model.severity.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        scores = model.forward_heads(*inputs)
    torch.testing.assert_close(scores.dr01, expected, rtol=0, atol=0)
    F.binary_cross_entropy_with_logits(scores.severity, (labels >= 2).float()).backward()
    probe.step()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        torch.testing.assert_close(model.forward_heads(*inputs).dr01, expected, rtol=0, atol=0)
    for key, before in frozen_state.items():
        torch.testing.assert_close(model.state_dict()[key], before, rtol=0, atol=0)
    if any(p.grad is not None for module in (model.encoder, model.pool, model.classifier) for p in module.parameters()):
        raise RuntimeError("A frozen parameter received a gradient.")
    del scores, expected, frozen_state, probe, inputs, labels, model

    model = initialized_model(digest, PROBES).cuda().train()
    views, labels, _ = batches[0]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        losses = criterion.sums(model.forward_heads(*transfer_detail_inputs(views, device, mean, std)), labels.cuda())
    shared = (next(model.encoder.parameters()), model.pool.projection[0].weight)
    task_gradients = {}
    for task, loss in zip(("dr01", "severity"), losses, strict=True):
        grad = torch.autograd.grad(loss, shared, retain_graph=task == "dr01")
        norms = [value.norm().item() for value in grad]
        if not all(np.isfinite(value) and value > 0 for value in norms):
            raise RuntimeError(f"{task} did not reach both shared blocks.")
        task_gradients[task] = dict(zip(("encoder", "pool"), norms, strict=True))
    del losses, loss, grad
    optimizer = multitask_optimizer(model, cfg)
    sums, dr01_count, total = train_window(model, batches, criterion, optimizer, device, mean, std)
    if not sums.isfinite().all() or dr01_count == 0:
        raise RuntimeError("Smoke step failed.")
    gradients = {k: check_gradients(getattr(model, k)) for k in ("encoder", "pool", "classifier", "severity")}
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    for _ in range(args.steps):
        train_window(model, batches, criterion, optimizer, device, mean, std)
    torch.cuda.synchronize()
    train_perf = {"images_per_second": total * args.steps / (perf_counter() - start),
                  "batch_size": cfg.batch_size, "accumulation": len(batches), "steps": args.steps, **memory()}
    predictions = predict_heads(model, image_loader(sample, batch_size=8, workers=0), device)
    heldout_metrics = validation_heads(predictions, criterion, cfg.min_specificity)
    if not all(np.isfinite(value) for value in heldout_metrics.values()):
        raise RuntimeError("Non-finite smoke metrics.")
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output) as directory:
        path = Path(directory) / "smoke.pt"
        torch.save({"model_state_dict": model.state_dict(), "split_sha256": digest,
                    "classifier_dropout": model.classifier[2].p, "severity_kind": model.severity_kind,
                    "model_name": DETAIL_MULTITASK_1024, "image_size": 1024, "source_sha256": LOCAL_SHA}, path)
        hierarchy = load_hierarchy(path, .5, .95, device)
    del model, optimizer
    torch.cuda.empty_cache()
    previous = load_lens_dr01_hierarchy(ARCHIVE / "lens_dual_tiny_dr01_hierarchy_1024.pt", device)
    # Search cached train inputs for one routed and one skipped image.
    global_data = EyePACSDataset(sample, IMAGES_DIR, preprocessing="crop_clahe_resize",
                                 preprocessed_dir=PREPROCESSED_ROOT / "crop_clahe_resize_512", image_size=512,
                                 use_grade_labels=True)
    global_batch = torch.stack([global_data[i][0] for i in range(len(sample))]).cuda()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        go_local = hierarchy.global_branch(global_batch).argmax(1) < 2
    infer = {}
    for route, branch in ((True, "routed"), (False, "skipped")):
        index = (go_local == route).nonzero(as_tuple=True)[0][0].item()
        if route:
            views, _, _ = next(iter(image_loader(sample.iloc[index:index + 1], batch_size=1, workers=0)))
            local_views = transfer_detail_inputs(views, device, mean, std)
        else:
            local_views = (None, None)
        infer[branch] = {name: timing(network, global_batch[index:index + 1], local_views, args.iterations)
                         for name, network in (("original_1024", previous), ("multitask", hierarchy))}
    report = {"device": torch.cuda.get_device_name(), "training": train_perf, "inference_batch_1": infer,
              "smoke": {"frozen_dr01_bitwise": True, "gradient_l2": gradients, "count_dr01": dr01_count,
                        "count_total": total, "global_checkpoint_verified": True, "task_gradient_l2": task_gradients},
              "extra_parameters": sum(p.numel() for p in hierarchy.detail_branch.severity.parameters())}
    (args.output / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
