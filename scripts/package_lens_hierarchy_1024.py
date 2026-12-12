"""Verify, package and benchmark the selected 1024 hierarchy without training."""
import argparse
import gc
import json
from pathlib import Path
from statistics import median, quantiles
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from torch import nn

from collect_lens_hierarchy_1024 import DetailImages
from compare_lens_dr01_hierarchy import load_inputs
from src.classification.dataset import EyePACSDataset
from src.classification.detail_data import transfer_detail_inputs
from src.classification.detail_dr01 import LensDetailFinetune
from src.classification.evaluation import read_dataset, sha256_file
from src.classification.lens_dr01_hierarchy import MODEL_NAME_1024, load_lens_dr01_hierarchy
from src.classification.lens_dual import patch_boxes
from src.classification.lens_net import LENSNet, SpatialAttentionPool
from src.classification.presets import FIVE_CLASS_CONFIGS, IMAGES_DIR
from src.classification.training import prepared_image_directory


def macs(model, call):
    results = []

    def count(layer, inputs, out):
        if isinstance(layer, nn.Conv2d):
            results.append(out.numel() * layer.weight[0].numel())
        elif isinstance(layer, nn.Linear):
            results.append(out.numel() * layer.in_features)
        else:
            results.append(2 * inputs[0].numel())

    hooks = [layer.register_forward_hook(count) for layer in model.modules()
             if isinstance(layer, (nn.Conv2d, nn.Linear, SpatialAttentionPool))]
    try:
        call()
    finally:
        for hook in hooks:
            hook.remove()
    return sum(results)


def time_cuda(fn):
    for _ in range(15):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times = []
    for _ in range(75):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return {"median_ms": median(times), "p95_ms": quantiles(times, n=20)[18],
            "peak_allocated_MiB": torch.cuda.max_memory_allocated() / 2**20,
            "peak_reserved_MiB": torch.cuda.max_memory_reserved() / 2**20}


@torch.inference_mode()
def package(source, previous, directory):
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    data, verified, digest = load_inputs(source)
    props = json.loads((directory / "source_models.json").read_text())
    decision = json.loads((directory / "decision.json").read_text())
    if not decision["deployment_pass"]:
        raise ValueError("The hierarchy was not supported by the nested validation comparison.")
    key = decision["checkpoint"]
    record = props["specialists"][key][0]
    original = torch.load(previous / "lens_dual_tiny_dr01_hierarchy.pt", weights_only=True, map_location="cpu", mmap=True)
    global_record = verified["global"]
    if original["sources"]["global"]["sha256"] != global_record["sha256"] or sha256_file(Path(record["filename"])) != record["sha256"]:
        raise ValueError("The package checkpoint sources differ from the study.")
    baseline = torch.load(global_record["filename"], weights_only=True, map_location="cpu", mmap=True)["model_state_dict"]
    global_state = {f"global_branch.{name}": tensor for name, tensor in baseline.items()}
    if not all(torch.equal(value, original["state_dict"][name]) for name, value in global_state.items()):
        raise ValueError("The previous hierarchy has a different global branch.")
    specialist = torch.load(record["filename"], weights_only=True, map_location="cpu", mmap=True)
    if specialist["image_size"] != 1024 or specialist["split_sha256"] != digest or specialist["epoch"] != record["epoch"]:
        raise ValueError("Unexpected specialist input, split or epoch.")
    state = {**global_state, **{f"detail_branch.{name}": tensor for name, tensor in specialist["model_state_dict"].items()}}
    bundle = {
        "version": 1, "model_name": MODEL_NAME_1024, "state_dict": state,
        "original_detail": False, "local_dropout": specialist["classifier_dropout"],
        "global_architecture": original["global_architecture"], "detail_image_size": 1024, "split_sha256": digest,
        "threshold": decision["threshold"], "sources": {"global": global_record, key: record},
    }
    pending = directory / f"{MODEL_NAME_1024}.pt.pending"
    with pending.open("xb") as file:
        torch.save(bundle, file)
    reloaded = load_lens_dr01_hierarchy(pending)
    if (reloaded.detail_image_size != 1024 or reloaded.threshold != decision["threshold"]
            or any(p.requires_grad for p in reloaded.parameters()) or reloaded.training
            or not all(torch.equal(tensor, state[name]) for name, tensor in reloaded.state_dict().items())):
        raise ValueError("Round-trip hierarchy weights or configuration differ.")
    with torch.device("meta"):
        g = LENSNet("lens_tiny", **bundle["global_architecture"]).eval()
        d = LensDetailFinetune().eval()
        g_macs = macs(g, lambda: g(torch.empty(1, 3, 512, 512)))
        d_macs = macs(d, lambda: d.classifier(d.forward_embedding(torch.empty(1, 3, 1024, 1024))))
        d_macs += len(patch_boxes(1024, 1024)) * 256
    del baseline, global_state, specialist, bundle, state, original
    gc.collect()

    q = pd.read_csv(directory / "val_detail.csv.gz", dtype={"image": str}, float_precision="round_trip").set_index("image")
    dr01 = data.global_label.lt(2)
    p = data[[f"p{i}" for i in range(5)]].to_numpy()
    gaps = np.sort(p, axis=1)[:, -1] - np.sort(p, axis=1)[:, -2]
    keep = data.index[(~dr01) & (gaps > .1)][:4]
    route = data.index[dr01 & (gaps > .1) & (q[f"{key}_probability"].reindex(data.index) - decision["threshold"]).abs().gt(.05)][:4]
    selected = [*route, *keep]
    roster, _ = read_dataset("clean_dataset")
    rows = roster.loc[roster.split.eq("val")].set_index("image").loc[selected].reset_index()
    cfg = FIVE_CLASS_CONFIGS["lens_dual_tiny_5class_f2"]
    global_data = EyePACSDataset(rows, IMAGES_DIR, preprocessing=cfg.preprocessing,
                               preprocessed_dir=prepared_image_directory(cfg), use_grade_labels=True)
    detail_data = DetailImages(selected)
    device = torch.device("cuda")
    global_image = torch.stack([global_data[i][0] for i in range(len(rows))]).to(device)
    detail_views = tuple(torch.stack(items) for items in zip(*(detail_data[i][0] for i in range(len(rows))), strict=True))
    detail, mask = transfer_detail_inputs(detail_views, device, global_data.mean.to(device), global_data.std.to(device))
    model = reloaded.to(device)
    calls = []
    hook = model.detail_branch.register_forward_pre_hook(lambda module, args: calls.append(len(args[0])))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prediction = model(global_image, detail, mask).cpu().numpy()
        wanted = data.loc[selected, "global_label"].to_numpy(copy=True)
        wanted[:len(route)] = q.loc[route, f"{key}_probability"] >= model.threshold
        if not np.array_equal(prediction, wanted) or calls != [len(route)]:
            raise ValueError(f"Replayed outputs or routing differ: {prediction}, {wanted}, {calls}.")
        route_case = tuple(x[:1] for x in (global_image, detail, mask))
        keep_case = global_image[len(route):len(route) + 1]
        # Drop the mixed-batch storage when measuring batch size 1.
        route_case = tuple(x.clone() for x in route_case)
        keep_case = keep_case.clone()
        del global_image, detail, mask
        hook.remove()
        torch.cuda.empty_cache()
        routed_time = time_cuda(lambda: model(*route_case))
        torch.cuda.empty_cache()
        times = {"routed": routed_time, "skipped": time_cuda(lambda: model(keep_case))}
    stats = {
        "parameters": sum(p.numel() for p in model.parameters()),
        "global_gmac": g_macs / 1e9, "detail_gmac": d_macs / 1e9,
        "routed_gmac": (g_macs + d_macs) / 1e9, "mean_gmac": (g_macs + d_macs * dr01.mean()) / 1e9,
        "routed_fraction": float(dr01.mean()), "routed_count": int(dr01.sum()),
        "latency_batch_size_1_bf16": times, "roundtrip_verified_cases": len(selected),
        "global_weights": "bitwise identical to KD epoch 72 and the previous hierarchy",
    }
    pending.rename(directory / f"{MODEL_NAME_1024}.pt")
    (directory / "performance.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "previous_hierarchy", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    from src.classification.result_paths import resolve_result_path

    package(*(resolve_result_path(path) for path in (args.source, args.previous_hierarchy, args.output)))
