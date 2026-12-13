"""Real validation inputs for inference, training vectors for optimizer throughput."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.classification.dual_data import detail_cache, read_detail
from src.classification.lens_v4 import objective
from src.classification.lens_v4_data import ROOT, image_model, load_head, read_vectors
from src.classification.lesion_cache import normalized
from src.classification.train_lens_v4 import make_head
from src.data.preprocessing import load_rgb_image
from src.eyepacs_paths import PREPROCESSED_ROOT


def measure(step, batch, repetitions):
    for _ in range(5):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in range(repetitions)]
    begin = time.perf_counter()
    for start, end in events:
        start.record()
        step()
        end.record()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - begin
    ms = [a.elapsed_time(b) for a, b in events]
    return dict(batch=batch, repeats=repetitions, median_ms=float(np.median(ms)), p95_ms=float(np.quantile(ms, .95)),
                images_s=batch * repetitions / elapsed,
                peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)


@torch.inference_mode()
def images(head, rows, vectors, digest, repeats):
    model = image_model(head, digest, "cuda")
    names = rows["val"].image.tolist()[:8]
    small = [load_rgb_image(PREPROCESSED_ROOT / "crop_clahe_resize_512" / f"{n}.png") for n in names]
    x = normalized(small, "cuda")
    args = [x]
    if head.has_detail:
        full = [read_detail(detail_cache(1024) / f"{n}.png", 1024) for n in names]
        args.extend([normalized([i for i, _ in full], "cuda"),
                     torch.from_numpy(np.stack([s for _, s in full])).unsqueeze(1).cuda()])
    actual = model.features(*args)
    expected = vectors["val"][:len(names)].cuda()
    if not head.has_detail:
        expected[:, 192:] = 0
    cosine = torch.nn.functional.cosine_similarity
    global_sim = float(cosine(actual[:, :192], expected[:, :192]).min())
    local_sim = float(cosine(actual[:, 192:], expected[:, 192:]).min()) if head.has_detail else None
    if global_sim < .99 or (local_sim is not None and local_sim < .99):
        raise ValueError(f"Image-to-vector parity failed: {global_sim}, {local_sim}")
    p, q = head(actual).softmax(1), head(expected).softmax(1)
    if not p.isfinite().all() or not q.isfinite().all():
        raise ValueError("Non-finite predictions")
    results = []
    for batch in (1, 4, 8):
        sliced = [a[:batch] for a in args]
        results.append(measure(lambda: model(*sliced), batch, repeats))
    return dict(params=sum(v.numel() for v in model.parameters()), variant=head.variant,
                min_cosine_global=global_sim, min_cosine_detail=local_sim,
                max_prob_diff=float((p-q).abs().max()), disagreements=int((p.argmax(1)!=q.argmax(1)).sum()),
                batches=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--output", type=Path, default=ROOT / "benchmark.json")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("Positive repetition count required")
    torch.set_num_threads(3)
    torch.manual_seed(42)
    rows, vectors, provenance = read_vectors()
    out = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), precision="BF16 encoders, FP32 head",
               input="normalized GPU tensors, no disk or decoding", inference=[])
    if args.runs:
        heads = []
        for run in args.runs:
            head, cfg, _ = load_head(run, last=True)
            if cfg["data"] != provenance:
                raise ValueError("Expected matched full-roster checkpoints")
            heads.append(head)
    else:
        heads = [make_head(v, vectors["train"]) for v in ("factor_g", "split")]
    for head in heads:
        torch.cuda.empty_cache()
        out["inference"].append(images(head, rows, vectors, provenance["manifest_sha256"], args.repeats))
        head.cpu()
    torch.cuda.empty_cache()
    head = make_head("split", vectors["train"]).cuda().train()
    optim = torch.optim.AdamW(head.parameters(), lr=3e-4)
    x = vectors["train"][:256].cuda()
    y = torch.tensor(rows["train"].level.tolist()[:256], device="cuda")

    def step():
        optim.zero_grad(set_to_none=True)
        loss, _ = objective(head(x), y)
        loss.backward()
        optim.step()

    out["training_step"] = measure(step, len(x), args.repeats)
    if not all(torch.isfinite(p).all() for p in head.parameters()):
        raise FloatingPointError("Non-finite optimizer step")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
