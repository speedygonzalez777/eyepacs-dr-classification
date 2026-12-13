"""Measure marginal GPU readout cost with a single shared Detail 1024 encoder."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(run_id, context):
    import torch
    import torch.nn.functional as F

    from src.classification.detail_data import transfer_detail_inputs
    from src.classification.detail_multitask_data import image_loader, source_model
    from src.classification.detail_spatial_cache import BOXES, STORE, check, decode_ma, models, ownership, shards, sources
    from src.classification.eval_detail_spatial import REPOOL, peak_context, top_means
    from src.classification.train_detail_repool import ROOT, PoolClassifier

    rows, info = sources(run_id)
    encoders, probes, decoder = models(run_id, info)
    probe = probes[1 if context else 0]
    encoder = source_model(info["split_sha256"]).eval().requires_grad_(False).cuda()
    if context:
        weights = ROOT / "lens_detail_5class_repool_pretrained" / REPOOL.parent.name / "last_checkpoint.pt"
        ck = torch.load(weights, weights_only=True, map_location="cpu")["checkpoint"]
        head = PoolClassifier()
        head.load_state_dict(ck["model_state_dict"], strict=True)
        encoder.encoder, encoder.pool = encoders[1], head.pool.cuda().eval()
    path, key = next(shards(rows["val"], info, run_id))
    cached = torch.load(path, weights_only=True, map_location="cpu")
    check(cached, key)
    batches = image_loader(rows["val"].iloc[:8], batch_size=8, workers=0)
    images, _, names = next(iter(batches))
    if list(names) != key["ids"][:8]:
        raise ValueError("Non-matching batch")
    rgb, support = transfer_detail_inputs(images, torch.device("cuda"), batches.dataset.mean.cuda(),
                                          batches.dataset.std.cuda())
    owned = ownership("cuda")

    def forward(extra):
        patches = torch.stack([rgb[:, :, y:h, x:w] for y, x, h, w in BOXES], 1)
        mask = torch.stack([support[:, :, y:h, x:w] for y, x, h, w in BOXES], 1)
        x = patches.flatten(0, 1).contiguous(memory_format=torch.channels_last)
        maps = list(encoder.encoder.spatial_features(x))
        projected = encoder.encoder.project_features(maps).view(8, 16, -1)
        pooled = encoder.pool(projected, mask.flatten(2).any(2))[0]
        if not extra:
            return pooled, None
        field, hidden = decode_ma(decoder, maps) if context == "decoder" else probe.localize(maps)
        valid = F.avg_pool2d(mask.flatten(0, 1).float(), 4).view(8, 16, 72, 72) >= .5
        valid = (valid & owned).flatten(2)
        peaks, pos = field.view(8, 16, -1).masked_fill(~valid, -torch.inf).max(2)
        if context:
            c = hidden.shape[1]
            local = hidden.flatten(2).gather(2, pos.view(-1, 1, 1).expand(-1, c, 1))
            return pooled, peak_context(peaks, valid.any(2), local.view(8, 16, c).float())
        return pooled, top_means(peaks, valid.any(2))

    extra = ((decoder.lateral, decoder.spatial) if context == "decoder" else
             (probe.lateral, probe.local, probe.output))
    result = {"gpu": torch.cuda.get_device_name(), "batch": 8, "timings_ms": [[], []],
              "extra_parameters": sum(p.numel() for m in extra for p in m.parameters())}
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for _ in range(4):
            a, _ = forward(False)
            b, peaks = forward(True)
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        x, valid = cached[context or "detail"][:8].cuda(), cached["valid"][:8].cuda()
        expected = (peak_context(x[:, :, 0], valid, x[:, :, 3 if context == "decoder" else 4:][:, :, :peaks.shape[1]-5])
                    if context else top_means(x[:, :, 0], valid))
        torch.testing.assert_close(peaks, expected, atol=1e-5, rtol=1e-5)
        for condition in (0, 1, 1, 0, 0, 1):
            torch.cuda.synchronize()
            t = perf_counter()
            for _ in range(16):
                forward(condition)
            torch.cuda.synchronize()
            result["timings_ms"][condition].append((perf_counter()-t)*1000/16)
    baseline, extended = [sorted(v)[1] for v in result["timings_ms"]]
    result.update(base_ms=baseline, with_spatial_ms=extended, overhead=extended/baseline-1)
    print(result)
    filename = f"benchmark_{context}.json" if context else "benchmark.json"
    (STORE / run_id / filename).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--context", choices=("pretrained", "decoder"))
    args = parser.parse_args()
    main(args.run_id, args.context)
