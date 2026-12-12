"""Cache deterministic 256-dimensional Detail embeddings once for both frozen probes."""
import torch

from src.classification.detail_data import transfer_detail_inputs
from src.classification.detail_multitask_data import LOCAL_SHA, atomic_save, image_loader, source_model


EMBEDDING_CACHE_VERSION = 1


def cache_key(rows, digest):
    return {
        "version": EMBEDDING_CACHE_VERSION, "split_sha256": digest, "source_sha256": LOCAL_SHA,
        "precision": "cuda_bf16", "images": rows.image.tolist(), "grades": rows.level.tolist(),
    }


@torch.no_grad()
def extract_embeddings(rows, digest, output, workers):
    output.mkdir(parents=True, exist_ok=True)
    model = source_model(digest).cuda().eval()
    model.freeze_for_probe()
    device = torch.device("cuda")
    keys, values = [], []
    split = rows.split.iloc[0]
    block_size = 2048
    for offset in range(0, len(rows), block_size):
        subset = rows.iloc[offset:offset + block_size]
        key = cache_key(subset, digest)
        path = output / f"{split}-{offset:05d}.pt"
        keys.append(path)
        if path.is_file():
            saved = torch.load(path, weights_only=True, map_location="cpu")
            check_cache(saved, key)
            values.append(saved)
            continue
        loader = image_loader(subset, batch_size=8, workers=workers)
        mean, std = loader.dataset.mean.cuda(), loader.dataset.std.cuda()
        features, logits, names = [], [], []
        for images, _, batch_names in loader:
            inputs = transfer_detail_inputs(images, device, mean, std)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                embedding = model.forward_embedding(*inputs)
                with torch.autocast("cuda", enabled=False):
                    pair_logit = model.classifier(embedding.float()).flatten()
            features.append(embedding.cpu())
            logits.append(pair_logit.cpu())
            names.extend(batch_names)
        if names != key["images"]:
            raise ValueError("Embedding extraction changed the image order.")
        saved = {"key": key, "embedding": torch.cat(features).float(), "dr01": torch.cat(logits)}
        check_cache(saved, key)
        atomic_save(saved, path)
        values.append(saved)
        print(f"{split} embeddings {offset + len(subset)}/{len(rows)}", flush=True)
    return {field: torch.cat([block[field] for block in values]) for field in ("embedding", "dr01")}


def check_cache(saved, key):
    count = len(key["images"])
    if (saved["key"] != key or saved["embedding"].shape != (count, 256)
            or saved["dr01"].shape != (count,)
            or not saved["embedding"].isfinite().all() or not saved["dr01"].isfinite().all()):
        raise ValueError("The embedding cache is invalid or belongs to a different checkpoint or roster.")
