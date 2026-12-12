"""Replay frozen 768-pixel Detail checkpoints on the original 1024-pixel validation cache."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from src.classification.detail_data import transfer_detail_inputs
from src.classification.detail_dr01 import DETAIL_FINETUNE_1024, LensDetailFinetune
from src.classification.detail_transfer import DETAIL_768_CHECKPOINTS, load_detail_768_transfer, load_dual_detail
from src.classification.presets import EXPERIMENT_CONFIGS
from src.classification.train_detail_dr01 import detail_metrics, detail_roster
from src.classification.training import create_dataloader


@torch.inference_mode()
def compare(archive, output, workers):
    torch.set_num_threads(2)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("The archived validation comparison requires CUDA BF16.")
    torch.backends.cudnn.benchmark = False
    rows, counts, digest = detail_roster()
    expected = rows.loc[rows.split.eq("val")].set_index("image")
    archived_info = json.loads((archive / "source_models.json").read_text())
    if archived_info["split_sha256"] != digest:
        raise ValueError("The archived validation roster differs from clean_dataset.")
    old = pd.read_csv(archive / "validation_logits.csv", dtype={"image": str, "patient_id": str},
                      float_precision="round_trip").set_index("image")
    old = old.loc[old.grade.lt(2)]
    if (not old.index.is_unique or set(old.index) != set(expected.index)
            or not old.grade.eq(expected.level.reindex(old.index)).all()
            or not old.patient_id.eq(expected.patient_id.reindex(old.index)).all()):
        raise ValueError("768 validation IDs or labels do not match the manifest.")
    device = torch.device("cuda")
    models, records = {}, {}
    for epoch in DETAIL_768_CHECKPOINTS:
        models[epoch], records[epoch] = load_detail_768_transfer(epoch, digest, device)
    models[56] = LensDetailFinetune()
    head_56, records[56] = load_dual_detail(models[56], digest)
    models[56].encoder.to(memory_format=torch.channels_last)
    models[56].classifier = head_56
    for epoch, model in models.items():
        if records[epoch]["sha256"] != archived_info["models"][f"local{epoch:02d}"]["sha256"]:
            raise ValueError(f"The 768 replay used different weights for epoch {epoch}.")
        model.to(device).eval().requires_grad_(False)
    cfg = replace(EXPERIMENT_CONFIGS[DETAIL_FINETUNE_1024], batch_size=8, num_workers=workers, persistent_workers=False)
    loader = create_dataloader(rows, "val", cfg, include_names=True)
    mean, std = loader.dataset.mean.to(device), loader.dataset.std.to(device)
    batches = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for i, (images, grade, ids) in enumerate(loader, 1):
            tensors = transfer_detail_inputs(images, device, mean, std)
            frame = pd.DataFrame({"image": ids, "grade": grade.int().numpy()})
            for epoch, model in models.items():
                if epoch == 56:
                    z = head_56(model.forward_embedding(*tensors)).float()
                    margin = z[:, 1] - z[:, 0]
                else:
                    margin = model(*tensors)[:, 0]
                frame[f"local{epoch:02d}_logit"] = margin.cpu().numpy()
                frame[f"local{epoch:02d}_probability"] = margin.double().sigmoid().cpu().numpy()
            batches.append(frame)
            if i % 100 == 0:
                print(f"{i * cfg.batch_size}/{len(loader.dataset)}", flush=True)
    data = pd.concat(batches, ignore_index=True).set_index("image")
    if not data.index.is_unique or set(data.index) != set(old.index) or not data.grade.eq(old.grade.reindex(data.index)).all():
        raise ValueError("1024 validation predictions do not match the 768 cohort.")
    data.insert(0, "patient_id", old.patient_id.reindex(data.index))
    data.to_csv(output / "validation_1024.csv")
    summaries = []
    for size, frame in ((768, old), (1024, data)):
        for epoch in models:
            local_frame = frame[["grade", f"local{epoch:02d}_logit", f"local{epoch:02d}_probability"]].copy()
            local_frame.columns = ["grade", "dr01_logit", "p_dr1"]
            values = detail_metrics(local_frame, (counts["train"][0] / counts["train"][1]) ** .5)
            summaries.append({"size": size, "source_epoch": epoch, **values})
    summary = pd.DataFrame(summaries)
    summary.to_csv(output / "resolution_comparison.csv", index=False)
    priorities = ["val_dr01_roc_auc", "val_dr01_pr_auc", "val_binary_spec90_recall", "val_binary_spec95_recall"]
    eligible = summary.loc[summary["size"].eq(1024) & summary.source_epoch.isin(DETAIL_768_CHECKPOINTS)].copy()
    eligible["rank"] = eligible[priorities].rank(ascending=False).mean(axis=1)
    selected = eligible.sort_values(["rank", *priorities], ascending=[True, False, False, False, False]).iloc[0]
    chosen = int(selected.source_epoch)
    (output / "selection.json").write_text(json.dumps({
        "source": records[chosen], "split_sha256": digest, "validation_count": len(expected),
        "rule": "Best mean rank for ROC-AUC, PR-AUC and recalls at specificity 90% and 95% among compatible binary heads.",
    }, indent=2))
    print(summary[["size", "source_epoch", *priorities, "val_unweighted_bce"]].to_string(index=False), flush=True)
    print("Selected", chosen, flush=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
    for ax, size, frame in zip(axes, (768, 1024), (old, data), strict=True):
        for grade, color in ((0, "#36778e"), (1, "#ba543a")):
            ax.hist(frame.loc[frame.grade.eq(grade), f"local{chosen:02d}_probability"], bins=25,
                    range=(0, 1), density=True, histtype="stepfilled", alpha=.55, label=f"DR{grade}", color=color)
        ax.set(title=f"Epoka {chosen} · {size} px", xlabel="P(DR1)", ylabel="Gęstość")
        ax.legend(frameon=False)
    fig.savefig(output / "rozklady-dr01.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    compare(args.archive, args.output, args.workers)
