"""Verify multitask weights and archived scores by replaying validation images."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import torch

from src.classification.detail_data import transfer_detail_inputs
from src.classification.detail_multitask import DETAIL_MULTITASK_1024, LensDetailMultitask
from src.classification.detail_multitask_data import GLOBAL_SHA, LOCAL_SHA, PROBES, cohorts, image_loader, validation_archive
from src.classification.evaluation import sha256_file
from src.classification.train_detail_multitask import CHECKPOINTS, initialized_model


FOCUS = (2, 3, 10)


def load_run(run, archive, digest):
    history = pd.read_csv(run / "history.csv", float_precision="round_trip").set_index("epoch")
    metadata = json.loads((run / "config.json").read_text(encoding="utf-8"))
    if (metadata["split_sha256"] != digest or metadata["sources"]["local_sha256"] != LOCAL_SHA
            or metadata["sources"]["global_sha256"] != GLOBAL_SHA):
        raise ValueError("Unexpected checkpoint sources or validation split.")
    if not history.index.is_unique:
        raise ValueError("Duplicate epochs in run history.")
    if not set(FOCUS) <= set(history.index):
        raise ValueError(f"Focused epochs missing from history: {set(FOCUS) - set(history.index)}")
    states, predictions, registry = {}, {}, {}
    for epoch, metrics in history.iterrows():
        path = run / "epochs" / f"epoch_{epoch:02d}.pt"
        state = torch.load(path, weights_only=True, map_location="cpu")
        if (state["epoch"], state["model_name"], state["split_sha256"], state["source_sha256"], state["image_size"]) != (
            epoch, DETAIL_MULTITASK_1024, digest, LOCAL_SHA, 1024,
        ):
            raise ValueError(f"Checkpoint identity mismatch: {path}")
        if any(not np.isclose(metrics[key], state["metrics"][key], rtol=0, atol=1e-12) for key in metrics.index):
            raise ValueError(f"Checkpoint metrics differ from the run history: {path}")
        frame = pd.read_csv(run / "epochs" / f"epoch_{epoch:02d}_validation.csv.gz", float_precision="round_trip",
                            dtype={"image": str, "dr01_logit": "float32", "severity_logit": "float32"}).set_index("image")
        if not frame.index.is_unique or set(frame.index) != set(archive.index) or not np.isfinite(frame.to_numpy()).all():
            raise ValueError(f"Invalid validation scores for epoch {epoch}.")
        frame = frame.reindex(archive.index)
        if not frame.grade.eq(archive.grade).all():
            raise ValueError(f"Validation grades were altered for epoch {epoch}.")
        for logit, probability in (("dr01_logit", "p_dr1"), ("severity_logit", "p_severity")):
            np.testing.assert_allclose(torch.from_numpy(frame[logit].to_numpy(dtype=np.float64)).sigmoid().numpy(),
                                       frame[probability], rtol=0, atol=2e-15)
        states[epoch] = state
        predictions[epoch] = frame
        registry[str(epoch)] = {"path": str(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}
    aliases = {}
    for monitor, filename in CHECKPOINTS.items():
        alias = torch.load(run / filename, weights_only=True, map_location="cpu")
        epoch = alias["epoch"]
        expected = states[epoch]["model_state_dict"]
        if (monitor != alias["checkpoint_monitor"] or epoch != history[monitor].idxmax()
                or set(alias["model_state_dict"]) != set(expected)
                or any(not torch.equal(val, alias["model_state_dict"][key]) for key, val in expected.items())):
            raise ValueError(f"Invalid best checkpoint alias: {filename}")
        aliases[filename] = {"epoch": epoch, "sha256": sha256_file(run / filename)}
    return history, states, predictions, {"epochs": registry, "aliases": aliases}


def model_from_state(state, device):
    model = LensDetailMultitask(state["classifier_dropout"], severity_kind=state["severity_kind"])
    model.load_state_dict(state["model_state_dict"], strict=True)
    model.encoder.to(memory_format=torch.channels_last)
    return model.eval().to(device)


@torch.inference_mode()
def replay(run, output, workers, complete=False):
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    rosters, digest = cohorts()
    roster = rosters["val"]
    archive = validation_archive(roster, digest)
    history, states, predicted, registry = load_run(run, archive, digest)
    verification_file = output / "checkpoint_verification.json"
    checked = {str(epoch): {"images": 0, "max_abs_logit_delta": 0.} for epoch in history.index}
    restored = False
    if complete and verification_file.is_file() and (output / "representation.npz").is_file():
        existing = json.loads(verification_file.read_text(encoding="utf-8"))
        if all(existing[field] == registry[field] for field in ("epochs", "aliases")):
            checked = existing["forward_replay"]
            restored = all(checked[str(epoch)]["images"] == len(roster) for epoch in FOCUS)
    epochs = [epoch for epoch in history.index if not restored or checked[str(epoch)]["images"] < len(roster)]
    if not epochs:
        return
    checked.update({str(epoch): {"images": 0, "max_abs_logit_delta": 0.} for epoch in epochs})
    models = {epoch: model_from_state(states[epoch], device) for epoch in epochs}
    source = None if restored else initialized_model(digest, PROBES).eval().to(device)
    all_names = roster.image.tolist()
    outputs = {epoch: {"embedding": [], "own": [], "source_readout": [], "epoch_readout": []} for epoch in FOCUS}
    source_embeddings = []
    loader = image_loader(roster, batch_size=8, workers=workers)
    mean, std = loader.dataset.mean.to(device), loader.dataset.std.to(device)
    for batch, (views, _, names) in enumerate(loader):
        images = transfer_detail_inputs(views, device, mean, std)
        if source is not None:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                original = source.forward_embedding(*images).float()
            source_embeddings.append(original.cpu().numpy())
        for epoch, model in models.items():
            if not complete and epoch not in FOCUS and batch >= 4:
                continue
            with torch.autocast("cuda", dtype=torch.bfloat16):
                embedding = model.forward_embedding(*images).float()
            own = torch.cat((model.classifier(embedding), model.severity(embedding)), dim=1).cpu().numpy()
            saved = predicted[epoch].loc[list(names), ["dr01_logit", "severity_logit"]].to_numpy()
            delta = float(np.max(np.abs(own - saved)))
            np.testing.assert_allclose(own, saved, atol=5e-5, rtol=0)
            item = checked[str(epoch)]
            item["images"] += len(names)
            item["max_abs_logit_delta"] = max(delta, item["max_abs_logit_delta"])
            if source is not None and epoch in FOCUS:
                values = outputs[epoch]
                values["embedding"].append(embedding.cpu().numpy())
                values["own"].append(own)
                values["source_readout"].append(
                    torch.cat((source.classifier(embedding), source.severity(embedding)), dim=1).cpu().numpy(),
                )
                values["epoch_readout"].append(
                    torch.cat((model.classifier(original), model.severity(original)), dim=1).cpu().numpy(),
                )
        if (batch + 1) % 100 == 0:
            print(f"Validation replay {(batch + 1) * 8}/{len(roster)}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    if source is not None:
        np.savez_compressed(output / "representation.npz", image=np.asarray(all_names),
                            source_embedding=np.concatenate(source_embeddings),
                            **{f"epoch_{epoch:02d}_{name}": np.concatenate(chunks)
                               for epoch, values in outputs.items() for name, chunks in values.items()})
    verification_file.write_text(json.dumps({**registry, "forward_replay": checked}, indent=2), encoding="utf-8")
    print(json.dumps(checked, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--complete", action="store_true", help="Replay every epoch on the full validation cohort.")
    args = parser.parse_args()
    replay(args.run, args.output, args.workers, args.complete)


if __name__ == "__main__":
    main()
