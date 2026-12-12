"""Audit hard examples on train, with validation used only as a diagnostic reference."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.special import expit, log_softmax, logit
import torch

from collect_lens_hierarchy_1024 import load_original_dual
from scripts.collect_lens_hem import CHECKPOINT, MULTITASK, OUTPUT, check_scores, provenance
from src.classification.dataset import EyePACSDataset
from src.classification.detail_embedding_cache import cache_key, check_cache
from src.classification.detail_multitask_data import ARCHIVE, GLOBAL_SHA, LOCAL_SHA, PROBES, cohorts, load_hierarchy, validation_archive
from src.classification.detail_multitask_eval import decisions, hierarchy_log_probabilities
from src.classification.dual_data import DualEyePACSDataset
from src.classification.evaluation import sha256_file
from src.classification.presets import FIVE_CLASS_CONFIGS
from src.classification.training import prepared_image_directory
from src.eyepacs_paths import CLASSIFICATION_RESULTS, CLEAN_DATASET_MANIFEST, DATASET_ROOT, PROJECT_ROOT


GLOBAL_CACHE = CLASSIFICATION_RESULTS / "hierarchy/lens_dual_tiny_dr01/hierarchy_validation/1796687901774/train_global.csv.gz"
MODELS = ("global", "dual", "ep15", "multitask")


def aligned(path, images, *, require_patient=False):
    frame = pd.read_csv(path, dtype={"image": str, "patient_id": str}, float_precision="round_trip").set_index("image")
    if not frame.index.is_unique or set(frame.index) != set(images.index):
        raise ValueError(f"Image IDs in {path} differ from the requested cohort.")
    frame = frame.reindex(images.index)
    if ("grade" in frame and not frame.grade.eq(images.level).all()
            or require_patient and not frame.patient_id.eq(images.patient_id).all()):
        raise ValueError(f"Labels or patients in {path} disagree with the roster.")
    return frame


def probabilities(frame, prefix):
    p = frame[[f"{prefix}{i}" for i in range(5)]].to_numpy(dtype=np.float64)
    if not np.all((p > 0) & (p < 1)) or not np.allclose(p.sum(1), 1., atol=1e-12, rtol=0):
        raise ValueError("Invalid cached five-class probabilities.")
    return p


def load_old_head(roster, digest):
    parts = []
    for offset in range(0, len(roster), 2048):
        rows = roster.iloc[offset:offset + 2048]
        path = PROBES / "embeddings" / f"{rows.split.iloc[0]}-{offset:05d}.pt"
        saved = torch.load(path, weights_only=True, map_location="cpu")
        check_cache(saved, cache_key(rows, digest))
        parts.append(saved["dr01"].double().numpy())
    return np.concatenate(parts)


@torch.inference_mode()
def spotcheck_global_and_dual(roster, image_dir, global_p, dual_p, records, digest, thresholds):
    # Check both caches against independent forward passes at the archived batch size.
    sample_idx = roster.groupby("level").sample(n=6, random_state=42).index.to_list()
    sample_idx.extend([i for i in range(len(roster)) if i not in set(sample_idx)][:2])
    subset = roster.iloc[sample_idx]
    device = torch.device("cuda")
    model = load_hierarchy(CHECKPOINT, *thresholds, device).global_branch
    dual = load_original_dual(records["local56"], digest).to(device, memory_format=torch.channels_last)
    cfg = FIVE_CLASS_CONFIGS["lens_dual_tiny_5class_f2"]
    options = dict(preprocessing=cfg.preprocessing, preprocessed_dir=prepared_image_directory(cfg), use_grade_labels=True)
    glob = EyePACSDataset(subset, image_dir, **options)
    paired = DualEyePACSDataset(subset, image_dir, detail_size=768, **options)
    logs = {}
    for name, head, inputs, archived in (("global", model, glob, global_p), ("dual", dual, paired, dual_p)):
        chunks = []
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for views, _ in torch.utils.data.DataLoader(inputs, batch_size=8):
                views = views if isinstance(views, (tuple, list)) else (views,)
                chunks.append(head(*(view.to(device) for view in views)).double().softmax(dim=1).cpu().numpy())
        actual = np.concatenate(chunks)
        expected = archived[sample_idx]
        delta = float(np.max(np.abs(actual - expected)))
        if delta > .005 or not np.array_equal(actual.argmax(1), expected.argmax(1)):
            raise ValueError(f"Archived {name} train cache failed replay (maximum delta {delta:g}).")
        logs[name] = {"images": len(sample_idx), "max_probability_delta": delta}
    return logs


def scores_for(output, image_dir):
    rosters, digest = cohorts()
    train, val = rosters["train"], rosters["val"]
    source = json.loads((ARCHIVE / "source_models.json").read_text(encoding="utf-8"))
    records = source["previous"]
    ep15_record, = source["specialists"]["ep15"]
    if (source["split_hash"] != digest or records["global"]["sha256"] != GLOBAL_SHA
            or ep15_record["sha256"] != LOCAL_SHA):
        raise ValueError("Unexpected archival sources.")
    for record, epoch in ((records["global"], 72), (records["local56"], 56), (ep15_record, 15)):
        if record["epoch"] != epoch or sha256_file(Path(record["filename"])) != record["sha256"]:
            raise ValueError(f"Unexpected checkpoint: {record['filename']}")
    deployed = json.loads((MULTITASK / "selection.json").read_text(encoding="utf-8"))["deployment"]
    if deployed["checkpoint"] != "epoch_10":
        raise ValueError("Unexpected multitask reference thresholds.")
    thresholds = (deployed["dr01_threshold"], deployed["severity_threshold"])
    train_ids = train.set_index("image")
    global_frame = aligned(GLOBAL_CACHE, train_ids, require_patient=True)
    global_train = probabilities(global_frame, "p")
    if not global_frame.global_label.eq(global_train.argmax(1)).all():
        raise ValueError("Archived training labels disagree with cached global scores.")
    dual_train = probabilities(aligned(ARCHIVE / "train_dual.csv.gz", train_ids), "dual_p")
    local_train = load_old_head(train, digest)
    routed_reference = pd.read_csv(ARCHIVE / "train_detail.csv.gz", dtype={"image": str}).set_index("image")
    if (not routed_reference.index.is_unique or set(routed_reference.index) != set(train_ids.index[global_train.argmax(1) < 2])):
        raise ValueError("Partial epoch-15 archive differs from the training route.")
    np.testing.assert_allclose(expit(pd.Series(local_train, index=train_ids.index).loc[routed_reference.index]),
                               routed_reference.ep15_probability, atol=1e-14, rtol=0)
    multitask = check_scores(torch.load(output / "multitask_train_scores.pt", weights_only=True, map_location="cpu"),
                            provenance(CHECKPOINT, digest, train)).numpy().astype(np.float64)
    spotchecks = spotcheck_global_and_dual(train, image_dir, global_train, dual_train, records, digest, thresholds)

    reference = validation_archive(val, digest).reindex(val.image)
    local_val = load_old_head(val, digest)
    available = reference.ep15_probability.notna()
    np.testing.assert_allclose(expit(local_val[available]), reference.ep15_probability[available], atol=1e-14, rtol=0)
    mt_val = aligned(MULTITASK / "epochs/epoch_10_validation.csv.gz", val.set_index("image"))
    multi_val = mt_val[["dr01_logit", "severity_logit"]].to_numpy(dtype=np.float32).astype(np.float64)
    audit = {"split_sha256": digest, "checkpoints": {
        "global": records["global"], "dual": records["local56"], "ep15": {k: ep15_record[k] for k in ("epoch", "sha256", "filename")},
        "multitask": {"epoch": 10, "sha256": sha256_file(CHECKPOINT), "filename": str(CHECKPOINT)},
    }, "cache_replay": spotchecks, "cached_ep15_train_verified_overlap": len(routed_reference),
        "thresholds": {"ep15": .5, "multitask_dr01": thresholds[0], "severity": thresholds[1]}}
    return (
        build_cases(train, np.log(global_train), np.log(dual_train), local_train, multitask, thresholds),
        build_cases(val, reference[[f"z{i}" for i in range(5)]].to_numpy(), np.log(probabilities(reference, "dual_p")),
                    local_val, multi_val, thresholds),
        audit,
    )


def build_cases(roster, logits, dual_logp, local, multi, thresholds):
    y = roster.level.to_numpy()
    g = logits.argmax(1)
    early = y < 2
    routed = g < 2
    pair, severity = multi.T
    outcome, promoted = decisions(logits, expit(pair), expit(severity), thresholds)
    grade_models = {
        "global": (g, log_softmax(logits, axis=1)),
        "dual": (dual_logp.argmax(1), dual_logp),
        "ep15": (np.where(routed, local >= 0, g), hierarchy_log_probabilities(logits, local)),
        "multitask": (outcome, hierarchy_log_probabilities(logits, pair, severity)),
    }
    columns = {"routed": routed, "promoted": promoted, "global_restricted_grade": logits[:, 2:].argmax(1) + 2,
               "misrouted_advanced": routed & ~early, "false_promotion": promoted & early,
               "false_promotion_to_dr2": promoted & early & (outcome == 2),
               "dr2_corrected_by_gate": promoted & (y == 2) & (outcome == 2)}
    for name, (labels, logp) in grade_models.items():
        assigned = logp[np.arange(len(y)), y]
        columns.update({f"{name}_prediction": labels, f"{name}_p_true": np.exp(assigned),
                        f"{name}_ce": -assigned, **{f"{name}_p{i}": np.exp(logp[:, i]) for i in range(5)}})
    dr01_logits = (logits[:, 1] - logits[:, 0], dual_logp[:, 1] - dual_logp[:, 0], local, pair)
    for name, z in zip(MODELS, dr01_logits, strict=True):
        signed = (2 * y.clip(0, 1) - 1) * z
        columns.update({f"{name}_dr01_prediction": (z >= 0).astype(int), f"{name}_dr01_logit": z, f"{name}_dr01_p": expit(z),
                        f"{name}_dr01_signed_margin": np.where(early, signed, np.nan),
                        f"{name}_dr01_p_true": np.where(early, expit(signed), np.nan),
                        f"{name}_dr01_bce": np.where(early, np.logaddexp(0., -signed), np.nan)})
    severity_margin = np.where(early, -severity, severity)
    columns.update(p_severity=expit(severity), severity_label=~early, severity_margin=severity_margin,
                   severity_p_true=expit(severity_margin), severity_bce=np.logaddexp(0., -severity_margin),
                   severity_prediction_05=severity >= 0, severity_prediction_at_gate=severity >= logit(thresholds[1]),
                   multitask_dr01_margin_to_threshold=pair - logit(thresholds[0]))
    frame = roster[["image", "patient_id", "split", "level"]].set_index("image").assign(**columns)
    for endpoint, names, use in (
        ("five_class", [f"{m}_prediction" for m in MODELS], np.ones(len(y), dtype=bool)),
        ("dr01", [f"{m}_dr01_prediction" for m in MODELS], early),
    ):
        labels = frame[names].to_numpy()
        n_correct = (labels == y[:, None]).sum(axis=1)
        agreement = np.all(labels == labels[:, :1], axis=1)
        frame[f"{endpoint}_n_correct"] = np.where(use, n_correct, np.nan)
        frame[f"{endpoint}_agreement"] = agreement & use
        frame[f"{endpoint}_all_wrong"] = (n_correct == 0) & use
        frame[f"{endpoint}_complementary"] = (n_correct > 0) & (n_correct < len(MODELS)) & use
    frame["mean_grade_ce"] = frame[[f"{m}_ce" for m in MODELS]].mean(axis=1)
    frame["dr01_median_bce"] = frame[[f"{m}_dr01_bce" for m in MODELS]].median(axis=1)
    return frame


def within_grade_rank(frame, values):
    return values.groupby(frame.level).rank(pct=True)


def mining_scores(train):
    early = train.loc[train.level.lt(2)]
    # Rank within grade so DR0 volume cannot erase DR1. Keep high-BCE and near-boundary signals.
    centered = early[["ep15_dr01_logit", "multitask_dr01_logit"]].abs().min(axis=1)
    severity_cut = float(early.loc[early.routed, "p_severity"].quantile(.995, interpolation="higher"))
    train["mining_false_promotion"] = train.level.lt(2) & train.routed & train.p_severity.ge(severity_cut)
    severity_priority = train.misrouted_advanced | train.mining_false_promotion
    train["dr01_hardness"] = (.70 * within_grade_rank(early, early.dr01_median_bce)
                             + .20 * within_grade_rank(early, -centered)
                             + .10 * (~early.dr01_agreement))
    train["severity_hardness"] = .80 * within_grade_rank(train, train.severity_bce) + .20 * severity_priority
    for task, scoped, priority in (
        ("dr01", early.index, train.routed & train.dr01_complementary),
        ("severity", train.index, severity_priority),
    ):
        keep = train.loc[scoped]
        # A capped bonus, then normalize within class to preserve the original prevalence.
        score = 1 + .35 * ((keep[f"{task}_hardness"] - .75) / .25).clip(0, 1) + .15 * priority.loc[scoped]
        train[f"{task}_candidate_weight"] = score / score.groupby(keep.level).transform("mean")
    return severity_cut


def summaries(train, val, output):
    both = pd.concat((train, val))
    counts, quantiles, overlap, tails = [], [], [], []
    q = np.array([0, .1, .25, .5, .75, .9, .95, .99, 1])
    for (split, grade), group in both.groupby(["split", "level"]):
        row = {"split": split, "grade": grade, "images": len(group), "patients": group.patient_id.nunique()}
        for model in MODELS:
            row[f"{model}_wrong"] = int(group[f"{model}_prediction"].ne(grade).sum())
            if grade < 2:
                row[f"{model}_dr01_wrong"] = int(group[f"{model}_dr01_prediction"].ne(grade).sum())
        for key in ("misrouted_advanced", "false_promotion", "false_promotion_to_dr2", "dr2_corrected_by_gate",
                    "five_class_all_wrong", "five_class_agreement", "five_class_complementary",
                    "dr01_all_wrong", "dr01_agreement", "dr01_complementary", "promoted"):
            row[key] = int(group[key].sum())
        counts.append(row)
        for endpoint, names in (("five_class", [f"{m}_prediction" for m in MODELS]),
                                ("dr01", [f"{m}_dr01_prediction" for m in MODELS] if grade < 2 else [])):
            truth = group[names].eq(grade)
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    overlap.append({"split": split, "grade": grade, "endpoint": endpoint, "a": a, "b": b,
                                    "both_correct": int((truth[a] & truth[b]).sum()), "only_a": int((truth[a] & ~truth[b]).sum()),
                                    "only_b": int((~truth[a] & truth[b]).sum()), "both_wrong": int((~truth[a] & ~truth[b]).sum())})
        metrics = ["mean_grade_ce", "severity_bce", "severity_p_true", "p_severity"]
        metrics += [f"{model}_{metric}" for model in MODELS for metric in ("ce", "p_true")]
        if grade < 2:
            metrics += [f"{model}_{metric}" for model in MODELS for metric in ("dr01_bce", "dr01_p_true", "dr01_signed_margin")]
        if split == "train":
            metrics += ["severity_hardness"] + (["dr01_hardness"] if grade < 2 else [])
        for metric in metrics:
            quantiles.append({"split": split, "grade": grade, "score": metric,
                              **dict(zip((f"p{int(p * 100):02d}" for p in q), group[metric].quantile(q), strict=True))})

    for grade, group in train.groupby("level"):
        for task in (("dr01", "severity") if grade < 2 else ("severity",)):
            ranked = group.sort_values([f"{task}_hardness", "patient_id"], ascending=[False, True])
            k = int(np.ceil(.20 * len(group)))
            for name, cases in (("hard20", ranked.iloc[:k]), ("easy20", ranked.iloc[-k:]), ("all", group)):
                tails.append({"grade": grade, "task": task, "tier": name, "images": len(cases),
                              "patients": cases.patient_id.nunique(), "routed": int(cases.routed.sum()),
                              "misrouted": int(cases.misrouted_advanced.sum()),
                              "false_promotions": int(cases.false_promotion.sum()),
                              "all_wrong_5class": int(cases.five_class_all_wrong.sum()),
                              "all_wrong_dr01": int(cases.dr01_all_wrong.sum()),
                              "complementary_5class": int(cases.five_class_complementary.sum()),
                              "complementary_dr01": int(cases.dr01_complementary.sum()),
                              "eyeq_labeled": int(cases.eyeq_quality.notna().sum()),
                              "eyeq_usable_or_reject": int(cases.eyeq_quality.isin(("Usable", "Reject")).sum()),
                              "reject_probability_median": cases.p_reject.median(),
                              "reject_probability_ge_020": int(cases.p_reject.ge(.2).sum())})
    for name, values in (("errors_by_grade", counts), ("percentiles", quantiles), ("model_complementarity", overlap),
                         ("mining_tail_summary", tails)):
        pd.DataFrame(values).to_csv(output / f"{name}.csv", index=False)
    for name in ("five_class_all_wrong", "five_class_complementary", "dr01_all_wrong", "dr01_complementary",
                 "misrouted_advanced", "false_promotion_to_dr2"):
        train.loc[train[name]].to_csv(output / f"train_{name}.csv.gz")


def figures(train, val, output, images):
    colors = ("#276b86", "#d06a38")
    fig, grid = plt.subplots(5, 3, figsize=(13, 14), layout="constrained")
    for grade, axes in enumerate(grid):
        task = "dr01" if grade < 2 else "severity"
        loss = "dr01_median_bce" if grade < 2 else "severity_bce"
        probability = "multitask_dr01_p_true" if grade < 2 else "severity_p_true"
        a = train.loc[train.level.eq(grade)]
        b = val.loc[val.level.eq(grade)]
        for index, (axis, key, title) in enumerate(zip(axes, ("mean_grade_ce", loss, probability),
                                                       ("Mean five-grade CE", f"{task} BCE", f"{task} P(true)"), strict=True)):
            edges = np.histogram_bin_edges(pd.concat((a[key], b[key])).to_numpy(), bins=36)
            for label, series, color in zip(("train", "val diagnostic"), (a[key], b[key]), colors, strict=True):
                axis.hist(series, bins=edges, weights=np.ones(len(series)) / len(series),
                          histtype="step", linewidth=1.5, color=color, label=label)
            axis.set_title(f"DR{grade} · {title}", fontsize=10)
            if index == 0:
                axis.set_ylabel("Fraction of images")
        if grade == 0:
            axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(output / "loss_probability_distributions.png", dpi=150)
    plt.close(fig)

    fig, grid = plt.subplots(5, 2, figsize=(10, 13), layout="constrained")
    for grade, axes in enumerate(grid):
        group = train.loc[train.level.eq(grade)]
        for axis, key, title in zip(axes, ("ce", "p_true"), ("Cross-entropy", "P(true grade)"), strict=True):
            scores = [group[f"{model}_{key}"].to_numpy() for model in MODELS]
            bins = np.histogram_bin_edges(np.concatenate(scores), bins=36)
            for model, values in zip(MODELS, scores, strict=True):
                axis.hist(values, bins=bins, weights=np.full(len(values), 1 / len(values)),
                          histtype="step", linewidth=1.4, label=model)
            axis.set_title(f"DR{grade} · {title}", fontsize=10)
            if grade == 0:
                axis.legend(frameon=False, fontsize=8)
        axes[0].set_ylabel("Fraction of images")
    fig.savefig(output / "train_model_distributions.png", dpi=150)
    plt.close(fig)

    examples = []
    for grade, group in train.groupby("level"):
        task = "dr01" if grade < 2 else "severity"
        score = f"{task}_hardness"
        fig, axes = plt.subplots(2, 6, figsize=(15, 5.7), layout="constrained")
        used_patients = set()
        for row, tier in enumerate(("hard", "easy")):
            selected = (group.loc[~group.patient_id.isin(used_patients)]
                        .sort_values([score, "mean_grade_ce"], ascending=tier == "easy")
                        .drop_duplicates("patient_id").iloc[:6])
            used_patients.update(selected.patient_id)
            for ax, (name, case) in zip(axes[row], selected.iterrows(), strict=True):
                with Image.open(images / f"{name}.jpeg") as source:
                    source.thumbnail((375, 375))
                    ax.imshow(source.convert("RGB"))
                quality = case.eyeq_quality if pd.notna(case.eyeq_quality) else "unrated"
                loss = case.dr01_median_bce if grade < 2 else case.severity_bce
                ax.set_title(f"{name} · {tier} · BCE {loss:.2f}\n{quality} · p(reject) {case.p_reject:.2f}", fontsize=8)
                ax.axis("off")
                examples.append({"image": name, "grade": grade, "tier": tier, "task": task,
                                 "hardness": case[score], "eyeq_quality": quality, "p_reject": case.p_reject})
        fig.suptitle(f"DR{grade} training examples · {task} difficulty")
        fig.savefig(output / f"DR{grade}_training_examples.png", dpi=140)
        plt.close(fig)
    pd.DataFrame(examples).to_csv(output / "grid_examples.csv", index=False)


def main(output, images):
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = False
    train, val, audit = scores_for(output, images)
    metadata = pd.read_csv(CLEAN_DATASET_MANIFEST, dtype={"image": str},
                           usecols=["image", "split", "eyeq_quality", "p_reject", "manual_decision"])
    metadata = metadata.loc[metadata.split.isin(("train", "val"))].set_index("image").drop(columns="split")
    train, val = (frame.join(metadata, validate="one_to_one") for frame in (train, val))
    patience = pd.read_csv(MULTITASK / "train_patience_holdout.csv", dtype={"image": str, "patient_id": str})
    if not set(patience.image) <= set(train.index) or not patience.patient_id.eq(train.loc[patience.image, "patient_id"].to_numpy()).all():
        raise ValueError("Multitask patience roster mismatch.")
    train["multitask_gradient_train"] = ~train.patient_id.isin(patience.patient_id)
    audit["train_only_mining_severity_cut"] = mining_scores(train)
    train.to_csv(output / "train_cases.csv.gz")
    val.to_csv(output / "val_diagnostic_cases.csv.gz")
    train[["patient_id", "level", "dr01_candidate_weight", "severity_candidate_weight"]].to_csv(output / "train_weight_candidates.csv.gz")
    summaries(train, val, output)
    figures(train, val, output, images)
    audit.update(train_images=len(train), val_images=len(val), train_patients=int(train.patient_id.nunique()),
                 val_patients=int(val.patient_id.nunique()), multitask_gradient_train_images=int(train.multitask_gradient_train.sum()))
    (output / "audit_sources.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(pd.read_csv(output / "errors_by_grade.csv").to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--images", type=Path, default=DATASET_ROOT / "train")
    args = parser.parse_args()
    main(args.output, args.images)
