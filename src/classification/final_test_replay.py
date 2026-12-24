"""Replay selected EyePACS checkpoints with native input and scoring routines."""
from dataclasses import replace
from io import StringIO
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from scripts.package_lens_hierarchy_1024 import time_cuda
from src.classification.binary_operating_points import binary_operating_metrics, optimize_binary_threshold
from src.classification.detail_multitask_eval import hierarchy_log_probabilities
from src.classification.dr01_specialist import SPECIALIST_MODEL
from src.classification.dual_data import detail_cache, prepare_detail, read_detail, specialist_normalize
from src.classification.evaluation import read_dataset, sha256_file, verify_checkpoint
from src.classification.grade_metrics import SPECIFICITIES, dr01_metrics
from src.classification.lens_dual import DUAL_MODEL
from src.classification.lens_net_v3a import LENS_GENERATION_MODELS
from src.classification.lens_v4_images import normalization
from src.classification.saved_run import read_run_split
from src.classification.train_convnext_tiny_5class import _score_grades, create_grade_model
from src.classification.train_lens_v4 import ranking
from src.classification.training import calculate_binary_metrics, configure_training_mode, create_dataloader, create_model
from src.classification.training_config import TrainingConfig
from src.eyepacs_paths import PREPROCESSED_ROOT

from src.classification.final_test_inventory import checkpoint


BINARY_POINT = ("threshold", "accuracy", "balanced_accuracy", "precision", "recall", "specificity",
                "f1", "f2", "tn", "fp", "fn", "tp")
BINARY_COLUMNS = ("binary_roc_auc", "binary_pr_auc", *(f"binary_{key}" for key in BINARY_POINT),
                  *(f"binary_tuned_{key}" for key in BINARY_POINT))
GRADE_COLUMNS = ("5class_accuracy", "5class_qwk",
                 *(f"5class_{avg}_{metric}" for avg in ("macro", "weighted") for metric in ("precision", "recall", "f1")),
                 *(f"grade_{i}_{metric}" for i in range(5) for metric in ("precision", "recall", "f1", "ap", "support")),
                 "ap01", "auc01", "ap23", "auc23",
                 *(f"{name}_at_specificity_{s}" for s in SPECIFICITIES
                   for name in ("dr01_threshold", "dr1_recall", "dr0_specificity")),
                 *(f"grade_{i}_pred_{j}" for i in range(5) for j in range(5)))
TECH_COLUMNS = ("parameters", "gmac", "inference_ms", "vram_allocated_mib", "vram_reserved_mib",
                "benchmark_device", "benchmark_precision", "benchmark_note")
IMAGENET = "ImageNet RGB mean (0.485,0.456,0.406); std (0.229,0.224,0.225)"
BENCHMARK = "Resident CUDA tensors, batch 1, 15 warmups and 75 CUDA event timings (median); MACs per eye"


def endpoint_loss(logits, labels, five_class):
    """Unweighted predictive loss on the evaluator's grading or binary endpoint."""
    target = torch.tensor(np.asarray(labels), dtype=torch.long)
    if five_class:
        ce = F.cross_entropy(logits, target, reduction="sum").item() / len(target)
        binary_logits = torch.logsumexp(logits[:, 1:] - logits[:, :1], dim=1)
    else:
        binary_logits = logits
    bce = F.binary_cross_entropy_with_logits(
        binary_logits, (target > 0).to(logits.dtype), reduction="sum"
    ).item() / len(target)
    if five_class:
        return {"loss": ce, "5class_ce": ce, "binary_bce": bce, "test_loss_definition": "unweighted_5class_ce"}
    return {"loss": bce, "binary_bce": bce, "test_loss_definition": "unweighted_binary_bce"}


def grade_aggregates(out):
    matrix = np.array([[int(float(out[f"grade_{i}_pred_{j}"])) for j in range(5)] for i in range(5)])
    total = matrix.sum()
    true, predicted = matrix.sum(1), matrix.sum(0)
    weights = (np.arange(5)[:, None] - np.arange(5)[None, :]) ** 2
    expected = (np.outer(true, predicted) * weights).sum()
    out["5class_qwk"] = 1 - total * (matrix * weights).sum() / expected if expected else None
    out["5class_accuracy"] = float(matrix.trace() / total)
    for metric in ("precision", "recall", "f1"):
        values = [float(out[f"grade_{i}_{metric}"]) for i in range(5)]
        out[f"5class_macro_{metric}"] = float(np.mean(values))
        out[f"5class_weighted_{metric}"] = float(np.average(values, weights=true))
    return out


def binary_report(labels, probabilities, threshold):
    result = calculate_binary_metrics(labels, probabilities)
    out = {f"binary_{key}": result[key] for key in ("roc_auc", "pr_auc")}
    for label, cutoff in (("binary_", .5), ("binary_tuned_", threshold)):
        point = binary_operating_metrics(labels, probabilities, cutoff)
        point["accuracy"] = (point["tn"] + point["tp"]) / len(labels)
        out.update({label + key: value for key, value in point.items()})
    return out


def grading_report(test, test_labels, operating, decisions=None):
    if decisions is None:
        decisions = test.argmax(1).numpy()
    p = grade_probability(test)
    logits = torch.logsumexp(test[:, 1:] - test[:, :1], dim=1)
    target = torch.tensor(test_labels, dtype=torch.long)
    batch = (F.cross_entropy(test, target, reduction="sum").item(),
             F.binary_cross_entropy_with_logits(logits, (target > 0).to(test.dtype), reduction="sum").item(),
             decisions, p, (test[:, 1] - test[:, 0]).numpy())
    standard = _score_grades([batch], test_labels, "test", operating["pair"], None, None)
    out = {key.removeprefix("test_"): value for key, value in standard.items()}
    ranked = ranking(test, test_labels)
    out.update({f"grade_{grade}_ap": ranked[f"val_grade_{grade}_ap"] for grade in range(5)})
    for pair in ("01", "23"):
        for metric in ("ap", "auc"):
            out[metric + pair] = ranked[f"val_pair_{pair}_{metric}"]
    out.update(binary_report(test_labels > 0, p, operating["binary"]))
    out = grade_aggregates(out)
    return {key: out[key] for key in (*BINARY_COLUMNS, *GRADE_COLUMNS)} | {
        "loss": out["5class_ce"], "5class_ce": out["5class_ce"], "binary_bce": out["binary_bce"],
        "test_loss_definition": "unweighted_5class_ce",
    }


def grade_probability(z):
    return z.softmax(1)[:, 1:].sum(1).numpy().clip(0, 1)


def calibrate(z, y, five, specificity):
    probabilities = grade_probability(z) if five else z.sigmoid().numpy()
    binary = optimize_binary_threshold(y > 0, probabilities, min_specificity=specificity)
    pairs = {}
    if five:
        margins = (z[:, 1] - z[:, 0]).numpy()
        metrics = dr01_metrics(y, margins, "val")
        pairs = {s: metrics[f"val_dr01_threshold_at_specificity_{s}"] for s in SPECIFICITIES}
    return {"binary": binary["threshold"], "pair": pairs}


class ArchivedPairFusion(torch.nn.Module):
    """The saved soft fusion combines the two DR0/DR1 margins."""
    def __init__(self, state):
        super().__init__()
        from src.classification.detail_dr01 import LensDetailFinetune
        from src.classification.lens_net import LENSNet

        self.global_branch = LENSNet("lens_tiny", **state["global_architecture"])
        self.detail_branch = LensDetailFinetune(state["local_dropout"])
        self.register_buffer("weights", torch.tensor(state["coefficients"], dtype=torch.float64))
        torch.testing.assert_close(state["state_dict"]["weights"].double(), self.weights)
        self.load_state_dict(state["state_dict"], strict=True)
        self.detail_image_size = 768

    def forward(self, image, detail, mask):
        g = self.global_branch(image).double()
        d = self.detail_branch(detail, mask).double()
        return self.weights[0] * (g[:, 1] - g[:, 0]) + self.weights[1] * d[:, 0] + self.weights[2]


class FrozenLensReadout(torch.nn.Module):
    """Frozen LensNet embeddings with the archived scaler and optional lesion features."""
    def __init__(self, encoder, readout, center, scale, segmenter=None):
        super().__init__()
        self.encoder, self.readout, self.segmenter = encoder, readout, segmenter
        self.register_buffer("center", center)
        self.register_buffer("scale", scale)

    def forward(self, image, segment_input=None, mask=None):
        from src.classification.lesion_cache import lesion_features

        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = self.encoder.forward_embedding(image).float()
        embedding = (z - self.center[:z.shape[1]]) / self.scale[:z.shape[1]]
        if self.segmenter is None:
            auxiliary = z.new_zeros((len(z), self.center.numel() - z.shape[1]))
        else:
            probabilities = self.segmenter(segment_input).float().softmax(1).cpu().numpy()
            auxiliary = torch.stack([lesion_features(p, support) for p, support in
                                     zip(probabilities, mask.cpu().numpy(), strict=True)]).to(z.device)
            auxiliary = (auxiliary - self.center[z.shape[1]:]) / self.scale[z.shape[1]:]
        return self.readout(torch.cat((embedding, auxiliary), dim=1))


class SegmentationEye(Dataset):
    """Original input construction for the external frozen lesion model."""
    def __init__(self, rows, images_dir):
        self.names = rows.image.tolist()
        self.images_dir = images_dir

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        from src.classification.lesion_cache import autofit
        from src.data.preprocessing import load_rgb_image
        name = self.names[index]
        rgb, support = autofit(load_rgb_image(self.images_dir / f"{name}.jpeg"))
        return torch.from_numpy(rgb), torch.from_numpy(support), name


class MaskedEye(Dataset):
    """Read the repository's Detail input or compute identical pixels from the original JPEG."""
    def __init__(self, rows, images_dir, size):
        self.rows = rows.reset_index(drop=True)
        self.images_dir = images_dir
        self.size = size
        self.cache = detail_cache(size)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        cached = self.cache / f"{row.image}.png"
        rgb, mask = (read_detail(cached, self.size) if cached.is_file()
                     else prepare_detail(self.images_dir / f"{row.image}.jpeg", self.size))
        if not mask.any():
            raise ValueError(f"Empty field of view: {row.image}")
        return torch.from_numpy(rgb), torch.from_numpy(mask[None]), int(row.level), index


def training_config(run):
    values = dict(run.training)
    if "backbone_learning_rate" in values:
        values["backbone_last_stage_learning_rate"] = values.pop("backbone_learning_rate")
    return TrainingConfig(**values)


def development(run, rows, digest):
    if run.native_digest == digest:
        val = rows.loc[rows.split.eq("val")]
    else:
        data = run.meta.get("data") or {}
        if run.native_digest == read_dataset("original")[1] and not data.get("split_manifest"):
            original, _ = read_dataset("original")
        else:
            local = run.folder / data["split_manifest"]
            original, _ = read_run_split(run.experiment, data, local, run.native_digest)
        test_patients = set(rows.loc[rows.split.eq("test"), "patient_id"])
        if test_patients.intersection(original.loc[original.split.isin(("train", "val")), "patient_id"]):
            raise ValueError("A clean test patient belongs to the original development roster")
        val = original.loc[original.split.eq("val")]
    if run.task == "dr0_vs_dr1":
        val = val.loc[val.level < 2]
    return val.reset_index(drop=True)


def native_model(run, device):
    ck = checkpoint(run.path)
    if run.kind == "detail":
        from src.classification.detail_dr01 import load_detail_dr01
        return load_detail_dr01(run.path, device)[0]
    if run.kind == "old_fusion":
        return ArchivedPairFusion(ck).eval().to(device)
    if run.kind == "joint":
        from src.classification.detail_joint import DetailGrades
        model = DetailGrades(dr01=run.task == "dr0_vs_dr1")
    elif run.kind == "multitask":
        from src.classification.detail_multitask import LensDetailMultitask
        model = LensDetailMultitask(ck["classifier_dropout"], severity_kind=ck["severity_kind"])
    elif run.kind == "hard_hierarchy":
        from src.classification.lens_dr01_hierarchy import load_lens_dr01_hierarchy
        return load_lens_dr01_hierarchy(run.path, device)
    elif run.kind == "multitask_hierarchy":
        from src.classification.detail_multitask_data import load_selected_hierarchy
        return load_selected_hierarchy(run.folder, device)
    elif run.kind == "v4_image":
        from src.classification.train_lens_v4_images import model_from_checkpoint
        return model_from_checkpoint(ck, device)
    elif run.kind == "v4_frozen":
        from src.classification.lens_v4_data import load_image_model
        return load_image_model(run.folder, device, checkpoint_path=run.path)
    elif run.kind == "repool":
        from src.classification.detail_joint import DetailGrades
        from src.classification.detail_multitask_data import source_model
        from src.classification.detail_patch_cache import EXPORT, encoders

        if run.meta["arm"] == "pretrained":
            if sha256_file(EXPORT) != run.meta["data"]["encoder_sha256"]:
                raise ValueError("Archived DDR encoder digest differs from the pooling run")
            encoder = encoders(run.meta["data"], device=device)[1]
        else:
            encoder = source_model(run.native_digest).encoder
        model = DetailGrades(encoder)
        model.readout.load_state_dict(ck["model_state_dict"], strict=True)
        return model.eval().to(device, memory_format=torch.channels_last)
    elif run.kind in ("embedding_probe", "lesion_probe"):
        from src.classification.lesion_cache import load_lens, load_segmenter, WEIGHTS
        from src.eyepacs_paths import PROJECT_ROOT
        from src.classification.train_lesion_probe import make_head

        segment = None
        if run.kind == "lesion_probe":
            variant = run.meta["data"]["segmenter"]
            if not (PROJECT_ROOT / "runs/fundus-lesions" / WEIGHTS[variant][2]).is_file():
                raise FileNotFoundError("The pinned external segmenter is missing locally")
            segment = load_segmenter(variant, device)
        center, scale = ck["feature_center"], ck["feature_scale"]
        head = make_head(center.numel())
        head.load_state_dict(ck["model_state_dict"], strict=True)
        model = FrozenLensReadout(load_lens(run.native_digest, device), head, center, scale, segment)
        return model.eval().to(device)
    else:
        cfg = training_config(run)
        five = run.task == "five_class"
        if run.kind == "standard" and run.history and (
            (run.metric == run.meta.get("checkpoint_monitor")
             and run.epoch in (None, run.best_history_epoch)) or not five
        ):
            import pandas as pd
            history = pd.read_csv(StringIO(pd.DataFrame(run.history).to_csv(index=False)),
                                  float_precision="round_trip")
            verify_checkpoint(ck, run.meta, cfg, history, run.native_digest, five)
        if five:
            model = create_grade_model(False, dropout=cfg.classifier_dropout, model_name=cfg.model_name, config=cfg)
        else:
            model = configure_training_mode(create_model(cfg.model_name, pretrained=False, dropout=cfg.classifier_dropout), cfg)
    model.load_state_dict(ck["model_state_dict"], strict=True)
    layout = (torch.channels_last if run.kind in ("joint", "multitask", "continuation")
              or run.architecture in (*LENS_GENERATION_MODELS, DUAL_MODEL) else torch.contiguous_format)
    return model.eval().to(device, memory_format=layout)


def precision(run):
    if run.kind in {"joint", "multitask", "detail", "v4_image", "v4_frozen", "hard_hierarchy", "old_fusion",
                    "multitask_hierarchy", "continuation", "repool"}:
        return torch.bfloat16
    if run.kind in ("embedding_probe", "lesion_probe"):
        return None  # The encoder alone is BF16. The lesion network and readout are FP32.
    saved = run.meta.get("amp_dtype") or run.meta.get("evaluation", {}).get("forward_dtype")
    if saved is None:
        saved = "bfloat16" if run.architecture == "convnext_tiny" else "float16"
    return {"float32": None, "float16": torch.float16, "bfloat16": torch.bfloat16}[saved]


def inputs(run, rows, split, images_dir, workers, device, model):
    if run.kind in ("standard", "continuation"):
        cfg = training_config(run)
        cfg = replace(cfg, num_workers=workers, persistent_workers=False)
        loader = create_dataloader(rows, split, cfg, images_dir, use_grade_labels=run.task == "five_class",
                                   include_names=True)

        def transfer(batch):
            values = batch[0] if isinstance(batch[0], (list, tuple)) else (batch[0],)
            values = tuple(t.to(device, non_blocking=True) for t in values)
            if cfg.model_name == SPECIALIST_MODEL:
                norm = (loader.dataset.mean.to(device), loader.dataset.std.to(device))
                values = tuple(specialist_normalize(t, *norm) for t in values[:2]) + (values[2],)
            return values, batch[1], [Path(name).stem for name in batch[2]]
        yield from map(transfer, loader)
        return
    if run.kind == "detail":
        from src.classification.detail_data import transfer_detail_inputs
        selected = rows.loc[(rows.split == split) & (rows.level < 2)]
        if split != "test":
            loader = create_dataloader(selected, split, replace(training_config(run), num_workers=workers,
                                         persistent_workers=False), images_dir, include_names=True)

            def transfer(batch):
                stats = loader.dataset.mean.to(device), loader.dataset.std.to(device)
                return transfer_detail_inputs(batch[0], device, *stats), batch[1], [Path(n).stem for n in batch[2]]

            yield from map(transfer, loader)
            return
    size = int(run.training.get("image_size") or getattr(model, "detail_image_size", 1024))
    probes = run.kind in {"embedding_probe", "lesion_probe"}
    paired = run.kind in {"v4_frozen", "v4_image", "hard_hierarchy", "multitask_hierarchy", "old_fusion"} or probes
    has_detail = getattr(getattr(model, "head", None), "has_detail", True)
    batch_size = min(8, int(run.training.get("batch_size") or run.training.get("batch") or 8))
    if run.kind == "lesion_probe":
        batch_size = 4
    if paired:
        from src.classification.dataset import EyePACSDataset
        cache = PREPROCESSED_ROOT / "crop_clahe_resize_512"
        global_data = EyePACSDataset(rows, images_dir, preprocessing="crop_clahe_resize", preprocessed_dir=cache,
                                    include_names=True, use_grade_labels=True)
        global_loader = DataLoader(global_data, batch_size=batch_size, num_workers=workers, pin_memory=True)
    if run.kind == "lesion_probe":
        segment_loader = DataLoader(SegmentationEye(rows, images_dir), batch_size=batch_size,
                                    num_workers=workers, pin_memory=True)
        norm = normalization(device)
        for (image, labels, names), (rgb, mask, seg_names) in zip(global_loader, segment_loader, strict=True):
            ids = [Path(name).stem for name in names]
            if ids != list(seg_names):
                raise ValueError("Global and segmentation image order differs")
            yield (image.to(device), specialist_normalize(rgb.to(device), *norm), mask), labels, ids
        return
    if probes:
        has_detail = False
    if has_detail:
        local_loader = DataLoader(MaskedEye(rows, images_dir, size), batch_size=batch_size,
                                  num_workers=workers, pin_memory=True)
    norm = normalization(device)
    if not paired:
        for rgb, mask, labels, indices in local_loader:
            yield masked_transfer(rgb, mask, device, norm), labels, rows.iloc[indices.tolist()].image.tolist()
    elif not has_detail:
        for image, labels, names in global_loader:
            yield (image.to(device, non_blocking=True),), labels, [Path(name).stem for name in names]
    else:
        for (image, labels, names), (rgb, mask, local_labels, indices) in zip(global_loader, local_loader, strict=True):
            ids = [Path(name).stem for name in names]
            if not torch.equal(labels, local_labels) or ids != rows.iloc[indices.tolist()].image.tolist():
                raise ValueError("Paired input rosters differ")
            yield (image.to(device, non_blocking=True), *masked_transfer(rgb, mask, device, norm)), labels, ids


def masked_transfer(rgb, mask, device, norm):
    return specialist_normalize(rgb.to(device, non_blocking=True), *norm), mask.to(device, non_blocking=True)


def forward(run, model, args, *, continuous_only=False):
    if run.architecture == SPECIALIST_MODEL:
        return model(*args, mode="conditional"), None
    if run.kind in ("hard_hierarchy", "multitask_hierarchy"):
        global_logits = model.global_branch(args[0])
        if run.kind == "hard_hierarchy":
            local = model.detail_branch(*args[1:]).double()
            pair = local[:, 1] - local[:, 0] if local.shape[1] == 5 else local[:, 0]
            severity = None
        else:
            pair, severity = model.detail_branch.forward_heads(*args[1:])
        probabilities = hierarchy_log_probabilities(global_logits.float().cpu().numpy(), pair.float().cpu().numpy(),
                                                     None if severity is None else severity.float().cpu().numpy())
        return torch.from_numpy(probabilities), None if continuous_only else model(*args).cpu()
    if run.kind == "multitask":
        return model.forward_heads(*args).dr01.double(), None
    z = model(*args)
    if run.kind == "joint" and run.task == "dr0_vs_dr1":
        z = z[:, 1].double() - z[:, 0].double()
    elif run.kind == "detail":
        z = z.double()
    return z, None


def infer(run, model, rows, split, images_dir, workers, device, dtype, *, continuous_only=False):
    logits, outcomes, labels, names = [], [], [], []
    example = None
    with torch.inference_mode():
        for args, y, ids in inputs(run, rows, split, images_dir, workers, device, model):
            if example is None:
                example = tuple(value[:1].clone() for value in args)
            with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                z, outcome = forward(run, model, args, continuous_only=continuous_only)
            if z.dtype != torch.float64:
                z = z.float()
            logits.append(z.cpu())
            labels.extend(y.tolist())
            names.extend(ids)
            if outcome is not None:
                outcomes.append(outcome)
    y = rows.level.to_numpy()
    expected_labels = rows.binary_label.to_numpy() if run.kind == "standard" and run.task == "dr0_vs_dr1_dr4" else y
    z = torch.cat(logits)
    if (names != rows.image.tolist() or not np.array_equal(labels, expected_labels)
            or not torch.isfinite(z).all() or z.shape[0] != len(y)):
        raise ValueError(f"Invalid logits, labels or roster for {split}")
    if run.task != "five_class":
        z = z.reshape(len(y))
    return z, y, torch.cat(outcomes).numpy() if outcomes else None, example


def benchmark(run, model, example, device, dtype):
    from torch.utils.flop_counter import FlopCounterMode
    if run.kind in ("hard_hierarchy", "multitask_hierarchy"):
        call = lambda: model(*example)
    elif run.architecture == SPECIALIST_MODEL:
        call = lambda: model(*example, mode="conditional")
    elif run.kind == "multitask":
        call = lambda: model.forward_heads(*example)
    else:
        call = lambda: model(*example)
    torch.cuda.empty_cache()
    with torch.inference_mode(), torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
        memory = time_cuda(call)
        note = BENCHMARK
        try:
            with FlopCounterMode(display=False) as counter:
                call()
            gmac = counter.get_total_flops() / 2e9
            if run.kind in ("hard_hierarchy", "multitask_hierarchy") or run.architecture == SPECIALIST_MODEL:
                note += "; routing follows the first validation eye"
        except (RuntimeError, NotImplementedError) as error:
            gmac = None
            note += f"; MAC profiler unavailable: {error}"
    return dict(parameters=sum(p.numel() for p in model.parameters()), gmac=gmac, inference_ms=memory["median_ms"],
                vram_allocated_mib=memory["peak_allocated_MiB"], vram_reserved_mib=memory["peak_reserved_MiB"],
                benchmark_device=torch.cuda.get_device_name(device), benchmark_precision=str(dtype or "float32"),
                benchmark_note=note)


def replay(run, clean, digest, images_dir, workers, *, save_for_ensemble=False, operating=None):
    device = torch.device("cuda")
    dtype = precision(run)
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("The archived run requires native BF16")
    model = native_model(run, device)
    # Backends can alter tied probabilities. Use the saved evaluation precision.
    torch.backends.cudnn.benchmark = bool(run.meta.get("cudnn_benchmark", False))
    val = development(run, clean, digest)
    if operating is not None:
        example = next(inputs(run, val.iloc[:1], "val", images_dir, 0, device, model))[0]
    elif run.kind == "v4_frozen":
        from src.classification.replay_lens_fusion import frozen_vectors

        vectors = frozen_vectors(val, run.meta["data"], digest)
        with torch.inference_mode():
            val_logits = torch.cat([model.head(batch.to(device)).cpu() for batch in vectors.split(256)])
        val_y = val.level.to_numpy()
        example = next(inputs(run, val.iloc[:1], "val", images_dir, 0, device, model))[0]
    else:
        val_logits, val_y, _, example = infer(run, model, val, "val", images_dir, workers, device, dtype)
    five = run.task == "five_class"
    if operating is None:
        operating = calibrate(val_logits, val_y, five, run.training.get("min_specificity", .90))
    # Every operating point is fixed before the test iterator can be created.
    test = clean.loc[clean.split.eq("test")]
    if run.task == "dr0_vs_dr1":
        test = test.loc[test.level < 2]
    cached = None
    if save_for_ensemble and five:
        from src.classification.final_test_ensemble import read_member_cache, write_member_cache
        cached = read_member_cache(run.digest, test, images_dir, digest)
    if cached is None:
        z, y, predictions, _ = infer(run, model, test.reset_index(drop=True), "test", images_dir, workers, device, dtype)
        cost = benchmark(run, model, example, device, dtype)
        if save_for_ensemble and five:
            write_member_cache(run.digest, test, images_dir, digest, z.numpy(), cost)
    else:
        logits, cost = cached
        z, y, predictions = torch.from_numpy(logits), test.level.to_numpy(), None
    metrics = (grading_report(z, y, operating, predictions) if five else
               binary_report(y > 0, z.sigmoid().numpy(), operating["binary"]) | endpoint_loss(z, y, False))
    metrics.update(cost)
    return metrics

