"""Audit production training loops and reserve the console contract for the reporter."""
import ast
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
REPORTER = ROOT / "src/classification/training_progress.py"

EPOCH_LOOPS = {
    "scripts/run_lens_hem_oof.py:run_branch",
    "src/autoencoders/inpainting/train_inpainting_autoencoder.py:main",
    "src/autoencoders/restoration/run_retinal_restoration_comparison.py:_run_model",
    "src/autoencoders/restoration/train_retinal_restoration.py:_train",
    "src/autoencoders/train_autoencoder.py:main",
    "src/classification/detail_spatial.py:train_probe",
    "src/classification/probe_detail_severity.py:run_probes",
    "src/classification/train_convnext_tiny_5class.py:run_five_class",
    "src/classification/train_detail_dr01.py:run_detail_dr01",
    "src/classification/train_detail_joint.py:train",
    "src/classification/train_detail_lesions.py:train",
    "src/classification/train_detail_multitask.py:run_detail_multitask",
    "src/classification/train_detail_repool.py:train",
    "src/classification/train_dinov3_linear_probe.py:train_classifier",
    "src/classification/train_lens_dr2plus.py:run_training",
    "src/classification/train_lens_v2_dr2plus_finetune.py:run_training",
    "src/classification/train_lens_v4.py:train",
    "src/classification/train_lens_v4_images.py:train",
    "src/classification/train_lesion_probe.py:train",
    "src/classification/train_transfer_learning.py:run_training",
}
LOSS_ONLY_LOOPS = {
    "src/autoencoders/inpainting/train_inpainting_autoencoder.py:main",
    "src/autoencoders/restoration/run_retinal_restoration_comparison.py:_run_model",
    "src/autoencoders/restoration/train_retinal_restoration.py:_train",
    "src/autoencoders/train_autoencoder.py:main",
    "src/classification/detail_spatial.py:train_probe",
    "src/classification/train_detail_lesions.py:train",
}
UPDATE_LOOPS = {
    "src/classification/retinal_metric/retinal_metric_long_training.py:_advance",
    "src/classification/retinal_metric/train_retinal_metric.py:_arm",
}

# These entry points route training through the shared _advance loop.
UPDATE_ENTRY_POINTS = {
    "src/classification/retinal_metric/train_retinal_metric_final_locked.py",
    "src/classification/retinal_metric/train_retinal_metric_long.py",
}

# These functions apply an optimizer step in a batch kernel or a bounded
# diagnostic. The enclosing epoch/update loop or diagnostic owns progress.
BATCH_KERNELS_AND_DIAGNOSTICS = {
    "scripts/benchmark_lens_detail_multitask.py",
    "scripts/benchmark_lens_dual.py",
    "scripts/benchmark_lens_v4.py",
    "scripts/diagnose_lens_v3a.py",
    "src/autoencoders/restoration/retinal_restoration_diagnostics.py",
    "src/autoencoders/restoration/run_retinal_restoration_comparison.py",
    "src/autoencoders/restoration/train_retinal_restoration.py",
    "src/autoencoders/inpainting/train_inpainting_autoencoder.py",
    "src/autoencoders/train_autoencoder.py",
    "src/classification/detail_joint.py",
    "src/classification/detail_spatial.py",
    "src/classification/probe_detail_severity.py",
    "src/classification/retinal_metric/train_retinal_metric.py",
    "src/classification/train_detail_lesions.py",
    "src/classification/train_detail_multitask.py",
    "src/classification/train_detail_repool.py",
    "src/classification/train_dinov3_linear_probe.py",
    "src/classification/train_lens_v4_images.py",
    "src/classification/train_lens_v4.py",
    "src/classification/train_lesion_probe.py",
    "src/classification/training.py",
}

CLASSIFICATION_SUMMARIES = {"report_binary_metrics", "report_dr01_metrics", "report_five_class_metrics"}
EMITTERS = {"print", "write", "info", "debug", "warning", "log"}
RESERVED = re.compile(
    r"(?m)^\s*(?:Epoch\s|Train loss:|Val loss:|Binary val loss:|Training:|"
    r"Train weighted BCE|Tuned threshold:|5-class accuracy:|TN:|Saved best checkpoint|Early stopping at epoch)"
)
TRAIN_CALLS = {
    "backward", "zero_grad", "train_one_epoch", "train_epoch", "_train_epoch", "train_batches",
    "train_multitask_epoch", "healthy_epoch", "_update", "_update_with_embedding_stats",
}


def name(node):
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Name):
        return node.id


def calls(node):
    return [child for child in ast.walk(node) if isinstance(child, ast.Call)]


def test_training_console_uses_the_shared_reporter():
    epochs, updates, gradients, training_modules, violations = set(), set(), set(), set(), []
    registered_modules = {item.split(":")[0] for item in EPOCH_LOOPS | UPDATE_LOOPS}
    reserved_reporters = CLASSIFICATION_SUMMARIES | {
        "report_epoch_start", "report_losses", "report_checkpoint", "report_early_stopping", "report_update",
    }
    for dirname in ("src", "scripts"):
        for path in (ROOT / dirname).rglob("*.py"):
            if path == REPORTER:
                continue
            relative = path.relative_to(ROOT).as_posix()
            if dirname == "src" and path.stem.startswith("train_"):
                training_modules.add(relative)
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=relative)
            all_calls = calls(tree)
            if any(name(call.func) == "backward" for call in all_calls):
                gradients.add(relative)
            for call in all_calls:
                if name(call.func) in EMITTERS and any(
                    isinstance(node, ast.Constant) and isinstance(node.value, str) and RESERVED.search(node.value)
                    for arg in call.args for node in ast.walk(arg)
                ):
                    violations.append(f"{relative}:{call.lineno} renders a reserved training message")
            for func in (node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)):
                if func.name in reserved_reporters:
                    violations.append(f"{relative}:{func.lineno} redefines a shared reporting function")
                for loop in (node for node in ast.walk(func) if isinstance(node, ast.For)):
                    loop_calls = calls(loop)
                    names = {name(call.func) for call in loop_calls}
                    identity = f"{relative}:{func.name}"
                    iteration = ast.unparse(loop.iter).lower()
                    is_epoch = "epoch" in iteration or name(loop.target) == "epoch"
                    if is_epoch and (names & TRAIN_CALLS or "report_epoch_start" in names):
                        epochs.add(identity)
                        summaries = {"report_losses"} if identity in LOSS_ONLY_LOOPS else CLASSIFICATION_SUMMARIES
                        if "report_epoch_start" not in names or not names & summaries:
                            violations.append(f"{identity}:{loop.lineno} needs shared epoch heading and summary")
                        if "tqdm" in names or ("report_losses" in names and identity not in LOSS_ONLY_LOOPS):
                            violations.append(f"{identity}:{loop.lineno} bypasses the shared classification output")
                        for call in loop_calls:
                            if name(call.func) in EMITTERS:
                                violations.append(f"{relative}:{call.lineno} writes directly from an epoch loop")
                    elif "report_update" in names:
                        updates.add(identity)
    assert not violations, "\n".join(violations)
    assert epochs == EPOCH_LOOPS
    assert updates == UPDATE_LOOPS
    assert gradients == BATCH_KERNELS_AND_DIAGNOSTICS
    assert training_modules == {path for path in registered_modules if Path(path).stem.startswith("train_")} | UPDATE_ENTRY_POINTS
