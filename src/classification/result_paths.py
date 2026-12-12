"""Canonical classification output paths and lookup for relocated runs."""

from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

from src.eyepacs_paths import CLASSIFICATION_RESULTS, PROJECT_ROOT


def training_method(*, pretrained=False, teacher=False, task_checkpoint=False, hierarchy=False,
                    frozen_source=False):
    initialization = "in_domain_checkpoint" if task_checkpoint else "external_pretraining" if pretrained else "random"
    techniques = [initialization]
    if task_checkpoint:
        techniques.append("fine_tuning")
    if teacher:
        techniques.append("knowledge_distillation")
    if frozen_source:
        techniques.append("frozen_in_domain_source")
    if hierarchy:
        techniques.append("hierarchy")
    category = (
        "hierarchy" if hierarchy else "knowledge_distillation" if teacher else "fine_tuning" if task_checkpoint
        else "transfer_learning" if pretrained else "from_scratch"
    )
    return {"category": category, "initialization": initialization, "techniques": techniques}


def new_run_id():
    return f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"


def result_run_directory(method, model, experiment, run_id=None):
    return CLASSIFICATION_RESULTS / method["category"] / model / experiment / (run_id or new_run_id())


def resolve_result_path(path):
    """Resolve legacy paths by the longest recorded directory prefix."""
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = path.resolve()
    if path.is_file() or not path.is_relative_to(PROJECT_ROOT):
        return path
    manifest = CLASSIFICATION_RESULTS / "path_migrations.json"
    if not manifest.is_file():
        return path
    relative = path.relative_to(PROJECT_ROOT)
    mappings = json.loads(manifest.read_text(encoding="utf-8"))
    for old in sorted(mappings, key=lambda value: len(Path(value).parts), reverse=True):
        source, destination = Path(old), Path(mappings[old])
        if relative.is_relative_to(source) and not relative.is_relative_to(destination):
            if relative == source or not path.exists():
                return PROJECT_ROOT / destination / relative.relative_to(source)
    return path
