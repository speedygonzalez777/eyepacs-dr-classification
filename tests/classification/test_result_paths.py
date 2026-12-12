from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.classification import result_paths
from src.classification.train_transfer_learning import main


class ClassificationResultPathsTests(unittest.TestCase):
    def test_dry_runs_route_by_effective_training_method(self):
        examples = (
            ("lens_tiny_5class_f2", (), "from_scratch"),
            ("lens_tiny_5class_kd_f2", (), "knowledge_distillation"),
            ("lens_v2_tiny_5class_kd", (), "knowledge_distillation"),
            ("lens_dual_tiny_5class_kd_f2", (), "knowledge_distillation"),
            ("lens_detail_dr01_finetune_1024", (), "fine_tuning"),
            ("lens_detail_dr01_multitask_1024", (), "hierarchy"),
            ("convnextv2_pico_5class", (), "transfer_learning"),
            ("convnextv2_pico_5class", ("--random-init",), "from_scratch"),
        )
        for experiment, overrides, category in examples:
            with self.subTest(experiment=experiment, overrides=overrides):
                out = StringIO()
                args = ["train", "--experiment", experiment, "--dry-run", "--run-id", "routing-test", *overrides]
                with patch("sys.argv", args), redirect_stdout(out):
                    main()
                payload = json.loads(out.getvalue())
                self.assertEqual(payload["method"]["category"], category)
                self.assertEqual(
                    Path(payload["output_dir"]).parts[-4:],
                    (category, payload["training"]["model_name"], experiment, "routing-test"),
                )

    def test_legacy_resolution_keeps_distinct_history_segments(self):
        with TemporaryDirectory() as work:
            root = Path(work).resolve()
            results = root / "results/classification"
            run = results / "from_scratch/model/experiment/run"
            original = run / "segments/original"
            original.mkdir(parents=True)
            experiment = results / "transfer_learning/model/legacy_experiment"
            legacy = experiment / "legacy"
            new = experiment / "new"
            legacy.mkdir(parents=True)
            new.mkdir()
            (legacy / "history.csv").touch()
            (results / "path_migrations.json").write_text(json.dumps({
                "runs/resume/run": run.relative_to(root).as_posix(),
                "results/classification/transfer_learning/model/experiment/run": original.relative_to(root).as_posix(),
                experiment.relative_to(root).as_posix(): legacy.relative_to(root).as_posix(),
            }), encoding="utf-8")
            with patch.multiple(result_paths, PROJECT_ROOT=root, CLASSIFICATION_RESULTS=results):
                self.assertEqual(result_paths.resolve_result_path("runs/resume/run/history.csv"), run / "history.csv")
                old = root / "results/classification/transfer_learning/model/experiment/run"
                self.assertEqual(result_paths.resolve_result_path(old / "history.csv"), original / "history.csv")
                self.assertEqual(result_paths.resolve_result_path(run), run)
                self.assertEqual(result_paths.resolve_result_path(experiment), legacy)
                self.assertEqual(result_paths.resolve_result_path(experiment / "history.csv"), legacy / "history.csv")
                self.assertEqual(result_paths.resolve_result_path(new), new)
