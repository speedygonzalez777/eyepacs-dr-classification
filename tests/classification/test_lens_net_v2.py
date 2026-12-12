import io
import json
from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from scripts.benchmark_lens_v2 import profile
from src.classification import grade_resume, train_convnext_tiny_5class as training, train_transfer_learning
from src.classification.checkpoint_selection import MACRO_F1_MONITOR, CheckpointSelection
from src.classification.evaluation import verify_checkpoint
from src.classification.lens_net_v2 import LENS_V2, LENS_V1_CONTROL
from src.classification.presets import FIVE_CLASS_CONFIGS


class LensGenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_512_shapes_and_cost(self):
        for name, params, macs in ((LENS_V2, 11654748, 8239543488), (LENS_V1_CONTROL, 11748329, 8021085120)):
            with self.subTest(model=name):
                result = profile(name)
                self.assertEqual((result["params"], result["macs"]), (params, macs))
                for index, shape in enumerate(((64, 128, 128), (128, 64, 64), (288, 32, 32), (512, 16, 16))):
                    self.assertEqual(result["operations"][f"stages.{index}"]["shape"], [1, *shape])
                self.assertEqual(result["operations"]["fusion"]["shape"], [1, 192 if name == LENS_V2 else 1376])
        for name, params in (("lens_nano", 2000537), ("lens_tiny", 4874625), ("lens_base", 8934313)):
            self.assertEqual(profile(name)["params"], params)

    def test_gate_identity_and_gradients(self):
        config = FIVE_CLASS_CONFIGS[f"{LENS_V2}_5class"]
        model = training.create_grade_model(False, model_name=LENS_V2, config=replace(config, lens_drop_path=0))
        for gate in model.fusion.gates:
            lateral, context = torch.randn(2, 96, 7, 7), torch.randn(2, 96, 7, 7)
            self.assertTrue(torch.equal(gate(lateral, context), torch.ones(2, 1, 7, 7)))
        for stage in model.stages[1:]:
            attention = stage[-1].channel_attention
            sample = torch.randn(2, attention.expand.out_features, 3, 3)
            self.assertTrue(torch.equal(attention(sample), sample))
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            logits = model(torch.randn(2, 3, 64, 64))
            loss = nn.functional.cross_entropy(logits, torch.tensor([1, 4]))
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for name, parameter in model.named_parameters():
                self.assertIsNotNone(parameter.grad, name)
                self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                if step and ("depthwise" in name or "channel_attention" in name or "fusion.gates" in name
                             or "fusion.attention_map.weight" in name or "stem.3.branch" in name):
                    self.assertGreater(torch.count_nonzero(parameter.grad), 0, name)
            optimizer.step()

    def test_warmup_and_patience(self):
        config = FIVE_CLASS_CONFIGS[f"{LENS_V2}_5class"]
        factors = [training.warmup_cosine(index, config.warmup_epochs, config.num_epochs) for index in range(121)]
        self.assertEqual(factors[:10], [i / 10 for i in range(1, 11)])
        self.assertEqual((factors[10], factors[-1]), (1, 0))
        self.assertTrue(all(left > right for left, right in zip(factors[10:], factors[11:])))
        selection = CheckpointSelection(MACRO_F1_MONITOR, .001, 12, 10)
        for epoch in range(1, 22):
            self.assertFalse(selection.update(.3, epoch)[1])
            if epoch <= 10:
                self.assertEqual(selection.stale_epochs, 0)
        restored = CheckpointSelection(MACRO_F1_MONITOR, .001, 12, 10)
        restored.load_state_dict(selection.state_dict())
        self.assertEqual(restored.update(.3005, 22), (True, True))

    def test_resume_reproduces_trajectory_and_repairs_checkpoint_publication(self):
        config = replace(FIVE_CLASS_CONFIGS[f"{LENS_V2}_5class"], batch_size=8, num_epochs=3,
                         require_bf16=False, num_workers=0)
        batch = torch.linspace(-1, 1, 140).view(35, 4)
        dataset = TensorDataset(batch, torch.arange(35) % 5)

        def fake_loader(_rows, split, config, **kwargs):
            return DataLoader(dataset, batch_size=config.batch_size, shuffle=split == "train",
                              generator=torch.Generator().manual_seed(config.dataloader_seed))

        def fake_model(*args, **kwargs):
            return nn.Sequential(nn.Linear(4, 7), nn.Dropout(.2), nn.Linear(7, 5))

        manifest = pd.DataFrame({"split": ["train", "val"], "level": [0, 0]})
        with TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            full, continued = [Path(temporary) / name for name in ("full", "continued")]
            with (patch.object(training, "read_dataset", return_value=(manifest, "audit")),
                  patch.object(training, "create_dataloader", side_effect=fake_loader),
                  patch.object(training, "create_grade_model", side_effect=fake_model),
                  patch.object(training.torch.cuda, "is_available", return_value=False)):
                training.run_five_class(full, f"{LENS_V2}_5class", config=config)
                with patch.object(grade_resume, "publish_epoch", side_effect=InterruptedError("interrupted")):
                    with self.assertRaises(InterruptedError):
                        training.run_five_class(continued, f"{LENS_V2}_5class", config=config)
                self.assertFalse((continued / "best_model.pt").exists())
                config_path = continued / "config.json"
                expected_config = config_path.read_bytes()
                config_path.unlink()
                with patch("sys.argv", ["train_transfer_learning.py", "--resume", str(continued)]):
                    train_transfer_learning.main()
                self.assertEqual(config_path.read_bytes(), expected_config)
            data = pd.read_csv(continued / "history.csv", float_precision="round_trip")
            pd.testing.assert_frame_equal(data, pd.read_csv(full / "history.csv", float_precision="round_trip"))
            resumed, uninterrupted = [grade_resume.load_committed_epoch(path) for path in (continued, full)]
            self.assertEqual(resumed["early_stopping"], uninterrupted["early_stopping"])
            for key in ("scheduler_state_dict", "scaler_state_dict"):
                self.assertEqual(resumed["checkpoint"][key], uninterrupted["checkpoint"][key])
            for name, tensor in resumed["checkpoint"]["model_state_dict"].items():
                torch.testing.assert_close(tensor, uninterrupted["checkpoint"]["model_state_dict"][name], rtol=0, atol=0)
            for name, state in resumed["checkpoint"]["optimizer_state_dict"]["state"].items():
                for key, tensor in state.items():
                    expected = uninterrupted["checkpoint"]["optimizer_state_dict"]["state"][name][key]
                    torch.testing.assert_close(tensor, expected, rtol=0, atol=0)
            metadata = json.loads((continued / "config.json").read_text())
            for filename, selector in (("best_model.pt", {}), ("best_macro_f1_model.pt", {"use_best_macro_f1": True}),
                                       ("best_val_ce_model.pt", {"use_best_val_ce": True}),
                                       ("best_tuned_f2_model.pt", {"use_best_tuned_f2": True})):
                checkpoint = torch.load(continued / filename, weights_only=True)
                verify_checkpoint(checkpoint, metadata, config, data, "audit", True, **selector)
            with patch.object(grade_resume, "save_checkpoint") as save:
                grade_resume.repair_epoch(continued, resumed)
                save.assert_not_called()

    def test_resume_before_first_commit_for_another_five_grade_preset(self):
        experiment = "lens_tiny_5class"
        config = replace(FIVE_CLASS_CONFIGS[experiment], num_epochs=1, use_scheduler=False, num_workers=0)
        dataset = TensorDataset(torch.randn(15, 4), torch.arange(15) % 5)
        loader = DataLoader(dataset, batch_size=config.batch_size)
        manifest = pd.DataFrame({"split": ["train", "val"], "level": [0, 0]})
        with TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as stderr:
            output = Path(temporary) / "run-e072ec24"
            with (patch.object(training, "read_dataset", return_value=(manifest, "audit")),
                  patch.object(training, "create_dataloader", return_value=loader),
                  patch.object(training, "create_grade_model", side_effect=lambda *a, **k: nn.Linear(4, 5)),
                  patch.object(training.torch.cuda, "is_available", return_value=False)):
                with patch.object(training, "train_one_epoch", side_effect=InterruptedError):
                    with self.assertRaises(InterruptedError):
                        training.run_five_class(output, experiment, config=config)
                self.assertFalse((output / grade_resume.LAST_CHECKPOINT).exists())
                with patch("sys.argv", ["train_transfer_learning.py", "--resume", str(output.with_name("run-e072ce24"))]):
                    with self.assertRaises(SystemExit) as error:
                        train_transfer_learning.main()
                self.assertEqual(error.exception.code, 2)
                self.assertIn(f"Did you mean {output}?", stderr.getvalue())
                with patch("sys.argv", ["train_transfer_learning.py", "--resume", str(output)]):
                    train_transfer_learning.main()
            checkpoint = grade_resume.load_committed_epoch(output)["checkpoint"]
            self.assertEqual(checkpoint["epoch"], 1)
            self.assertNotIn("scheduler_state_dict", checkpoint)
