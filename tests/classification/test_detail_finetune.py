import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

from src.classification.checkpoint_selection import DR01_AUC_MONITOR, CheckpointSelection
from src.classification.detail_dr01 import DETAIL_DR01, DETAIL_FINETUNE, DETAIL_FINETUNE_1024, LensDetailFinetune, load_detail_dr01
from src.classification.presets import EXPERIMENT_CONFIGS


class DetailFinetuneTests(unittest.TestCase):
    def test_paired_gelu_preserves_source_logit_difference(self):
        torch.manual_seed(42)
        source = nn.Linear(256, 5)
        model = LensDetailFinetune().eval()
        model.initialize_classifier(source)
        embedding = torch.randn(24, 256) * 2
        original = source(embedding)
        torch.testing.assert_close(model.classifier(embedding).flatten(), original[:, 1] - original[:, 0],
                                   atol=2e-6, rtol=0)
        self.assertEqual(model.classifier[0].out_features, 64)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.pt"
            torch.save({"model_name": DETAIL_FINETUNE, "classifier_dropout": .2,
                        "model_state_dict": model.state_dict()}, path)
            restored, _ = load_detail_dr01(path)
            torch.testing.assert_close(restored.classifier(embedding), model.classifier(embedding), rtol=0, atol=0)

    def test_head_only_keeps_batchnorm_in_eval_and_can_be_unfrozen(self):
        model = LensDetailFinetune()
        inputs = torch.randn(2, 3, 288, 288)
        model.set_head_only(True)
        model.train()
        self.assertTrue(model.classifier.training)
        self.assertFalse(any(m.training for m in model.encoder.modules()))
        before = {name: buf.clone() for name, buf in model.encoder.named_buffers()}
        model(inputs).square().mean().backward()
        self.assertTrue(all(p.grad is None for p in (*model.encoder.parameters(), *model.pool.parameters())))
        self.assertTrue(all(p.grad is not None for p in model.classifier.parameters()))
        for name, buf in model.encoder.named_buffers():
            self.assertTrue(torch.equal(before[name], buf))
        model.set_head_only(False)
        model.zero_grad(set_to_none=True)
        model(inputs).square().mean().backward()
        self.assertTrue(all(p.grad is not None for p in (*model.encoder.parameters(), *model.pool.parameters())))
        self.assertTrue(any(not torch.equal(before[name], buf) for name, buf in model.encoder.named_buffers()))

    def test_reset_patience_preserves_the_global_checkpoint(self):
        monitor = CheckpointSelection(DR01_AUC_MONITOR, .001, 2, 0)
        self.assertEqual(monitor.update(.83, 1), (True, False))
        self.assertEqual(monitor.update(.82, 2), (False, False))
        self.assertEqual(monitor.update(.82, 3), (False, True))
        monitor.reset_patience()
        self.assertEqual(monitor.stale_epochs, 0)
        self.assertEqual(monitor.update(.80, 4), (False, False))
        self.assertEqual(monitor.best, .83)
        self.assertEqual(monitor.update(.831, 5), (True, False))

    def test_presets_keep_independent_protocols(self):
        old, new = (EXPERIMENT_CONFIGS[name] for name in (DETAIL_DR01, DETAIL_FINETUNE))
        self.assertEqual((old.num_epochs, old.warmup_epochs), (60, 3))
        self.assertEqual((new.num_epochs, new.warmup_epochs, new.early_stopping_patience), (40, 0, 8))
        self.assertEqual((new.batch_size, new.effective_batch_size, new.num_workers), (16, 32, 6))
        self.assertEqual((new.learning_rate, new.classifier_learning_rate, new.backbone_last_stage_learning_rate),
                         (3e-4, 1e-4, 1e-5))
        large = EXPERIMENT_CONFIGS[DETAIL_FINETUNE_1024]
        self.assertEqual((large.image_size, large.num_epochs, large.warmup_epochs, large.effective_batch_size),
                         (1024, 40, 3, 32))
        self.assertEqual((large.classifier_learning_rate, large.backbone_last_stage_learning_rate), (1e-4, 3e-5))
