"""Offline checks for the shared timm model factory and fine-tuning groups."""
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch

from src.classification.presets import FIVE_CLASS_CONFIGS, TIMM_MODELS
from src.classification.train_convnext_tiny_5class import create_grade_model
from src.classification.train_transfer_learning import main
from src.classification.training import configure_training_mode, create_model, create_optimizer


class ImageNetModelTests(unittest.TestCase):
    def test_heads_and_optimizer_groups(self):
        for name in TIMM_MODELS:
            with self.subTest(model=name), torch.device("meta"):
                config = FIVE_CLASS_CONFIGS[f"{name}_5class"]
                binary = create_model(name, pretrained=False)
                self.assertEqual(binary.get_classifier().out_features, 1)
                model = create_grade_model(pretrained=False, model_name=name)
                self.assertEqual(model.get_classifier().out_features, 5)
                configure_training_mode(model, replace(config, training_mode="head_only"))
                head = set(model.get_classifier().parameters())
                self.assertEqual({p for p in model.parameters() if p.requires_grad}, head)
                optimizer = create_optimizer(model, config)
                classifier, backbone = optimizer.param_groups
                self.assertEqual(set(classifier["params"]), head)
                self.assertEqual(set(backbone["params"]), set(model.parameters()) - head)
                self.assertEqual((classifier["lr"], backbone["lr"]), (1e-4, 1e-5))
                configure_training_mode(model, config)
                self.assertTrue(all(p.requires_grad for p in model.parameters()))

    def test_cli_overrides_reach_the_five_class_optimizer(self):
        for name in (*TIMM_MODELS, "convnext_tiny"):
            args = [
                "train_transfer_learning.py", "--experiment", f"{name}_5class",
                "--dataset", "clean_dataset", "--preprocessed", "--preprocessing", "crop_resize",
                "--batch-size", "20", "--epochs", "50", "--backbone-lr", "3e-5", "--classifier-lr", "2e-4",
                "--dropout", "0.4", "--weight-decay", "0.02", "--early-stopping-patience", "5",
                "--early-stopping-min-delta", "0.002",
            ]
            with self.subTest(model=name), patch("sys.argv", args), patch(
                "src.classification.train_convnext_tiny_5class.run_five_class"
            ) as train, torch.device("meta"):
                main()
                config = train.call_args.kwargs["config"]
                self.assertEqual(train.call_args.args[2], "clean_dataset")
                self.assertTrue(train.call_args.kwargs["pretrained"])
                self.assertEqual((config.batch_size, config.num_epochs, config.preprocessing), (20, 50, "crop_resize"))
                self.assertEqual((config.early_stopping_patience, config.min_delta_val_loss), (5, 0.002))
                self.assertEqual((config.classifier_dropout, config.prefetch_factor), (0.4, 1))
                self.assertTrue(config.preprocessed and config.persistent_workers)

                model = create_grade_model(pretrained=False, model_name=name, dropout=config.classifier_dropout)
                classifier, backbone = create_optimizer(model, config).param_groups
                head = model.get_classifier() if name in TIMM_MODELS else model.classifier
                self.assertEqual(set(classifier["params"]), set(head.parameters()))
                self.assertEqual(set(backbone["params"]), set(model.parameters()) - set(head.parameters()))
                self.assertEqual((classifier["lr"], backbone["lr"]), (2e-4, 3e-5))
                self.assertEqual((classifier["weight_decay"], backbone["weight_decay"]), (0.02, 0.02))
