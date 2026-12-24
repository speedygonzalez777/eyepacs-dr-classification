# LensNet V4 — training on images

## Full Split training

**Completed on December 15, 2026.** [Run `20261214T231517Z-67c2ea69`](../../results/classification/fine_tuning/lens_v4_tiny/lens_v4_tiny_5class_image_split_full/20261214T231517Z-67c2ea69/) stopped at epoch 25. Epoch 10 reached 0.61046 macro F1 during partial unfreezing. The best fully open epoch was 12 at 0.60893. [Validation trajectory](../../results/classification/fine_tuning/lens_v4_tiny/lens_v4_tiny_5class_image_split_full/20261214T231517Z-67c2ea69/history.csv) · [Comparison with Frozen and independent classifiers](lensnet_v4_prediction_fusion.md)

From the repository root, start or resume this single seed-42 run with `& .\scripts\run_lens_v4_images.ps1 -FullSplit`. The paired experiment described below retains its own queue. The full run uses the existing Split architecture, image loaders, optimizer groups, evaluator and reporting loop.

Use the patient-disjoint `clean_dataset` development cohort (21,250 train and 4,626 validation eyes). The manifest digest must match both sources. The global input is CLAHE 512. The Detail input is CLAHE 1024 with its field-of-view mask. Use the paired transforms described below for training only.

- Global starts from [V2 Tiny KD](../../results/classification/knowledge_distillation/lens_v2_tiny/lens_v2_tiny_5class_kd/20261210T221431Z-3a6c6509/best_macro_f1_model.pt), epoch 72, selected by validation macro F1 (0.6055). Remove the final linear classifier.
- Detail starts from the [preserved five-grade MultiTask Scratch classifier](lens_detail_joint_scratch.md#preserved-five-grade-multitask-classifier-and-encoder), run `20261213T171708Z-3e88747e`, epoch 35 (AP01 0.4965). Keep its projection, EyePACS BatchNorm buffers and all 230,337 learned pooling parameters. Discard its grade head. Both files are pinned by SHA-256.
- Initialize the three Split heads from scratch. Global supplies group masses and conditional DR2/DR3, Detail supplies conditional DR0/DR1. Before epoch 1, one frozen pass over unaugmented training images estimates the 448 feature means and population standard deviations (floor 1e-6). This avoids importing normalization fitted to another Detail encoder. Checkpoints include these buffers.
- Optimize five-grade cross-entropy alone. There is no teacher, DDR task or feature cache. The conditional Detail term receives direct supervision on DR0/DR1 eyes. Keep encoder BatchNorm statistics fixed and encoder stochastic layers disabled throughout. Head dropout is 0.2.

| Epochs | Trainable weights | Count | Peak head LR | Peak Global / Detail LR |
|---|---|---:|---:|---|
| 1–5 | Split heads only | 86,917 | 3e-4 | Frozen, including pooling |
| 6–10 | Add global fusion and projection, Detail projection and pool, global stage 4 with downsampling and Detail stage 5 | 8,622,153 | 6e-5 | Readouts 8e-6 / 6e-6, last stages 4e-6 / 3e-6 |
| 11–40 | All weights including stems | 13,711,613 | 3e-5 | Readouts 4e-6 / 3e-6, last stages 2e-6 / 1.5e-6, preceding stages 1e-6 / 7.5e-7, earlier blocks 5e-7 / 3.75e-7 |

Use half the phase peak in the first epoch of each phase. Reach peak in the second and hold through the first two phases. Decay from epoch 12 to 5% of peak at epoch 40 by cosine. AdamW carries moments across releases, with weight decay 0.01 and gradient norm clipping at 1. Use BF16 encoders, FP32 heads and loss, four training workers, two validation workers and batch 8 × 4 accumulation. Each full epoch has 2,657 batches and 665 updates including a final two-eye update.

The head starts at the frozen V4 learning rate. The [earlier image Split trajectory](../classification/lens_detail_lesions.md#baseline) showed increasing validation CE (0.5061 to 0.5361 between epochs 1 and 11). This motivated a separate head phase, lower encoder rates and a shorter budget. The full run still showed increasing validation CE between epochs 10 and 25.

**Selection and recovery.** Maximize validation five-grade argmax macro F1 across all phases. Save every strict improvement, keeping the earliest tie. Reset only the patience reference at epoch 11. Count stale epochs from epoch 14 with min_delta 0.001 and patience 12. The earliest stop is after epoch 25. Also save the best fully open macro F1, maximum AP01 (DR1 minus DR0 log score on true DR0/DR1), binary ROC-AUC (any DR), tuned binary F2 at specificity ≥ 0.90 and minimum five-grade validation CE. The standard binary metrics use threshold 0.5. All choices use validation only.

The queue stores the ID in `runs/lens-v4/image-queues/full-split-seed42/split_full.txt`. Results go to `results/classification/fine_tuning/lens_v4_tiny/lens_v4_tiny_5class_image_split_full/<run_id>/`. The atomic `last_checkpoint.pt` restores weights, optimizer, RNG, history, selectors and stopping state. Phase, rates, order and transforms follow from the saved schedule, seed and next epoch. An incomplete epoch repeats. After the first committed epoch, resume needs the images and manifest but no initialization files. A completed run is skipped.

**Technical check only.** [Smoke run](../../runs/lens-v4/image-smoke/lens_v4_tiny_5class_image_split_full/20261214T220132Z-551af576/) used 8 eyes per grade per split and four epochs, with releases at epochs 2 and 3. Both transitions resumed from disk. Gradient checks passed, and Detail weights, pooling and BatchNorm buffers matched the archive exactly after epoch 1. All seven best files loaded strictly. Reloading the last checkpoint reproduced all 93 validation metrics. PyTorch 2.11.0+cu128 on an RTX 4070 Ti SUPER 16 GB peaked at 7,285 MiB allocated and 8,078 MiB reserved with batch 8 × 4 and zero loader workers. This measures a short run. It provides no estimate of full-cohort accuracy.

## Earlier paired experiment

## Pico teacher evaluation

Advance flat_both and split to image training without Pico. The [latest series](../../runs/lens-v4/series/20261212T211556Z-82f89510/summary.csv) evaluated seeds 42, 43, and 44. Fixed epoch 12 is the primary comparison, as specified in the [earlier protocol](lensnet_v4_boundary.md). Best-epoch results are supplementary. The frozen heads were not fine-tuned for this evaluation.

[Replay of all nine runs](../../runs/lens-v4/image-audit/check_kd.py) confirmed that saved confusion matrices agreed with predictions after reloading the heads. The [full metrics](../../runs/lens-v4/image-audit/metrics.csv) include precision, recall, F1, and AP for all five grades, both pairwise AP scores, recall at fixed specificity, and the 5×5 confusion matrix for each seed and selection criterion. Rows are ground-truth grades and columns are predictions.

| Variant, epoch 12 | Seed | Macro F1 | F1 DR1 | F1 DR3 | AP01 | AP23 | DR2→3 | DR3→2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| flat_both | 42 | 0.6125 | 0.3446 | 0.4465 | 0.4672 | 0.4643 | 41 | 60 |
| flat_both | 43 | 0.6099 | 0.3427 | 0.4434 | 0.4718 | 0.4751 | 40 | 60 |
| flat_both | 44 | 0.6138 | 0.3346 | 0.4587 | 0.4683 | 0.4747 | 43 | 59 |
| split | 42 | 0.6120 | 0.3701 | 0.4474 | 0.5178 | 0.4625 | 46 | 57 |
| split | 43 | 0.6086 | 0.3697 | 0.4444 | 0.5125 | 0.4686 | 45 | 57 |
| split | 44 | 0.6120 | 0.3602 | 0.4464 | 0.5172 | 0.4759 | 48 | 56 |
| split_kd23 | 42 | 0.6104 | 0.3701 | 0.4312 | 0.5178 | 0.5325 | 41 | 60 |
| split_kd23 | 43 | 0.6095 | 0.3697 | 0.4352 | 0.5125 | 0.5391 | 40 | 59 |
| split_kd23 | 44 | 0.6131 | 0.3596 | 0.4384 | 0.5172 | 0.5328 | 41 | 60 |

| Mean across three seeds | Macro F1 | F1 DR0 | DR1 | DR2 | DR3 | DR4 | DR1 recall at 90% / 95% specificity |
|---|---:|---:|---:|---:|---:|---:|---:|
| flat_both | 0.6121 | 0.9326 | 0.3406 | 0.6725 | 0.4495 | 0.6651 | 0.6208 / 0.5125 |
| split | 0.6109 | 0.9351 | 0.3667 | 0.6708 | 0.4461 | 0.6358 | 0.6375 / 0.5542 |
| split_kd23 | 0.6110 | 0.9351 | 0.3664 | 0.6744 | 0.4349 | 0.6441 | 0.6375 / 0.5542 |

| KD23 change vs. split | Threshold | Result | 95% interval for difference | Point estimate criterion |
|---|---:|---:|---:|---|
| AP23 | ≥ +0.030 | +0.06580 | [+0.03745, +0.09170] | Met |
| F1 DR3 | ≥ +0.020 | −0.01114 | [−0.05274, +0.02833] | Missed at every seed |
| Macro F1 | ≥ +0.005 | +0.00011 | [−0.01031, +0.01024] | Missed at every seed |
| F1 DR1 | ≥ −0.010 | −0.00022 | [−0.00074, 0.00000] | Met |

With KD23, DR2→DR3 errors fell from 46.3 to 40.7, but correct DR3 predictions fell by 3.7 on average (51.0 → 47.3). DR3→DR2 errors rose from 56.7 to 59.7. AP measures ranking within the true grade pair. Five-class argmax also depends on group probability mass and logit scale. The experiment does not isolate calibration as the sole explanation. The DR3 F1 interval allows a positive effect, but the specified empirical criterion was not met.

After selecting each best epoch, macro F1 was 0.6159 / 0.6143 / 0.6133, respectively, and ΔDR3 F1 with KD was −0.00961. Both comparisons support the same decision. [Per-seed intervals](../../runs/lens-v4/image-audit/individual_ci.json) · [Fixed epoch](../../runs/lens-v4/image-audit/fixed_deltas.json) · [Best epoch](../../runs/lens-v4/image-audit/best_deltas.json).

The paired bootstrap sampled 2,489 validation patients with replacement over 2,000 replicates, with both eyes assigned the same multiplicity. Each replicate evaluated all models and averaged differences over seeds. Validation contains 4,626 images, including 320 DR1 and 118 DR3. Repeated selection on this cohort limits interpretation. Intervals condition on learned weights without selection adjustment. No test data was used.

## Paired training design

Both variants have 13,711,613 parameters, the same inputs, encoder initialization, and training budget. They use V2 KD epoch 72 and local Detail 1024 epoch 15, matching the original heads. The V2 checkpoint had been distilled from ConvNeXt Tiny. The new training has no active teacher. The variants differ in fusion and fitted head weights. In flat_both, all outputs see both branches. In split, conditional DR01 comes from the local branch, while group masses and conditional DR23 come from the global branch. All five grades compete in the final argmax.

- Load heads from the end of epoch 12 for seed 42 in the latest series, with run IDs `20261212T211556Z-3d664c3a` and `20261212T211602Z-de2114cc`. Match seeds and budget without selecting the highest validation score. Verify source SHA-256 hashes, configuration, filenames, grades, patient disjointness, and cache–manifest agreement.
- Use CLAHE 512 and 1024 images for the entire fit. Training contains 21,250 images. Synchronize flips, ±15° rotations, zoom up to 1.05, zoom-induced displacement, brightness, and contrast. Apply the same geometry to the 1024 image and FOV mask. Sample parameters from the seed, epoch, and image index. Validation uses no augmentation.
- Minimize CE + 0.10 × (1 − cos G) + 0.20 × (1 − cos L). References are frozen, unaugmented representations of **the same training image**, separately for each branch. Retain head normalization statistics, freeze BatchNorm statistics, and disable encoder stochastic depth and dropout. Unfrozen weights and affine parameters receive gradients in eval mode. Head dropout stays active. The penalty weights and learning rates were design choices made before full training, with no evidence of optimality.
- For split, DR2–4 images supply no direct CE gradient to the DR01 decision. The local branch also receives a penalty for drifting from its local representation. No lesion statistics enter the model. The previous cache files supply reference global embeddings.

### Schedule

| Starting epoch | Newly trainable modules | Peak LR G / L | Total trainable parameters |
|---|---|---|---:|
| 1 | Head, G fusion and projection, L projection and pooling | 1.2e−5 / 8e−6 | 770,505 |
| 3 | G stage 4 with downsampling, L stage 5 | 6e−6 / 4e−6 | 8,622,153 |
| 6 | G stage 3 with downsampling, L stage 4 | 3e−6 / 2e−6 | 13,304,301 |
| 10 | Both stems and remaining stages | 1.5e−6 / 1e−6 | 13,711,613 |

Peak head LR is 6e−5. Each group starts at half of its peak LR, reaches peak on its second active epoch, then decays to 5% on a cosine schedule. AdamW carries moments between phases. Weight decay is 0.01 and gradient norm is clipped at 1. Encoders use BF16, and the head, losses, and optimizer use FP32. Physical batch size is 8 with 4 accumulation steps. Each window is normalized by its actual image count, including the final window with 2 examples. A full epoch has 2,657 batches and 665 updates.

Train at most 60 epochs and monitor validation argmax macro F1. Saving a new maximum is independent of min_delta 0.001. At the start of epoch 10, reset the patience reference and retain the prior maximum. The counter does not increase until after epoch 12. Patience 12 allows stopping no earlier than after epoch 24. Save a separate best checkpoint from the fully unfrozen phase.

### Benchmark and tests

RTX 4070 Ti SUPER 16 GB, PyTorch 2.11.0+cu128, all groups active. Timing includes preprocessed PNG loading with four workers and prefetch, synchronized augmentations, transfer, forward, both penalties, backward, clipping, and AdamW. After warming up on 32 images, measure the next 96 images and three updates. Exclude worker startup, validation, and checkpoint writes. Full-epoch cost may differ.

| Variant | Batch × accumulation | Images/s | Peak allocated MiB | Peak reserved MiB |
|---|---|---:|---:|---:|
| split | 2 × 16 | 31.06 | 2026 | 2272 |
| split | 4 × 8 | 46.04 | 3766 | 4262 |
| split | 8 × 4 | 54.59 | 7286 | 8054 |
| split | 16 × 2 | Exceeded cap | — | — |
| flat_both | 8 × 4 | 55.38 | 7287 | 8030 |

The benchmark-only memory cap was 11,790 MiB (72% of VRAM). Batch size 16 exceeded that cap, leaving insufficient headroom. It was not tested against the full card capacity. [Split benchmark](../../runs/lens-v4/image-benchmark-split.json) · [flat_both](../../runs/lens-v4/image-benchmark-flat_both.json).

Both variants passed a smoke run with 8 images per grade in each of training and validation. Training was shortened to four epochs and resumed from disk after the second. Checks covered finite gradients, gradient presence, and frozen groups. [Checkpoint replay](../../runs/lens-v4/image-audit/weights_check.json) reproduced all 93 validation metrics for both models. These checks do not estimate classification quality.

The [GPU comparison with a different worker count](../../runs/lens-v4/image-audit/resume_check.json) yielded identical macro F1 across all four epochs. The maximum weight difference was 8.58e−6. Small differences already appeared in epoch 2 before resume. A [separate deterministic run](../../runs/lens-v4/image-audit/deterministic_check.json) of split, with 2 images per grade per split and batch 4 × 2, matched weights, AdamW state, and history against uninterrupted training. The production queue does not require deterministic GPU kernels.

Unit tests cover real encoders under CE alone, weight updates and frozen groups, the final partial window, augmentation consistency, console reporting, the schedule, validation, corrupted checkpoints, and state restoration. Test files were test_lens_v4_images, test_lens_v4, test_training_progress, test_f2_checkpoint_selection, test_detail_multitask, test_lesion_probe, test_lens_dual, test_dr01_specialist, and test_lens_dr01_hierarchy. The recorded result was 60 passing tests and 12 subtests, with an anyio plugin API deprecation warning.

## Paired run instructions

From the repository root, `& .\scripts\run_lens_v4_images.ps1` runs preflight, then flat_both and split in separate processes. `-CheckOnly` runs preflight alone. The IDs for both runs are in `runs/lens-v4/image-queues/paired-seed42`. Repeating the queue reuses its IDs and resumes after the last committed epoch, repeating an incomplete epoch. Completed runs are skipped. A lock prevents concurrent execution of the same queue. Use another -QueueName for a new independent queue.

Results are stored at `results/classification/fine_tuning/lens_v4_tiny/lens_v4_tiny_5class_image_<variant>/<run_id>/`. The history.csv records each grade's F1, precision, recall, AP, and support, the confusion matrix, QWK, AP and AUC for both pairs, DR1 recall at minimum 90% and 95% DR0 specificity, attained specificity, thresholds, feature drift penalties, and all learning rates. Thresholds diagnose the validation pairs and do not control the predicted grade. Console reporting follows the shared format.

For comparisons, retain `best_macro_f1_model.pt` and `best_unfrozen_macro_f1_model.pt`. The earlier filename `best_model.pt` aliases the first. CE and F2 provide additional selection criteria. Resume uses `last_checkpoint.pt`. The trainer's `load_image_checkpoint` loads the full model from a saved file without the teacher cache, auxiliary embeddings, or original initialization checkpoints. Inference uses normalized 512 and 1024 RGB and a binary 1024 field-of-view mask.

[Trainer](../../src/classification/train_lens_v4_images.py) · [Data](../../src/classification/lens_v4_images.py) · [CLI](../../scripts/train_lens_v4_images.py) · [Queue](../../scripts/run_lens_v4_images.ps1) · [Benchmark](../../scripts/benchmark_lens_v4_images.py) · [Tests](../../tests/classification/test_lens_v4_images.py).
