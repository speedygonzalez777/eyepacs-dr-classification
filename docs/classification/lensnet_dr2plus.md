# LensNet DR2+ from scratch

The three selected architectures are **LensNet V2 Tiny**, **LensNet Detail 1024**, and **LensNet V1 Tiny**. The target is DR0 and DR1 for class 0, and DR2, DR3, and DR4 for class 1. V2 Tiny scratch run `20261223T001646Z-b87cf39b` recorded 72 epochs, with peak validation F2 of 0.79824 at epoch 60. Detail and V1 are configured. [Scratch result and transfer analysis](lensnet_dr2plus_transfer.md)

## Architecture selection

The table rescored available historical predictions on the same 4,626 `clean_dataset` validation eyes, including 925 DR2+ eyes. Image IDs and original grades were aligned with the manifest. Each five-grade score was computed as `P(DR2) + P(DR3) + P(DR4)`, applying softmax first where the archive stored logits. The F2 column uses a threshold fitted on that validation roster at specificity of at least 0.90. PR-AUC is average precision. GMAC counts are historical forward-pass estimates per eye at each architecture's native input size. Checkpoint selection and supervision varied across the historical runs. The results are development evidence for choosing architectures for the new experiment.

| Historical validation checkpoint | ROC-AUC | PR-AUC | F2 at Sp ≥ 90% | Recall | Specificity | Params (M) | GMAC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **V2 Tiny KD, epoch 73** | 0.95077 | 0.89530 | **0.83882** | 0.88108 | 0.90732 | 11.65 | 8.24 |
| V2 Tiny scratch CE, epoch 39 | 0.93799 | 0.86807 | 0.80796 | 0.84324 | 0.90624 | 11.65 | 8.24 |
| **Detail 1024 five-grade MultiTask Scratch, epoch 40** | 0.94484 | 0.88254 | **0.82083** | 0.86378 | 0.90057 | 1.97 | 7.82 |
| Detail 1024 five-grade MultiTask Scratch, epoch 35 | 0.94411 | 0.87950 | 0.81694 | 0.85297 | 0.90813 | 1.97 | 7.82 |
| **V1 Tiny KD, epoch 64** | 0.94800 | 0.88794 | **0.82923** | 0.87351 | 0.90165 | 4.87 | 3.74 |
| V1 Tiny scratch CE F2, epoch 77 | 0.92650 | 0.85931 | 0.79942 | 0.83676 | 0.90084 | 4.87 | 3.74 |
| V1 Capacity Matched scratch CE, epoch 62 | 0.89279 | 0.79569 | 0.72989 | 0.75135 | 0.90111 | 11.75 | 8.02 |
| Dual-Tiny 512 + 768 scratch CE, epoch 59 | 0.94174 | 0.88190 | 0.82047 | 0.86162 | 0.90273 | 6.91 | 8.14 |
| V4 Split Frozen (seed 43, epoch 5) | 0.94587 | 0.88114 | 0.82385 | 0.84541 | 0.92867 | 13.71 | 16.06 |
| V4 Split Full (seed 42, epoch 10) | 0.94332 | 0.87594 | 0.82024 | 0.84649 | 0.92164 | 13.71 | 16.06 |

[Generations logits and run audit](lensnet_generations/README.md) · [Checkpoint IDs and hashes](lensnet_generations/checkpoint_manifest.csv) · [V2 KD audit](lensnet_v3a.md) · [Detail and V4 replay](lensnet_v4_prediction_fusion.md) · [Cost inventory](../../results/classification/final_test_results.csv)

- **V2 Tiny** has the highest re-scored F2 among the archived standalone checkpoints examined. The later V2 multi-teacher run reached 0.83709 at the matched endpoint and its CE continuation reached 0.81847, with identical inference cost. V2 also exceeded the capacity-matched V1 in the original scratch experiment, with five-grade validation macro F1 of 0.563 versus 0.474. [Generations comparison](../research/comparisons.md#clean_dataset-validation--lensnet) · [V2 continuation predictions](../../runs/lens-multi-teacher/comparison/predictions.npz)
- **Detail 1024** provides a patch-based model with 1.97M parameters. Its re-scored F2 was within 0.0004 of Dual-Tiny and its forward pass used 0.32 fewer GMAC with 71% fewer parameters. The 1024 classification-only scratch run reached 0.5506 validation five-grade macro F1 in its archived evaluation, while the epoch-40 MultiTask variant reached 0.5836. The prior 1024 frozen severity probes scored 0.80029 F2 for linear and 0.79411 for MLP on the new target. [Detail scratch report](lens_detail_joint_scratch.md) · [Severity probe results](../../runs/lens-detail-multitask-probes-1024/probe_results.json) · [Checkpoint metrics](../../results/classification/final_test_results.csv)
- **V1 Tiny** used 45% of V2's GMAC and achieved 0.79942 F2 in the scratch CE run. Its KD checkpoint was within 0.0096 F2 of the highest V2 checkpoint. It gives the experiment a lower-compute candidate with historical results from the same validation cohort. [V1 checkpoint and curves](lensnet_generations/README.md)

### Other LensNet variants

| Variants | Evidence for this selection |
|---|---|
| V1 Nano/Base, DW7/GAP, mixed/GAP, nested GAP, and auxiliary or crop-only presets | The inventory records configurations without a comparable full validation replay for these variants. The accessible DR01-auxiliary F2 history peaked at 0.73480 for the original DR0-versus-DR1–DR4 endpoint. Two oversampling ablation run directories were visible but their contents were inaccessible during this review. [V1 inventory](../research/experiments.md#lensnet-audits-and-hierarchies) · [Augmentation study](lens_v1_augmentation_ablation.md) |
| V3-A Tiny and V2 frozen probes | V3-A KD peaked at 0.60205 validation macro F1, compared with V2 KD's 0.60549, on the original five-grade task. V3-A required 8.53 GMAC and reported 65.7 training images/s versus V2's 125.7 in the matched benchmark. The V2 frozen feature and lesion probes reached macro F1 of 0.61409 and 0.61638. The lesion probe cost 181.92 GMAC. The available results for these variants do not include aligned DR2+ scores. [V3-A comparison](lensnet_v3a.md) · [V2 probes](lens_v2_lesion_probe.md) · [Run inventory](../../results/classification/final_test_results.csv) |
| Dual-Tiny hierarchies, DR01 specialists, and Detail 768 | In the archived validation fusion table, the 53 probability outputs gave the same DR2+ ranking and F2 of approximately 0.82231. Reallocating DR0/DR1 probabilities preserved their total. The 1024 hierarchy cost up to 11.56 GMAC, and the standalone 768/1024 specialist runs targeted DR0 versus DR1 on that two-grade subset. [Hierarchy predictions](../../results/classification/hierarchy/lens_dual_tiny_dr01/fusion/1796683761013/oof_predictions.csv.gz) · [Specialist and hierarchy comparisons](../research/comparisons.md#clean_dataset-validation--dr0dr1-specialists) |
| Detail re-pooling, spatial readouts, and DDR pretraining | The re-pooling runs reached 0.54888 and 0.51959 validation five-grade macro F1. The DDR and spatial experiments focused on lesion or DR0/DR1 transfers. These results have different endpoints from the full-cohort DR2+ comparison. [Re-pooling](lens_detail_repool.md) · [Spatial readout](lens_detail_spatial.md) · [Run inventory](../../results/classification/final_test_results.csv) |
| V4 flat_g, factor_g, flat_both, factor_both, Split KD23 and early image variants | In the frozen-feature comparison, flat_g, factor_g, flat_both and Split averaged 0.6044, 0.6040, 0.6121 and 0.6109 macro F1 at fixed epoch 12. The two-branch V4 models cost around 16.06 GMAC. On the re-scored DR2+ task the available Frozen and Full predictions trail the V2 and V1 KD references. The other V4 modes have five-grade summaries with limited coverage of per-eye DR2+ predictions. [V4 boundary comparison](lensnet_v4_boundary.md#5-results-and-compute-cost) · [Image experiments](lensnet_v4_images.md) · [V4 validation replay](lensnet_v4_prediction_fusion.md) |
| Prediction fusions and ensembles | The two-model V4 replay produced F2 of 0.83455 for equal averaging and 0.83264 for the OOF mixture. These use multiple trained classifiers. [Fusion predictions](../../runs/lens-v4/prediction-fusion/20261215T121920Z-a3453eb9/predictions.csv.gz) · [Ensembles](eyepacs_ensemble.md) |

## Training protocol

All three runs initialize the full model with seed 42, use one randomly initialized output logit, and optimize unweighted `BCEWithLogitsLoss` with AdamW and native CUDA BF16. Each training eye is drawn once per epoch in shuffled order. V1 and V2 use the existing standard 512 px augmentation. Detail uses its existing mask-aware 1024 px augmentation and trains its EyePACS BatchNorm statistics. The image pipeline uses black-border crop, CLAHE, native resolution, and ImageNet RGB normalization. The Detail input includes the field-of-view support mask and uses 16 windows of 288 × 288 pixels. [Shared trainer](../../src/classification/training.py) · [Detail preprocessing](lens_detail_joint_scratch.md#inference-architecture-and-input)

| Preset | Peak LR | Weight decay | Physical × accumulation | Epoch cap / warmup | Patience |
|---|---:|---:|---:|---:|---:|
| [V2 Tiny](../../configs/lens_v2_tiny_dr2plus.json) | 3e-4 | 1e-4 | 16 × 2 | 120 / 10 | 12 |
| [Detail 1024](../../configs/lens_detail_1024_dr2plus.json) | 2e-4 | 0.02 on weights | 8 × 4 | 80 / 5 | 14 |
| [V1 Tiny](../../configs/lens_v1_tiny_dr2plus.json) | 3e-4 | 1e-4 | 16 × 2 | 120 / 5 | 12 |

V1 uses the 120-epoch cosine horizon of the original F2 experiment, which selected epoch 77 and logged 80 epochs. V2 uses the scratch CE schedule from the run that logged 72 epochs. Both retain dropout 0.2 and drop path 0.05. Detail inherits its scratch cosine schedule with a floor at 10% of peak LR, dropout 0.2, and gradient clipping at norm 1. Its classification-only benchmark reached 92.46 images/s and used 5.92 GiB at batch 8 × 4 compared with 88.54 images/s and 11.73 GiB at batch 16 × 2. All three use a patience reset threshold of 0.001 F2. [V1 configuration and history](../../results/classification/from_scratch/lens_tiny/lens_tiny_5class_f2/20261205T174012Z-8c8c7ede/) · [V2 configuration and history](../../results/classification/from_scratch/lens_v2_tiny/lens_v2_tiny_5class/20261209T154709Z-57fbf6d5/) · [Detail scratch benchmark](lens_detail_joint_scratch.md#benchmark-rtx-4070-ti-super-16-gb)

| Partition | Eyes | Patients | DR0–DR1 | DR2–DR4 |
|---|---:|---:|---:|---:|
| Train | 21,250 | 11,469 | 17,012 | 4,238 |
| Validation | 4,626 | 2,489 | 3,701 | 925 |
| Test | 4,608 | 2,480 | 3,692 | 916 |

The manifest retains its original `level` and `binary_label` columns. The trainer derives the new BCE target from `level >= 2` at batch time and records the existing split digest. The standard and tuned thresholds both have confusion counts broken down by true grade. Correct classification rates for DR0 and DR1 are grade-specific true-negative rates. Those for DR2–DR4 are grade-specific recall. [Manifest](../../manifests/clean_dataset/manifest.csv)

Each validation produces ROC-AUC, PR-AUC, Recall, Specificity, Precision, F1, F2, and the binary confusion matrix. The console uses 0.5 for the main block and reports the tuned operating point separately. The shared optimizer evaluates each distinct validation score with `score >= threshold`, keeping tied scores together. It maximizes F2 among points with specificity ≥ 0.90. Objective ties favor higher specificity, then higher recall, then higher threshold. The checkpoint with the highest tuned F2 wins, with the earlier epoch retained for ties. An explicit test evaluation applies the saved validation threshold to the test set. [Threshold optimizer](../../src/classification/binary_operating_points.py) · [Training and test entry point](../../src/classification/train_lens_dr2plus.py)

## PowerShell

Run from the repository root. The script uses the project's virtual environment and stops the queue at the first failed command.

```powershell
# Verify all three configurations and development caches
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_lens_dr2plus.ps1 -VerifyOnly

# Launch individual experiments
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_lens_dr2plus.ps1 -Model V2
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_lens_dr2plus.ps1 -Model Detail
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_lens_dr2plus.ps1 -Model V1

# Launch all three sequentially
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_lens_dr2plus.ps1
```

Each invocation creates a distinct run ID under `results/classification/from_scratch/` in one of these experiment directories.

| Model | Relative directory |
|---|---|
| V2 Tiny | `lens_v2_tiny/lens_v2_tiny_dr2plus/<run-id>/` |
| Detail 1024 | `lens_detail/lens_detail_1024_dr2plus/<run-id>/` |
| V1 Tiny | `lens_tiny/lens_v1_tiny_dr2plus/<run-id>/` |

Each run saves `config.json`, `history.csv`, `tensorboard/`, `last_checkpoint.pt`, `best_model.pt`, and `val_predictions.csv` from the selected epoch. The predictions retain image ID, patient ID, original grade, binary target, probability and decisions at both thresholds. To score test after training, use the actual directory printed by the command.

```powershell
$run = 'results/classification/from_scratch/lens_detail/lens_detail_1024_dr2plus/<run-id>'
.\.venv\Scripts\python.exe -B -m src.classification.train_lens_dr2plus --evaluate-test $run
```

This writes `test_predictions.csv` and `test_metrics.json` in the same run folder. The historical final-test inventory skips the DR2+ runs so the dedicated evaluator applies the correct target. Detail can build missing test inputs from the original JPEGs using the same preprocessing, including the support mask. Use `--images-dir` to point to a different JPEG directory.

## Verification

The configuration preflight found all 25,876 development images for each input resolution. The manifest check found disjoint patient sets across train, validation and test. The 512-pixel CLAHE test cache and the original test JPEGs for Detail were present. Inference-only checks exercised all three one-logit models on one eye per grade, checked the augmentation path and confirmed the Detail JPEG fallback. The console regression covers partial accumulation, F2 checkpoint selection, grade reporting and reuse of the validation threshold on a synthetic test cohort.
