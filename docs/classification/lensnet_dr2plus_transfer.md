# LensNet DR2+ transfer from trained models

Keep **V2 Tiny KD epoch 73** as the primary single-model baseline. The frozen-head control and paired partial fine-tuning experiment are configured. Keep **V1 Tiny KD epoch 64** as the lower-compute candidate and **Detail 1024 epoch 40** as the candidate with complementary predictions. The analysis below uses development data. Test evaluation and training results are pending.

## Verified baseline and binary scratch control

`best_val_ce_model.pt` is readable at run `20261210T221431Z-3a6c6509`. Its SHA-256 is `801266bdb4f1b689d9005e0d12dbe04682d84bc8cd91ca1d17158110fe7a8452`. The file loads strictly as LensNet V2 Tiny and records epoch 73, the expected run ID, architecture, and clean split. The indexed history reports validation CE 0.44847 at epoch 73 and selects epoch 72 by macro F1. The archived epoch-73 logits carry the same checkpoint and split digests. CUDA BF16 replay of the first batch of 24 validation eyes reproduced their DR2+ probabilities exactly. [Checkpoint selection audit](../../runs/lensnet-v3a/v2-kd-audit/selection.json) · [Validation logits](../../runs/lensnet-v3a/v2-kd-audit/v2kd_ce_val.npz)

The reference score is the sum of DR2, DR3, and DR4 softmax probabilities computed in float64. Calibration uses every distinct validation score, keeping ties together. All 4,626 eyes belong to the unchanged `clean_dataset` validation split, with 925 positive eyes and 2,489 distinct patients. The maximizing threshold at minimum specificity 0.90 is **`0.16695771347303012`** with the inclusive decision rule. PR-AUC is average precision. [Shared threshold optimizer](../../src/classification/binary_operating_points.py) · [Manifest](../../manifests/clean_dataset/manifest.csv)

| Model and operating point | ROC-AUC | PR-AUC | Recall | Specificity | Precision | F1 | F2 | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| V2 KD e73 at 0.5 | 0.95077 | 0.89530 | 78.81% | 97.00% | 86.79% | 0.82606 | 0.80286 | 3590 / 111 / 196 / 729 |
| V2 KD e73 at validation F2 threshold | 0.95077 | 0.89530 | 88.11% | 90.73% | 70.38% | 0.78253 | 0.83882 | 3358 / 343 / 110 / 815 |
| V2 binary scratch e60 at validation F2 threshold | 0.92546 | 0.85679 | 82.38% | 91.60% | 71.02% | 0.76276 | 0.79824 | 3390 / 311 / 163 / 762 |

The scratch run `20261223T001646Z-b87cf39b` recorded 72 epochs and selected epoch 60. Its prediction roster and binary target match the manifest. Recomputing the threshold from the saved probabilities reproduced its `0.08632347732782364` decision point and F2. Run `20261223T001459Z-3557afb0` has a configuration and no recorded epochs. Under the same minimum-specificity rule, the KD reference recovered 53 additional positives and generated 32 additional false positives. Of its 110 false negatives, **109 are DR2**. DR1 accounts for **143 of 343 false positives**, with a false-positive rate of 44.69% versus 5.92% for DR0. For the scratch control, DR2 recall was 78.49% and the DR1 false-positive rate was 28.13%. These operating points motivate monitoring the DR1/DR2 trade-off explicitly. [Scratch configuration](../../configs/lens_v2_tiny_dr2plus.json) · [Scratch history](../../results/classification/from_scratch/lens_v2_tiny/lens_v2_tiny_dr2plus/20261223T001646Z-b87cf39b/history.csv) · [Scratch predictions](../../results/classification/from_scratch/lens_v2_tiny/lens_v2_tiny_dr2plus/20261223T001646Z-b87cf39b/val_predictions.csv)

## Reuse without further weight updates

The table compares single checkpoints and fixed, equal-weight probability averages. I aligned the archived logits with the existing validation roster by image ID, applied float64 softmax to each model separately, and summed DR2–DR4 before averaging. The full-validation F2 uses the same calibration and evaluation eyes. The pooled OOF column fits each candidate's threshold on four folds and applies it to the fifth, with patients grouped using `StratifiedGroupKFold(5, shuffle=True, random_state=42)` stratified by original grade. The checkpoint candidates come from prior development work on these same patients. OOF here measures threshold transfer within development. [Generations archives](../../runs/lensnet-generations/) · [V2 KD archives](../../runs/lensnet-v3a/v2-kd-audit/) · [Detail and V4 replay](lensnet_v4_prediction_fusion.md) · [V2 continuation report and predictions](../../runs/lens-multi-teacher/comparison/)

| Candidate | GMAC/eye | ROC-AUC | PR-AUC | F2, full val | F2, OOF | OOF recall | OOF specificity |
|---|---:|---:|---:|---:|---:|---:|---:|
| **V2 KD e73** | 8.24 | 0.95077 | 0.89530 | 0.83882 | 0.83608 | 87.78% | 90.71% |
| V2 KD e52 | 8.24 | 0.95018 | 0.89463 | 0.83265 | 0.82818 | 86.92% | 90.54% |
| V2 KD e72 | 8.24 | 0.94903 | 0.89102 | 0.82781 | 0.82330 | 85.73% | 91.27% |
| V2 multi-teacher KD e14, matched | 8.24 | 0.94835 | 0.89152 | 0.83709 | 0.83504 | 88.11% | 90.14% |
| V2 five-grade CE continuation e14, matched | 8.24 | 0.93896 | 0.87421 | 0.81847 | 0.81240 | 83.89% | 91.89% |
| V2 binary scratch e60 | 8.24 | 0.92546 | 0.85679 | 0.79824 | 0.79576 | 82.05% | 91.62% |
| **V1 KD e64** | 3.74 | 0.94800 | 0.88794 | 0.82923 | 0.82205 | 85.30% | 91.62% |
| **Detail 1024 e40** | 7.82 | 0.94484 | 0.88254 | 0.82083 | 0.81366 | 84.97% | 90.71% |
| Dual-Tiny e59 | 8.14 | 0.94174 | 0.88190 | 0.82047 | 0.81769 | 85.73% | 90.38% |
| V3-A Tiny KD e47 | 8.53 | 0.94377 | 0.89006 | 0.82709 | 0.82517 | 85.62% | 91.70% |
| V4 Split Frozen | 16.06 | 0.94587 | 0.88114 | 0.82385 | 0.81928 | 85.08% | 91.46% |
| V4 Split Full | 16.06 | 0.94332 | 0.87594 | 0.82024 | 0.81432 | 84.11% | 91.92% |
| **V2 e73 + V1 e64** | 11.98 | 0.95306 | 0.89945 | 0.84052 | **0.83830** | 88.22% | 90.52% |
| V2 e73 + Detail e40 | 16.06 | 0.95514 | 0.90301 | 0.83741 | 0.83106 | 85.62% | 92.62% |
| V2 e73 + V1 e64 + Detail e40 | 19.80 | **0.95667** | **0.90519** | **0.84114** | 0.83696 | 87.24% | 91.52% |

V2 + V1 reduced OOF misses from 113 to 109 at the cost of seven additional false positives and about 45% more GMAC. Its full-validation F2 was 0.83866 when constrained to the standalone V2 specificity of 90.73%. The paired patient bootstrap interval for its OOF F2 difference is **−0.00717 to +0.01201**, using 2,000 seed-42 draws on the fixed OOF decisions. The interval for V2 + Detail is −0.01640 to +0.00627. Combining the two V2 checkpoints e73 and e72 scored 0.83333 OOF F2. Combining e73 with V4 Frozen scored 0.82746. Under a separate, exploratory minimum-specificity setting of 95% on full validation, V2 + Detail scored 0.82993 F2 versus 0.82527 for V2 alone. Keep this pair as a candidate if higher specificity becomes a separate objective. Equal fusion of V2 and V1 is the most economical combination that improved OOF F2 in this comparison. The uncertainty and cost favor retaining the single V2 as the primary reference.

The V1 file `best_model.pt` in run `20261206T162657Z-519f1bca` matched digest `31a79d152b6117f32482d4991d0cc74244e1b195863f0658630831aa459cf9a2`. The independent Detail five-grade file `best_macro_f1_model.pt` in the archive for run `20261213T171708Z-3e88747e` matched digest `79935fb601c2efddbd10719d96a74986ae6daa8c76abf3704c3d810e302e7f4a`. V3-A was re-scored by fresh BF16 inference on the full validation split using the epoch-47 macro F1 checkpoint from run `20261211T121831Z-d9216402`, digest `c6bbea8c8f0327815d23303ea952d672935717dff5c4b77daca87e55bd43e53e`. Equal averaging of V3-A and V2 e73 scored 0.82939 OOF F2. The matched architecture benchmark also shows higher latency and lower training throughput for V3-A. The archived DR0/DR1 routing variants preserve the sum of DR2–DR4 probabilities. They have no effect on the DR2+ ranking. [V1 checkpoint manifest](lensnet_generations/checkpoint_manifest.csv) · [Detail source receipt](../../runs/lens-v4/prediction-fusion/20261215T121920Z-a3453eb9/sources.json) · [V3-A benchmark](lensnet_v3a.md#benchmark-and-tests)

## Proposed training experiments

1. **Run a frozen linear head as a control.** Reuse the V2 e73 embedding directly before its five-way classifier. Train a single `Linear(192, 1)` with 193 weights and biases, frozen BatchNorm statistics and dropout disabled in the frozen network. Use the same architecture for V1 e64 and a 256-input linear head for Detail e40 if running the comparison across backbones. Fit only on the full 21,250-eye training split. The cached V2 e73 audit has a 2,701-eye training subset, so prepare full train embeddings for a budget-matched comparison. A second inexpensive control is a zero-initialized linear residual added to the original grouped logit. It starts with the reference predictions exactly. Prior Detail 1024 severity probes on frozen specialist features scored F2 0.80029 (linear) and 0.79411 (MLP). The results motivate a small control and provide no empirical reason to start with a deeper replacement head. [Frozen features](../../runs/lensnet-v3a/v2-kd-audit/v2kd_ce_train.npz) · [Prior Detail severity probes](../../runs/lens-detail-multitask-probes-1024/probe_results.json)
2. **Prioritize a paired partial fine-tune with the original five logits.** Start both arms from e73, unfreeze V2's last stage, top-down fusion, and classifier, and hold earlier stages and their BatchNorm statistics fixed. Use the unchanged grouped logit `m = logsumexp(z[2:5]) - logsumexp(z[0:2])`. Its sigmoid equals the original sum of positive-class probabilities. Compare `BCEWithLogits(m, level >= 2)` with the same BCE plus `0.5 * CE(z, level)`. Both arms start with the same binary ranking and model, and the auxiliary loss retains supervision within each binary group. Use an initial peak LR of `1e-5` for the unfrozen stage and fusion and `1e-4` for the classifier, with AdamW, effective batch 32, the existing standard augmentation and a fixed development budget of up to 15 epochs. Treat these rates and the auxiliary weight as a proposed starting recipe. Historical V2 continuation used a peak LR of `2e-5`, and its e14 five-grade KD and CE arms scored 0.83709 and 0.81847 on the re-grouped target. That supports guarding against representation loss, while the paired experiment measures whether true five-grade labels help under DR2+ fine-tuning. [Continuation protocol](lensnet_multi_teacher.md) · [V2 architecture](../../src/classification/lens_net_v2.py)
3. **Delay full fine-tuning until the partial comparison.** V4 Split Full's historical five-grade macro F1 peaked at 0.61046 at the end of partial unfreezing. The best after full unfreezing was 0.60893, followed by 0.60083 at epoch 25. For the strongest partial arm, compare full unfreezing at lower LR in early layers under the same split and update budget. Repeat the winning partial recipe on V1 e64 when inference cost matters. Use Detail e40 for the corresponding late-stage and pooling comparison if its complementary behavior at higher specificity is a priority. [V4 schedule and outcomes](lensnet_v4_prediction_fusion.md#checkpoint-identity-and-scope) · [Detail architecture](lens_detail_joint_scratch.md#inference-architecture-and-input)

Lock the patient split, preprocessing, augmentation, optimizer budget and seeds before the comparisons. Use seed 42 for initial checks and seeds 43 and 44 to confirm any gain. Select by validation F2 at specificity ≥90% and retain ROC-AUC, average precision, false-positive rates for DR0 and DR1, recall for DR2–DR4, and five-grade macro F1 for the auxiliary arm. For a promotion decision, compare fixed held-out-fold predictions with the existing e73 reference using paired patient resampling, and inspect results at comparable specificity. The binary scratch result supports prioritizing transfer in this comparison. Revisit scratch training if a materially different architecture or supervision method justifies a new control.

## Configured V2 fine-tuning runs

| Experiment and config | Trainable modules | Parameters | Objective | Peak learning rates |
|---|---|---:|---|---|
| [Frozen head](../../configs/lens_v2_dr2plus_frozen_head.json) | New `Linear(192, 1)` | 193 | Binary BCE | Head `3e-4` |
| [Grouped BCE](../../configs/lens_v2_dr2plus_grouped_bce.json) | Fourth downsampling transition and stage, top-down fusion, original classifier | 7,141,768 | Grouped BCE | Stage and fusion `1e-5`, classifier `1e-4` |
| [Grouped BCE + CE](../../configs/lens_v2_dr2plus_grouped_bce_ce.json) | Same as Grouped BCE | 7,141,768 | Grouped BCE + `0.5 * CE5` | Same as Grouped BCE |

The linear control keeps pretrained features in evaluation mode, including their BatchNorm buffers and dropout. The partial pair updates BatchNorm only in the trainable modules and uses the same initial weights, seed, batch order, augmentation, trainable scope and scheduler. Both keep all five logits. Grouped BCE computes the binary margin in FP32 from the two group log-sum-exp values. Validation uses the same float64 softmax grouping as the epoch-73 reference. Each run loads the original checkpoint strictly with its pinned SHA-256, then creates a fresh optimizer. The source checkpoint is opened for reading.

The frozen-head peak LR of `3e-4` comes from the earlier V2 frozen embedding probe. The partial pair uses `1e-5` in the pretrained feature blocks, below the `2e-5` peak of the earlier V2 continuation, with `1e-4` for direct adaptation of the classifier. All three use AdamW with weight decay `0.01`, BF16 autocast, clipping at global gradient norm 1, and 16 physical samples with two accumulation steps. The 15-epoch budget uses two epochs of linear warmup from half to full peak LR, then cosine decay to 10% at epoch 15. Patience is six epochs with improvement greater than `0.001` validation F2. Counting stale epochs starts at epoch 8, making epoch 13 the earliest stop. These settings carry over the continuation's warmup, LR floor and patience. Compare the partial runs at their best checkpoints and at matched completed epochs. [Frozen probe trainer](../../src/classification/train_lesion_probe.py) · [V2 continuation recipe](lensnet_multi_teacher.md#matched-intervention)

The input remains the `clean_dataset` patient split with CLAHE 512 PNGs, ImageNet RGB normalization, and the existing standard online augmentation for training. Each epoch shuffles all 21,250 training eyes without replacement. Each run evaluates 4,626 validation eyes, fits its threshold for maximum F2 at specificity ≥90%, records performance by original DR grade, and reports the F2 change from 0.83882. The partial pair also records five-class CE and validation macro F1. The first highest tuned F2 selects `best_model.pt`. The new training entry point uses only the development split. [Shared data loader](../../src/classification/training.py) · [Fine-tuning entry point](../../src/classification/train_lens_v2_dr2plus_finetune.py)

```powershell
Set-Location 'F:\ZPB\eyepacs-dr-classification'
$py = '.\.venv\Scripts\python.exe'
& $py -B -m src.classification.train_lens_v2_dr2plus_finetune --experiment lens_v2_dr2plus_frozen_head
& $py -B -m src.classification.train_lens_v2_dr2plus_finetune --experiment lens_v2_dr2plus_grouped_bce
& $py -B -m src.classification.train_lens_v2_dr2plus_finetune --experiment lens_v2_dr2plus_grouped_bce_ce
```

Add `--verify-only` to any command to check the configuration, development cache and source checkpoint without training. Add `--checkpoint <path>` if the byte-identical source file has been relocated. Runs write `config.json`, `history.csv`, `tensorboard/`, `last_checkpoint.pt`, `best_model.pt`, and `val_predictions.csv` under `results/classification/fine_tuning/lens_v2_tiny/<experiment>/<run-id>/`.

## Prepared test evaluation

The dedicated evaluator locks the threshold to the verified validation archive, checks the exact checkpoint digest, and uses its five-logit model with CUDA BF16, batch 24, CLAHE 512 PNGs, and ImageNet normalization. It applies the validation threshold unchanged to the 4,608-eye `clean_dataset` test split. The test specificity is an observed outcome. The existing final-test inventory contains earlier DR0 versus DR1–DR4 evaluations on these patients. This run measures the DR2+ target with the pinned protocol on the same held-out split. [Prior test cohort use](final_test_evaluation.md#cohort-and-independence) · [DR2+ evaluator](../../src/classification/evaluate_lens_v2_dr2plus.py)

```powershell
Set-Location 'F:\ZPB\eyepacs-dr-classification'
# Recompute the published validation metrics
.\.venv\Scripts\python.exe -B -m src.classification.evaluate_lens_v2_dr2plus
# Also verify the actual checkpoint bytes and load the model
.\.venv\Scripts\python.exe -B -m src.classification.evaluate_lens_v2_dr2plus --verify-checkpoint
# Run the prepared test evaluation
.\.venv\Scripts\python.exe -B -m src.classification.evaluate_lens_v2_dr2plus --evaluate-test
```

The last command writes `report.json`, `val_predictions.csv` and `test_predictions.csv` under `runs/lens-dr2plus-evaluation/v2-tiny-kd-e73/<run-id>/`. The report records both thresholds, all binary operating metrics, counts by true DR grade, and the calibration and checkpoint digests. The CLI accepts `--checkpoint` for a relocated byte-identical file. The validation-only default and checkpoint verification do not produce test predictions.
