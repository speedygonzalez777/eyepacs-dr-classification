# Final LensNet V2 Tiny continuation

**December 15, 2026.** The teacher cache is complete. Both GPU smoke runs finished. The full KD and CE runs have **not started**. Their selected checkpoints, validation scores and paired differences remain unknown.

[Research registry](../research/experiments.md#lensnet-audits-and-hierarchies) · [Benchmark and source histories](eyepacs_ensemble.md) · [Queue configuration](../../runs/lens-multi-teacher/config.json) · [Cache configuration](../../runs/lens-multi-teacher/cache/config.json)

## Run or resume

From PowerShell on the project machine, run the [queue](../../scripts/run_lens_multi_teacher.ps1) with the same command after any interruption.

```powershell
& 'F:\ZPB\eyepacs-dr-classification\scripts\run_lens_multi_teacher.ps1'
```

The script selects the project virtual environment, locks the queue and runs cache → KD → CE → comparison. A failed stage stops the queue. Completed stages are checked and skipped. The lock is released when the process exits. The optional switch `-CacheOnly` stops after cache and input checks. The optional switch `-Smoke` uses separate files under `smoke/`, 8 eyes per grade per split and two epochs with zero loader workers.

Outputs are under `runs/lens-multi-teacher/`. The permanent run IDs are `v2-kd-seed42` and `v2-ce-seed42`. Each directory will contain its own configuration, history, TensorBoard events, selected checkpoints and atomic `last_checkpoint.pt`. The [existing trainer](../../src/classification/train_convnext_tiny_5class.py) uses the shared progress and epoch reporter. The [paired protocol](../../src/classification/multi_teacher.py) supplies the cache, schedule, initialization and epoch diagnostics.

Training resumes from the last **committed epoch**. An interrupted epoch is replayed. The committed state contains model, AdamW, scheduler, scaler, early stopping, secondary selection scores, Python, NumPy, CPU and CUDA RNG, loader generators, history and ordered validation logits. The existing recovery code restores derived files if interrupted during publication. The first epoch can restart from the pinned source if no epoch was committed. An incompatible configuration or manifest stops the queue.

## Teacher targets

[Benchmark 20261215T141736Z-33e58a27](../../runs/lens-ensemble/20261215T141736Z-33e58a27/inputs.json) pins all sources. The equal mean gave validation log loss **0.425558**, multiclass Brier score **0.215556** and macro F1 **0.618431**. Logistic Frozen + ConvNeXt led macro F1 at 0.629566. The equal mean was chosen for probability quality. No fitted combiner or validation label supplies a training target.

| Key | Frozen model | Source run | Epoch | Input |
|---|---|---|---:|---|
| G | V2 Tiny KD | `20261210T221431Z-3a6c6509` | 72 | 512 |
| D | Independent Detail 5-class MultiTask Scratch | `20261213T171708Z-3e88747e` | 40 | Masked 1024 |
| F | V4 Split Frozen, seed 43 | `20261212T211625Z-87da7405` | 5 | Original 512 and masked 1024 encoder features |
| C | ConvNeXt-Tiny, binary BCE selection | `20261204T175843Z-2f30a63e` | 4 | 512 |

The [cache builder](../../src/classification/multi_teacher_cache.py) checks checkpoint, configuration and history hashes, source epochs and the clean manifest. It uses RGB crop, CLAHE, resize and ImageNet normalization without augmentation. Evaluation mode keeps the original pooling, classification heads and BatchNorm statistics fixed. Frozen uses its own verified feature blocks and FP32 Split head. Its local encoder differs from D. The image networks use CUDA BF16, with FP32 softmax. Inference uses batches of 16, split into eights for D. ConvNeXt shared the 512 input batch with G and used cuDNN benchmarking off. Its original validation replay used batches of 15 with benchmarking on. BF16 kernel choices can affect rounding.

The [training cache](../../runs/lens-multi-teacher/cache/train.pt) covers 21,250 eyes from 11,469 patients on `clean_dataset`. The key stores the split digest, benchmark identity, ordered image IDs, patients and grades. Each of 1,329 atomic batch files stores four five-class probability vectors per eye and a tensor checksum. Restart reuses every committed batch and can rebuild the final file from those batches alone. The final file stores both the four vectors in G,D,F,C order and their FP32 mean. Every batch matched the consolidated file. The maximum absolute probability sum error for the mean was 2.38 × 10⁻⁷.

- Split SHA-256 `eb1cff9611774ce6e66e8343d545b34fc2c17f93656bb10dad28b39aafb2e1ad`
- Mean tensor SHA-256 `362957865596bb304128bf7e9ffa7c72b4a6bf73b4261c65c6ec161c5654824b`

These are in-sample teacher predictions. The teachers have seen training data and share some representations. G is intentionally also the initialization to retain prior knowledge. Any measured benefit belongs to this combined protocol.

## Matched intervention

Both students strictly load the same G weights, including buffers, with a fresh optimizer. The unchanged standalone V2 Tiny has 11,654,748 parameters and [8.24 GMAC at 512 px](lensnet_generations/README.md#tensor-flow-at-512-px). It requires only a preprocessed image at inference.

- **A, CE** uses ordinary five-grade cross-entropy.
- **B, KD** uses `0.5 CE + 0.5 T² KL(q_T || p_T)` with `T = 2`. Compute `q = (P_G + P_D + P_F + P_C) / 4` before applying temperature. The existing [KD loss](../../src/classification/distillation.py) receives FP32 `log(clamp_min(q, tiny))` as detached teacher logits. Its log-softmax yields the log of `q_T` and the student uses `log_softmax(z / T)`. KL uses batch mean reduction.
- **View protocol** transfers the unaugmented teacher view to an augmented view of the same eye. A filename lookup and label check follow shuffling. Both students keep V2 horizontal flips, rotation within 15 degrees, occasional zoom up to 1.05, contrast and brightness jitter. Validation has no augmentation.

| Setting | Both arms |
|---|---|
| Optimizer | AdamW, all layers, weight decay 0.01 |
| Schedule | Epoch 1 at 1e-5, epoch 2 at 2e-5, cosine to 2e-6 at epoch 25 |
| Budget | Up to 25 epochs, 1,329 physical batches and 665 updates per epoch |
| Precision and clipping | BF16 autocast, FP32 loss, global L2 norm capped at 1 after accumulation and short-window correction |
| Batches | 16 physical, 32 effective, final update uses two eyes |
| Randomness | Seed 42, train generator 42 + epoch − 1, three nonpersistent workers |
| Selection | Strict maximum validation macro F1, first tie retained. Separate minimum CE and maximum tuned F2 checkpoints |
| Stopping | Patience 6, improvement greater than 0.001. Record the reference from epoch 1, start counting stale epochs at 8. Earliest stop at 13 |

The original V2 KD run established the 512 px BF16 batch profile. A smaller peak LR and short warmup suit continuation from epoch 72. Both arms use the proposed settings.

## Evaluation and technical checks

The [comparison](../../src/classification/multi_teacher_report.py) uses 4,626 validation eyes from 2,489 patients. It reuses the saved seed-42 OOF references and their thresholds. For students, calibration uses the other four patient folds. The trainer also records the conventional full-validation operating points for checkpoint selection. DR0/1 and DR2/3 ranking uses adjacent logit differences or log probability ratios. The binary score sums grades 1–4. Tuned F2 requires at least 90% specificity on calibration patients. Report achieved specificity alongside recall.

`comparison/report.md` compares the macro-selected checkpoints and the last common epoch with equal optimizer updates. `matched.csv` covers every common epoch. The export includes full metrics, confusion matrices, probabilities, thresholds, paired differences and standalone `kd_student.pt` and `ce_student.pt`. Load the exported `model_state_dict` strictly into the existing V2 Tiny. Paired 95% percentile intervals use 2,000 identical patient resamples with all eyes together. These intervals condition on fixed predictions, thresholds and model selection. Earlier checkpoint selection reused validation. Neither the folds nor the bootstrap establish independent generalization. No test split is used.

**Interpretation plan.** Check KD minus CE macro F1 at both budgets and compare each student with G (0.605486). Inspect DR1 and DR3 recall and F1, boundary ranking, CE and QWK for trade-offs. A gain over G alone can come from additional optimization. An interval spanning zero leaves the direction uncertain.

**Technical run on RTX 4070 Ti SUPER, 16,376 MiB.** The cache took 234 s with peak allocated memory of 1,315 MiB. The smoke restart reused one committed batch and inferred two pending batches. KD resumed from the first epoch, CE ran uninterrupted. Both finished four updates with matching RNG and loader states. First-epoch KD components were CE 1.030086 and temperature-scaled KL 0.159694, yielding 0.594890 total. Final clipped norms were approximately 1.0. Peak allocated memory was 4,115 MiB for KD and 4,113 MiB for CE. Both reserved at most 4,236 MiB in PyTorch. The two standalone exports reproduced their saved validation logits exactly. A second queue invocation skipped all completed work. Tiny bootstrap samples can omit a grade, so the interval table records valid draws per endpoint.

[Technical report only](../../runs/lens-multi-teacher/smoke/comparison/report.md) · [KD history](../../runs/lens-multi-teacher/smoke/v2-kd-seed42/history.csv) · [CE history](../../runs/lens-multi-teacher/smoke/v2-ce-seed42/history.csv) · [CPU regression tests](../../tests/classification/test_multi_teacher.py)
