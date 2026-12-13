# Detail 1024 on EyePACS with auxiliary DDR localization

This experiment tests whether supervision for MA, HE, EX, and SE localization improves DR0–DR1 discrimination when every encoder update includes EyePACS classification. [DDR pretraining](lens_detail_lesions.md) improved localization at the expense of DR0–DR1 separation. [Re-pooling](lens_detail_repool.md) and the [spatial readout](lens_detail_spatial.md) provided insufficient evidence to replace the original encoder. The localization heads are used only during training.

## Run instructions

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "F:\ZPB\eyepacs-dr-classification\scripts\run_detail_joint.ps1"
```

The script uses the local `.venv`, checks the data, archived predictions, and initialization, then runs Classification and MultiTask in order and compares them. It requires the project files, a CUDA GPU with BF16 support, and access to EyePACS and DDR caches. An error stops the queue. Repeating the command resumes from the last committed epoch and skips completed epochs. A lock prevents concurrent execution of the same queue. The pair ID is written to `runs/lens_detail_joint/queues/paired-seed42/pair.txt`. Use `-QueueName` for a separate queue, `-CheckOnly` for input validation, and `-Smoke` for a short run in separate directories.

## Experimental controls

- Both variants start from the epoch-15 `lens_detail_dr01_finetune_1024` encoder and the epoch-20 five-class `PoolClassifier` from `lens_detail_5class_repool_detail/20261213T011633Z-511d2c40`. The head uses `DetailPooling`, dropout 0.2, and a 256 → 5 linear projection. The script verifies hashes of the files, split, and complete initial classifier state.
- EyePACS `clean_dataset` has 21,250 training and 4,626 validation images in the existing patient-disjoint split. Inputs use CLAHE at 1024 px, a field-of-view mask, `DETAIL_1024_AUGMENTATION`, and 16 windows of 288 × 288 pixels. Seed 42. Image order and augmentation depend on epoch and index. DDR sampling is independent of classifier dropout.
- Detail Classification trains exclusively on EyePACS with `CE5 + 0.5 CE01 + 0.25 CE23` from the same five logits. Pair losses use only the corresponding examples. Denominators span the full accumulation window, including the final partial batch.
- Detail MultiTask adds 32 DDR patches of 288 × 288 pixels per step, with an expected even split between native scale and 1024 px. The cache contains 382 training and 146 validation images. The existing sampler targets MA for 30% of patches and HE, EX, and SE for 12% each. The remaining 34% are sampled randomly. Validation uses 16 windows per image. Unknown annotations are masked. Max pooling masks to a stride-4 grid preserves small lesions.
- Only `lateral` and `spatial` are loaded from epoch 24 of `lens_detail_lesions_ddr/20261213T003248Z-fe652c46`. Masked focal loss updates these layers and the shared spatial encoder. The patch projection, pooler, and classifier receive gradients only from EyePACS. The classifier uses no lesion-presence objective or extra inputs.

## Gradient budget and overfitting controls

Each MultiTask step uses two separate backward passes and one AdamW update. For the classification gradient `c` and localization gradient `d`, measure L2 norms across all shared parameters and separately for the stem and each encoder stage. Pass `c + λd` to the optimizer. Before clipping, apply the following rule.

```text
λ = min(0.20 ‖c‖ / ‖d‖, min_i 0.30 ‖c_i‖ / ‖d_i‖)
```

Clamp denominators to a minimum of 1e-12. A zero task-wide gradient yields zero DDR contribution. Localization-only layers receive their unscaled gradients. The caps apply to pre-AdamW gradient norms. Parameter updates after optimizer adaptation can have different proportions. The classifier plus encoder and the DDR heads are clipped separately at norm 1.

Following the deterioration in V4 generalization, fine-tuning is limited to **8 epochs** in both variants, with full EyePACS supervision from the first step. The fixed length gives each variant 665 steps per epoch, 5,320 steps total, and 170,000 image presentations. Train all encoder layers and BatchNorm affine parameters while freezing BatchNorm running statistics. Apply weight decay 0.02 to weights with more than one dimension. The objective has no penalty for departure from prior embeddings.

| Group | Peak learning rate |
|---|---:|
| Stem and stages 1–2 | 1.5e-6 |
| Stages 3–5 | 4e-6 |
| Patch projection | 7e-6 |
| Pooling | 1.2e-5 |
| Classifier | 3e-5 |
| DDR localization | 1e-4 |

Learning rate is 40% of peak in epoch 1, 100% in epoch 2, then follows cosine decay to 10%. Select the highest EyePACS validation AP for DR0–DR1, breaking ties in favor of the earlier epoch. Additional macro F1 and CE checkpoints are retained for reporting.

## Results and interpretation

- The `results/classification/fine_tuning/lens_detail/lens_detail_5class_{classification,multitask}_1024/<pair>/` directories contain the configuration, `history.csv`, checkpoints, `validation_predictions.csv`, and the `detail_classifier.pt` export. The export and best checkpoints contain only the classification branch. For resuming, `last_checkpoint.pt` additionally stores the DDR heads, optimizer and RNG states, and history. Load the classifier via `src.classification.train_detail_joint.load_classifier`.
- History includes classification losses with both pair CE terms (`train_classification_loss` and `val_classification_loss`), separate five-class CE, classwise metrics, and metrics for both grade pairs. Validation averages over the entire split. Training aggregates losses across accumulation windows. MultiTask also logs training and validation localization losses, localization AP by lesion type, gradient norms and cosine similarity, DDR weight, and norm ratios. The console uses the standard five-class report.
- `runs/lens_detail_joint/comparison/<pair>/metrics.csv` contains point estimates. `comparison.json` also stores differences, 95% intervals from 2,000 paired patient bootstrap samples, selected epochs, training budgets, and export hashes. Both eyes remain together in each draw. AP and recall use logit differences on the relevant grade pairs. DR1 F1 and macro F1 use five-class argmax.

| Reference | AP 01 | F1 DR1 | R@90% | R@95% | AP 23 | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| `original_binary`, original Detail epoch 15 | 0.5190 | — | 0.6313 | 0.5438 | — | — |
| `original_linear`, archived original Detail readout | 0.5180 | 0.3121 | 0.6344 | 0.5656 | 0.5206 | 0.5245 |

The `initial` row reproduces both new classifiers before the first update, evaluated on validation images in BF16. Archived readouts use saved predictions without fitting new classifiers. The `ap01_exceeds_all_references_and_control` field checks whether MultiTask AP01 exceeds the three references and Classification by point estimate. That flag alone does not establish significance. Review intervals for the differences and any trade-offs in F1, recall, and AP23 before making a decision. Epoch selection, repeated use of validation, and the single seed limit conclusions about generalization. The EyePACS test set is outside this protocol.

## Checks before full training

The [benchmark](../../runs/lens_detail_joint/benchmark.json) used an RTX 4070 Ti SUPER 16 GB in BF16, with 3 warmup steps and 10 measured updates per configuration. Throughput counts EyePACS images only. MultiTask timing includes DDR. Memory values are PyTorch allocator peaks.

| Variant | Batch × accumulation | Images/s | ms/step | Allocated GiB | Reserved GiB |
|---|---:|---:|---:|---:|---:|
| Classification | 8 × 4 | 84.64 | 378.1 | 5.15 | 5.92 |
| MultiTask | 8 × 4 | 79.08 | 404.7 | 5.15 | 5.94 |
| Classification | 16 × 2 | 84.02 | 380.9 | 10.22 | 11.73 |
| MultiTask | 16 × 2 | 77.70 | 411.8 | 10.22 | 11.73 |

**8 × 4** was selected. Across 13 MultiTask steps, median classification and localization gradient norms were 7.94 and 4.08, and median λ was 0.414. λ ranged from 0.107 to 0.574. The DDR gradient norm averaged 18.0% of the classification gradient norm, with a 20.0% maximum overall and 30.0% maximum at an individual stage.

Four unit tests cover accumulation, gradient conflict and caps, weight sharing, and comparison with the binary classifier. Short run `20261213T145728Z-b04ce41e` with 40 training and 40 validation images checked both variants, the final partial window, resume after the first epoch, and checkpoint selection. Reloaded export logits matched the saved logits bit for bit. This smoke run does not estimate model performance.
