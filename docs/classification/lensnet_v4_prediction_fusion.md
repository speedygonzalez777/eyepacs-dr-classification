# LensNet V4 and probability fusion

**15 December 2026 · Validation only · Run `20261215T121920Z-a3453eb9`**

Keep V4 Split Frozen as the five-grade reference. It scored **0.61528 macro F1**, against **0.61046** for Split Full, **0.60460** for equal probability averaging and **0.60565** for patient-level out-of-fold (OOF) weight selection. The two classifiers make some different errors. Most of their DR1 and DR3 misses overlap. Global already ranks DR2 against DR3 better than either Split head. Recovering that ranking alone did little for five-grade decisions.

[All metric tables](../../runs/lens-v4/prediction-fusion/20261215T121920Z-a3453eb9/tables.md) · [Machine-readable results](../../runs/lens-v4/prediction-fusion/20261215T121920Z-a3453eb9/metrics.csv) · [Confusion matrices](../../runs/lens-v4/prediction-fusion/20261215T121920Z-a3453eb9/confusion.json) · [Predictions](../../runs/lens-v4/prediction-fusion/20261215T121920Z-a3453eb9/predictions.csv.gz) · [Run configuration](../../runs/lens-v4/prediction-fusion/20261215T121920Z-a3453eb9/config.json)

## Checkpoint identity and scope

| Classifier | Epoch | Run | Source files |
|---|---:|---|---|
| Global · LensNet V2 Tiny KD | 72 | `20261210T221431Z-3a6c6509` | [Weights](../../results/classification/knowledge_distillation/lens_v2_tiny/lens_v2_tiny_5class_kd/20261210T221431Z-3a6c6509/best_macro_f1_model.pt) · [Config](../../results/classification/knowledge_distillation/lens_v2_tiny/lens_v2_tiny_5class_kd/20261210T221431Z-3a6c6509/config.json) · [History](../../results/classification/knowledge_distillation/lens_v2_tiny/lens_v2_tiny_5class_kd/20261210T221431Z-3a6c6509/history.csv) |
| Detail · five-grade MultiTask Scratch | 40 | `20261213T171708Z-3e88747e` | [Weights](../../checkpoints/lens_detail_5class_multitask_1024_scratch/20261213T171708Z-3e88747e/best_macro_f1_model.pt) · [Config](../../checkpoints/lens_detail_5class_multitask_1024_scratch/20261213T171708Z-3e88747e/config.json) · [History](../../checkpoints/lens_detail_5class_multitask_1024_scratch/20261213T171708Z-3e88747e/history.csv) |
| V4 Split Frozen · seed 43 | 5 | `20261212T211625Z-87da7405` | [Weights](../../results/classification/fine_tuning/lens_v4_tiny/lens_v4_tiny_5class_split/20261212T211625Z-87da7405/best_macro_f1_model.pt) · [Config](../../results/classification/fine_tuning/lens_v4_tiny/lens_v4_tiny_5class_split/20261212T211625Z-87da7405/config.json) · [History](../../results/classification/fine_tuning/lens_v4_tiny/lens_v4_tiny_5class_split/20261212T211625Z-87da7405/history.csv) |
| V4 Split Full · seed 42 | 10 | `20261214T231517Z-67c2ea69` | [Weights](../../results/classification/fine_tuning/lens_v4_tiny/lens_v4_tiny_5class_image_split_full/20261214T231517Z-67c2ea69/best_macro_f1_model.pt) · [Config](../../results/classification/fine_tuning/lens_v4_tiny/lens_v4_tiny_5class_image_split_full/20261214T231517Z-67c2ea69/config.json) · [History](../../results/classification/fine_tuning/lens_v4_tiny/lens_v4_tiny_5class_image_split_full/20261214T231517Z-67c2ea69/history.csv) |

Each row uses the entire checkpoint selected by validation macro F1. Frozen is the highest-scoring original Split across the three completed [frozen-feature runs](../../runs/lens-v4/series/20261212T211556Z-82f89510/summary.csv) without KD23. Seeds 42, 43 and 44 reached 0.61474, 0.61528 and 0.61298. This selection favors Frozen relative to a single run. The earlier fixed-epoch, three-seed study answers a different question.

Full stopped at epoch 25. Its best checkpoint came at the end of partial unfreezing. After both encoders opened at epoch 11, the best macro F1 was 0.60893 at epoch 12. It fell to 0.60083 at epoch 25. Validation CE rose from 0.5310 at epoch 10 to 0.5483 at epoch 25. [Schedule](lensnet_v4_images.md#full-split-training) · [Full history](../../results/classification/fine_tuning/lens_v4_tiny/lens_v4_tiny_5class_image_split_full/20261214T231517Z-67c2ea69/history.csv)

All inference used the same 4,626 eyes from 2,489 patients on `clean_dataset` validation. The development loader verifies labels and patient assignments against the reference manifest. Image IDs are unique, and the development partitions are patient-disjoint. Input order, labels and split SHA-256 were checked. No test evaluation, model fitting, weight updates or architecture changes took place.

- Global used the original five-way head on RGB CLAHE 512. Detail used the independent epoch-40 classifier with EyePACS BatchNorm buffers, learned pooling and five-way head on RGB CLAHE 1024 with its field-of-view mask. Both views use ImageNet normalization without augmentation.
- Full used the native paired loader. Frozen reused the original validation embeddings (192 Global and 256 Detail features) after checking shard hashes against its checkpoint. Its Detail source is the [earlier epoch-15 specialist](lensnet_v4_boundary.md). Full started from the [epoch-35 AP01 export](lens_detail_joint_scratch.md#preserved-five-grade-multitask-classifier-and-encoder). Neither is a controlled comparison with the epoch-40 classifier on identical encoder weights.
- The RTX 4070 Ti SUPER replay used CUDA BF16 image inference and native head precision. Batches were 16 Global, 8 Detail and Full, and 256 for the FP32 Frozen head. All five replayed matrices, including the extra Detail 35 control, matched history cell for cell. Both Detail logit arrays matched the stored outputs exactly. The largest absolute deviation in shared historical metrics was below 0.000001, in Global binary PR-AUC. [Replay checks](../../runs/lens-v4/prediction-fusion/20261215T121920Z-a3453eb9/replay_checks.csv) · [Source hashes and history rows](../../runs/lens-v4/prediction-fusion/20261215T121920Z-a3453eb9/sources.json)

## Five-grade performance and adjacent grades

| Model | Macro F1 | Accuracy | QWK | DR1 F1 | DR3 F1 | AP01 | AUC01 | AP23 | AUC23 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Global | 0.60549 | 0.84890 | 0.80747 | 0.32489 | 0.43902 | 0.46482 | 0.82270 | 0.56027 | 0.85243 |
| Detail | 0.58359 | 0.83463 | 0.79833 | 0.33700 | 0.45370 | 0.48312 | 0.82177 | 0.54820 | 0.84431 |
| Frozen | **0.61528** | 0.84674 | 0.80765 | **0.36773** | **0.46491** | **0.50998** | 0.83882 | 0.47246 | 0.79709 |
| Full | 0.61046 | 0.83960 | 0.81138 | 0.34872 | 0.45106 | 0.49865 | 0.82108 | 0.47855 | 0.80168 |
| 50/50 | 0.60460 | 0.85106 | 0.81654 | 0.32645 | 0.44762 | 0.49949 | 0.83914 | **0.56719** | 0.85830 |
| OOF | 0.60565 | 0.85149 | 0.81252 | 0.34096 | 0.43478 | 0.49461 | 0.83884 | 0.56235 | 0.85808 |

The primary endpoint is the unweighted mean of five argmax F1 values. QWK uses quadratic penalties over DR0–DR4. Each pair uses only its two true grades and the higher-minus-lower logit margin, equivalent to log probability odds. AP means average precision. The [appendix](../../runs/lens-v4/prediction-fusion/20261215T121920Z-a3453eb9/tables.md) gives class precision, recall and F1 for every variant. Rows in the matrices are true grades.

![Six confusion matrices in counts with row-normalized shading](../../runs/lens-v4/prediction-fusion/20261215T121920Z-a3453eb9/matrices.png)

## Which errors can a selector recover?

| True grade | Eyes | Both right | Global only | Detail only | Both wrong | Oracle accuracy |
|---|---:|---:|---:|---:|---:|---:|
| DR0 | 3,381 | 3,168 | 107 | 40 | 66 | 98.05% |
| DR1 | 320 | 51 | 26 | 41 | 202 | 36.88% |
| DR2 | 730 | 413 | 76 | 55 | 186 | 74.52% |
| DR3 | 118 | 40 | 5 | 9 | 64 | 45.76% |
| DR4 | 77 | 34 | 7 | 10 | 26 | 66.23% |
| **All** | **4,626** | **3,706** | **221** | **155** | **544** | **88.24%** |

An oracle picking one of the two top predictions with access to the true label gets 4,082 correct, 155 more than Global (+3.35 percentage points). It bounds this particular selector. A probability mix can pick a third grade, as the 50/50 mix did correctly on four shared misses. Of the 544 shared misses, 468 received the same wrong grade. The remaining 76 plus 376 one-sided successes account for 452 disagreements (9.77%).

![Correctness overlap by grade](../../runs/lens-v4/prediction-fusion/20261215T121920Z-a3453eb9/agreement.png)

The leading ordered disagreements (Global, Detail) were (0, 2) on 119 eyes, (0, 1) on 79, (2, 0) on 56 and (2, 1) on 52. In the first group, Global was correct on 66 true DR0 eyes and Detail on 36 true DR2 eyes. [All pairs](../../runs/lens-v4/prediction-fusion/20261215T121920Z-a3453eb9/prediction_pairs.csv) · [Disagreements by true grade](../../runs/lens-v4/prediction-fusion/20261215T121920Z-a3453eb9/disagreements_by_grade.csv)

- **DR0 and DR1.** Across all eyes the two classifiers disagreed directly between these grades 105 times. Detail corrected 25 Global DR1→0 errors but changed 38 correct Global DR0 decisions to DR1. In total Global made 193 DR1→0 and 38 DR0→1 errors, Detail 168 and 71, Frozen 165 and 54, Full 169 and 78, 50/50 186 and 43, and OOF 189 and 42. Frozen gives the strongest DR1 F1 here.
- **DR2 and DR3.** In 25 cases Global predicted 2 and Detail predicted 3. Nine were true DR3 and 13 were true DR2. The reverse occurred seven times. Total DR2→3 / DR3→2 counts were 32 / 68 for Global, 38 / 56 for Detail, 44 / 56 for Frozen, 49 / 52 for Full, 33 / 65 for 50/50 and 34 / 68 for OOF. OOF ranked the pair well but still found only 45 of 118 DR3 eyes by argmax, versus 53 for each V4.
- **Beyond DR1.** Detail alone got 74 true DR2–4 eyes right, compared with 88 exclusively correct for Global. Across all grades, 50/50 corrected 84 Global errors and lost 74 correct Global decisions. OOF corrected 47 and lost 35, with a net gain of one correct eye across DR2–4. This is limited but real prediction diversity.

## Weight selection

For each of 21 weights from 0 to 1 in steps of 0.05, compute `P = α P_global + (1 − α) P_detail` after separate softmax operations. No calibration or label-based routing was used. Endpoints reuse native logits to preserve ties. The fixed 50/50 comparison requires no selection.

![Validation metrics by Global weight](../../runs/lens-v4/prediction-fusion/20261215T121920Z-a3453eb9/alpha.png)

**Exploratory sweep.** Macro F1 rose from 0.58359 at zero to 0.60460 at 0.50 and 0.61501 at 0.70. Its full-validation maximum of 0.61553 at 0.85 exceeds Frozen by only 0.00025. The same labels selected and scored that weight. It provides no independent evidence of superiority. The rankings favor different weights. Equal averaging gives higher AP01 and AP23 than 0.85.

**Patient-level selection.** StratifiedGroupKFold with shuffle and seed 42 kept both eyes together. Select the weight by macro F1 on four pooled folds, breaking ties by proximity to 0.50 and then lower alpha. Apply it once to the remaining fold and restore original image order. Each patient contributes to exactly one held-out fold.

| Fold | Patients | Eyes | Global weight | Four-fold F1 | Held-out F1 |
|---|---:|---:|---:|---:|---:|
| 1 | 498 | 925 | 0.85 | 0.60927 | 0.63720 |
| 2 | 499 | 926 | 0.70 | 0.61510 | 0.61235 |
| 3 | 497 | 925 | 0.70 | 0.62206 | 0.58596 |
| 4 | 498 | 925 | 0.85 | 0.61561 | 0.61423 |
| 5 | 497 | 925 | 0.55 | 0.61915 | 0.56903 |

Pooled OOF macro F1 was **0.60565**. The five individual scores averaged 0.60375 (sample SD 0.02657). As a sensitivity check, 30 five-fold partitions including the primary split (seeds 42–71) averaged 0.60974 and ranged from 0.59822 to 0.61409. None exceeded Frozen, and 19 exceeded Full. These partitions reuse the same patients and are dependent. Only the choice of alpha is cross-fitted. Earlier checkpoint selection still used these validation labels. [Folds](../../runs/lens-v4/prediction-fusion/20261215T121920Z-a3453eb9/folds.csv) · [Selection curves](../../runs/lens-v4/prediction-fusion/20261215T121920Z-a3453eb9/fold_search.csv) · [Split sensitivity](../../runs/lens-v4/prediction-fusion/20261215T121920Z-a3453eb9/split_sensitivity.csv)

## Operating points

| Model | DR1 recall at 90% | At 95% | Any-DR ROC-AUC | PR-AUC | F1 at 0.5 | Tuned F2 | F2 threshold |
|---|---:|---:|---:|---:|---:|---:|---:|
| Global | 0.58438 | 0.50000 | 0.92007 | 0.87773 | 0.80035 | 0.79908 | 0.239998 |
| Detail | 0.59375 | 0.51875 | 0.91538 | 0.87282 | 0.79502 | 0.80304 | 0.305440 |
| Frozen | 0.63750 | 0.55313 | 0.92585 | 0.88515 | 0.80853 | 0.82653 | 0.211639 |
| Full | 0.59063 | 0.48750 | 0.91831 | 0.87396 | 0.80051 | 0.80490 | 0.182625 |
| 50/50 | 0.62500 | 0.55313 | 0.92762 | 0.88849 | 0.81245 | 0.81878 | 0.269983 |
| OOF | 0.62500 | 0.54375 | 0.92708 | 0.88722 | 0.80749 | 0.81615 | 0.250567 |

The DR1 recall columns use a strict cutoff on the DR1–DR0 margin at minimum DR0 specificity, with tied negatives excluded. Binary detection sums DR1–DR4 probabilities, uses average precision for PR-AUC and predicts positive at ≥0.5. Tuned F2 maximizes F2 at specificity ≥0.90. Thresholds use the evaluated validation rows, including the pooled OOF row, as in the repository evaluator. These are retrospective operating points. Achieved specificities, thresholds and confusion counts are in [metrics.csv](../../runs/lens-v4/prediction-fusion/20261215T121920Z-a3453eb9/metrics.csv).

## What the outputs reveal about the hierarchy

Paired 95% percentile intervals use 2,000 patient bootstrap samples with seed 42. They condition on the saved predictions, checkpoint choices and fold assignments. They exclude training variation and reselection uncertainty. All extra contrasts are exploratory.

| Difference | Estimate | 95% interval |
|---|---:|---:|
| OOF − Global, macro F1 | +0.00016 | −0.01413 to +0.01511 |
| OOF − Frozen, macro F1 | −0.00963 | −0.03269 to +0.01160 |
| OOF − Full, macro F1 | −0.00482 | −0.03051 to +0.01960 |
| 50/50 − Global, AP01 | +0.03466 | +0.01459 to +0.05452 |
| 50/50 − Global, AP23 | +0.00691 | −0.01620 to +0.03082 |
| Global − Frozen, AP23 | +0.08781 | +0.04663 to +0.12619 |
| Global − Full, AP23 | +0.08172 | +0.04558 to +0.11133 |

[All paired differences](../../runs/lens-v4/prediction-fusion/20261215T121920Z-a3453eb9/paired_deltas.csv)

The following controls operate entirely on saved probability arrays. A pair substitution preserves the base model's sum for that pair and distributes it using the donor's conditional probabilities. All other grades keep their original mass.

1. **Effect of Detail beyond the early pair.** Giving Global only the 50/50 conditional DR0–DR1 distribution (`only_01`) yielded 0.60928 macro F1. Changing only DR2–DR3 (`only_23`) yielded 0.60606. Retaining Global's conditional DR0–DR1 while averaging everything else (`outside_01`) yielded 0.60454 and QWK 0.81791. Detail contributes individual corrections at higher grades, with weak evidence of a separate AP23 gain over Global.
2. **Ranking versus decisions.** In Frozen, replacing just the conditional DR2–DR3 scores with Global or 50/50 increased AP23 from 0.47246 to 0.56027 or 0.56719. Macro F1 moved from 0.61528 to 0.60986 or 0.61384. In Full the same changes moved macro F1 from 0.61046 to 0.60876 or 0.60814. The rows use suffixes `_global23` and `_equal23`. The ranking gain follows directly from substitution. The important observation is that decisions did not improve at the original group masses.
3. **Checkpoint choice.** Repeating 50/50 with the archived Detail epoch 35 (`equal35`) gave 0.58932 macro F1, AP01 0.50071 and AP23 0.56891. The corresponding standalone `detail35` scored 0.56437 macro F1. Epoch 40 helps five-grade averaging. The +0.01528 difference for equal averaging has a paired interval of −0.00164 to +0.03488.

## Recommendation

Keep the Frozen checkpoint as the reference and pause further joint fine-tuning of the current Split design. The output comparison identifies useful DR2–DR3 information that Split fails to preserve, alongside substantial shared DR1 and DR3 errors. Neither finding identifies the encoder ceiling. The classifiers differ in readouts, training objectives, source epochs and local encoders.

The next useful comparison would hold the same Global 72 and Detail 40 representations fixed, retain their native five-grade predictions and compare a flat readout against Split and a calibrated correction to the group masses and conditional scores. Fit any new calibration or readout on patient-disjoint development data outside the scoring fold. Prespecify macro F1, check DR1 and DR3 F1 and AP01, and repeat across matched seeds. Require a reproducible advantage over Frozen on data excluded from selection before investing in more V4 training. If shared misses persist, prioritize review of those images and the features needed to separate their grades. Defer multi-teacher distillation until a teacher combination demonstrates a repeatable advantage on the target endpoint. No new student was evaluated.

## Reproduction

From the repository root, run the following modules in the project environment. The first command requires local weights, prepared images and validation embedding shards. It creates a new run directory. Supply its printed path to the remaining commands. To reuse this replay, set `$run` to `runs/lens-v4/prediction-fusion/20261215T121920Z-a3453eb9` and run only the last two commands.

```powershell
.\.venv\Scripts\python.exe -B -m src.classification.replay_lens_fusion
.\.venv\Scripts\python.exe -B -m src.classification.compare_lens_fusion $run
.\.venv\Scripts\python.exe -B -m src.classification.plot_lens_fusion $run
```

[Replay](../../src/classification/replay_lens_fusion.py) · [Statistics](../../src/classification/compare_lens_fusion.py) · [Plots and tables](../../src/classification/plot_lens_fusion.py). Per-image outputs and model weights are local. The five raw score arrays follow [roster order](../../runs/lens-v4/prediction-fusion/20261215T121920Z-a3453eb9/roster.csv). The compressed prediction table contains image and patient identifiers, labels, folds, selected weights, correctness categories and five probabilities plus argmax for every variant.
