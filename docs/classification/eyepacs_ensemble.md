# EyePACS five-grade ensembles

**15 December 2026 · Run `20261215T141736Z-33e58a27` · Validation only**

The two-model logistic stack of **V4 Split Frozen and ConvNeXt-Tiny** reached 0.62957 macro F1 on the primary out-of-fold (OOF) predictions, up 0.01429 over Frozen. It improved both DR1 and DR3 F1. Adding Global gave the highest ten-partition mean, 0.62993 versus 0.62882 for the pair. That small difference provides little reason to require a third classifier output.

Carry the pair forward as the simplest candidate for independent confirmation. The 95% paired interval for its macro F1 difference spans −0.00786 to +0.03780. The observed benefit persisted across partitions of the same patients. Its size on new patients remains uncertain. Retain the equal four-model mean as a separate probability reference for future distillation.

[Metrics for all 53 rows](../../runs/lens-ensemble/20261215T141736Z-33e58a27/metrics.csv) · [Predictions](../../runs/lens-ensemble/20261215T141736Z-33e58a27/predictions_oof.csv.gz) · [Fold weights and thresholds](../../runs/lens-ensemble/20261215T141736Z-33e58a27/weights_thresholds.csv) · [Paired intervals](../../runs/lens-ensemble/20261215T141736Z-33e58a27/paired_deltas.csv) · [Confusion matrices](../../runs/lens-ensemble/20261215T141736Z-33e58a27/confusion.json)

## Models and provenance

| Code | Model and input | Epoch | Run | Source |
|---|---|---:|---|---|
| G | LensNet V2 Tiny KD, CLAHE 512 | 72 | `20261210T221431Z-3a6c6509` | [Config](../../results/classification/knowledge_distillation/lens_v2_tiny/lens_v2_tiny_5class_kd/20261210T221431Z-3a6c6509/config.json) · [History](../../results/classification/knowledge_distillation/lens_v2_tiny/lens_v2_tiny_5class_kd/20261210T221431Z-3a6c6509/history.csv) · [Checkpoint](../../results/classification/knowledge_distillation/lens_v2_tiny/lens_v2_tiny_5class_kd/20261210T221431Z-3a6c6509/best_macro_f1_model.pt) |
| D | Independent Detail MultiTask Scratch, CLAHE 1024 with FOV mask | 40 | `20261213T171708Z-3e88747e` | [Config](../../checkpoints/lens_detail_5class_multitask_1024_scratch/20261213T171708Z-3e88747e/config.json) · [History](../../checkpoints/lens_detail_5class_multitask_1024_scratch/20261213T171708Z-3e88747e/history.csv) · [Checkpoint](../../checkpoints/lens_detail_5class_multitask_1024_scratch/20261213T171708Z-3e88747e/best_macro_f1_model.pt) |
| F | V4 Split Frozen, CLAHE 512 and masked 1024 | 5 | `20261212T211625Z-87da7405` | [Config](../../results/classification/fine_tuning/lens_v4_tiny/lens_v4_tiny_5class_split/20261212T211625Z-87da7405/config.json) · [History](../../results/classification/fine_tuning/lens_v4_tiny/lens_v4_tiny_5class_split/20261212T211625Z-87da7405/history.csv) · [Checkpoint](../../results/classification/fine_tuning/lens_v4_tiny/lens_v4_tiny_5class_split/20261212T211625Z-87da7405/best_macro_f1_model.pt) |
| C | ConvNeXt-Tiny, CLAHE 512 | 4 | `20261204T175843Z-2f30a63e` | [Config](../../results/classification/transfer_learning/convnext_tiny/convnext_tiny_5class/20261204T175843Z-2f30a63e/config.json) · [History](../../results/classification/transfer_learning/convnext_tiny/convnext_tiny_5class/20261204T175843Z-2f30a63e/history.csv) · [Checkpoint](../../results/classification/transfer_learning/convnext_tiny/convnext_tiny_5class/20261204T175843Z-2f30a63e/best_model.pt) |

The [prior replay](lensnet_v4_prediction_fusion.md) supplied the complete five-class logits for G, D and F from `20261215T121920Z-a3453eb9`. All three checkpoints were selected by validation macro F1. Frozen used seed 43, the best of three completed Split runs. It shares the V2 KD Global encoder and uses an earlier local specialist, distinct from D.

We checked the SHA-256 digests of the split and cached logits. Every image ID, patient ID, grade and binary label matched the development manifest and the previous roster in order. All five probabilities and argmax predictions agreed with the previous export. The cohort has 4,626 eyes from 2,489 patients, with 3,381 / 320 / 730 / 118 / 77 eyes in DR0 through DR4. No test cases were used. No existing model or encoder was trained or changed.

Of six saved Tiny five-grade files, two matched the full `clean_dataset` manifest and checkpoint metadata. Their source runs used binary validation BCE to save checkpoints. Among those actual saved files, CLAHE had higher historical validation macro F1 (0.58581 versus 0.58398 for crop only). We used the original preprocessed 512 RGB images, ImageNet normalization, no augmentation, strict weight loading, CUDA BF16, batch 15 and the archived cuDNN benchmark setting. Replay on the RTX 4070 Ti SUPER gave 0.58568, one fewer correct prediction in aggregate than the archive. A first check with benchmarking off gave the same macro F1 discrepancy. Its precise cause is unresolved. The experiment uses the fresh predictions throughout. [Candidate audit, hashes and replay differences](../../runs/lens-ensemble/20261215T141736Z-33e58a27/inputs.json) · [Aligned roster](../../runs/lens-ensemble/20261215T141736Z-33e58a27/roster.csv)

## Primary comparison

There are six pairs, four triples and one four-model combination. Each has four methods. The four single classifiers and five diagnostic rows bring the total to 53. The heatmap uses the same primary partition throughout. Bold marks the best member of each method.

![Primary macro F1 across the 44 models](../../runs/lens-ensemble/20261215T141736Z-33e58a27/combinations.png)

| Model | Macro F1 | Accuracy | QWK | DR1 F1 | DR3 F1 | AP01 | AP23 |
|---|---:|---:|---:|---:|---:|---:|---:|
| G | 0.60549 | 0.84890 | 0.80747 | 0.32489 | 0.43902 | 0.46482 | 0.56027 |
| D | 0.58359 | 0.83463 | 0.79833 | 0.33700 | 0.45370 | 0.48312 | 0.54820 |
| F | 0.61528 | 0.84674 | 0.80765 | 0.36773 | 0.46491 | 0.50998 | 0.47246 |
| C | 0.58568 | 0.85344 | 0.80899 | 0.27252 | 0.40909 | 0.47333 | 0.58147 |
| soft_GDF | 0.62051 | 0.85365 | 0.82050 | 0.35152 | 0.45794 | 0.52259 | 0.55909 |
| weighted_GDF | 0.62466 | 0.85149 | 0.82004 | 0.35156 | 0.46575 | 0.52315 | 0.55032 |
| lr_FC | 0.62957 | 0.84630 | 0.83355 | 0.39103 | 0.48221 | 0.52427 | 0.55128 |
| lr_GDC | 0.62925 | 0.84587 | 0.82985 | 0.39867 | 0.48669 | 0.51413 | 0.56642 |
| lr_GFC | 0.62900 | 0.84695 | 0.83428 | 0.39542 | 0.48031 | 0.52752 | 0.56080 |
| mlp_GDC | 0.62897 | 0.84198 | 0.83694 | 0.40244 | 0.49640 | 0.49598 | 0.52918 |
| lr_GDFC | 0.62397 | 0.84328 | 0.83230 | 0.39241 | 0.46154 | 0.52349 | 0.54839 |
| nested | 0.62634 | 0.84544 | 0.83612 | 0.39807 | 0.47510 | 0.52472 | 0.55090 |
| nested_lens | 0.60783 | 0.83895 | 0.82031 | 0.37767 | 0.46032 | 0.52528 | 0.51342 |

The best equal and weighted votes both used GDF. For weighted GDF, four primary folds selected 0.15 / 0.35 / 0.50 and one selected 0.30 / 0.35 / 0.35 in that order. Across partitions its mean fell slightly below the equal mean. Logistic regression and the MLP each beat equal voting on 10 of 11 matched subsets in the primary partition. The best logistic row gained 0.00906 over the best equal vote (95% interval −0.01586 to +0.03490).

The stacking arms include an inner-selected class frequency correction. This matters when attributing gains. Equal FC alone gave 0.60933. The same probabilities adjusted only by class frequencies (`prior_soft_FC`) reached 0.62844 on the primary split and 0.62644 on average. Logistic FC gained only 0.00113 over this control (−0.01822 to +0.02154). Much of the gain over plain averaging can come from changing the class decision rule.

## Stability and selection

| Model | Mean | SD | Min | Max | Wins vs F | Mean DR1 F1 | Mean DR3 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| G | 0.60549 | 0.00000 | 0.60549 | 0.60549 | 0 | 0.32489 | 0.43902 |
| D | 0.58359 | 0.00000 | 0.58359 | 0.58359 | 0 | 0.33700 | 0.45370 |
| F | 0.61528 | 0.00000 | 0.61528 | 0.61528 | 0 | 0.36773 | 0.46491 |
| C | 0.58568 | 0.00000 | 0.58568 | 0.58568 | 0 | 0.27252 | 0.40909 |
| soft_GDF | 0.62051 | 0.00000 | 0.62051 | 0.62051 | 10 | 0.35152 | 0.45794 |
| weighted_GDF | 0.62032 | 0.00241 | 0.61684 | 0.62466 | 10 | 0.35630 | 0.45681 |
| lr_FC | 0.62882 | 0.00603 | 0.62094 | 0.63917 | 10 | 0.39425 | 0.47676 |
| lr_GDC | 0.62652 | 0.00531 | 0.61804 | 0.63400 | 10 | 0.39394 | 0.49027 |
| lr_GFC | 0.62993 | 0.00693 | 0.62201 | 0.64238 | 10 | 0.39767 | 0.48116 |
| mlp_GDC | 0.62496 | 0.00564 | 0.61485 | 0.63349 | 9 | 0.39444 | 0.48716 |
| lr_GDFC | 0.62806 | 0.00512 | 0.61878 | 0.63381 | 10 | 0.39313 | 0.49003 |
| nested | 0.62323 | 0.00776 | 0.61290 | 0.63569 | 9 | 0.39344 | 0.48440 |
| nested_lens | 0.61487 | 0.00536 | 0.60783 | 0.62329 | 4 | 0.38626 | 0.47155 |

![Partition means and bootstrap intervals](../../runs/lens-ensemble/20261215T141736Z-33e58a27/stability.png)

The leading rows above were identified after inspecting many OOF results. To estimate the effect of selection itself, `nested` chooses both method and subset from all 44 candidates inside each outer fitting partition. The primary choices were logistic GFC, logistic GDFC, logistic FC, MLP GDC and logistic GDFC. The resulting 0.62634 is a better estimate of the selection procedure than the maximum over the table. The corresponding change against F was +0.01106 (−0.01268 to +0.03464).

The ten partitions reuse the same patients. They measure sensitivity to fold assignments. For fixed votes and single models the five-grade predictions are invariant, so repeated wins are redundant. All base checkpoints were selected using the same validation cohort. **The evaluation is conditional on those choices and cannot establish independent generalization.** Bootstrap intervals condition on the primary OOF predictions, with no refitting, reselection or multiplicity adjustment. None of the 44 primary comparisons with F had a positive lower bound for macro F1.

## DR1 and DR3

![Precision, recall and F1 for the two difficult grades](../../runs/lens-ensemble/20261215T141736Z-33e58a27/tradeoff.png)

Compared with F, logistic FC correctly classified 122 instead of 98 DR1 eyes and 61 instead of 53 DR3 eyes. DR1 recall rose from 0.30625 to 0.38125 and precision fell from 0.46009 to 0.40132. DR3 recall rose from 0.44915 to 0.51695 and precision fell from 0.48182 to 0.45185. Correct counts changed by −30, +24, −10, +8 and +6 across DR0 to DR4. This amounts to two fewer correct classifications overall. The largest increase in a single off-diagonal cell was DR0→1, from 54 to 105.

| Logistic FC minus Frozen | Difference | Paired 95% interval |
|---|---:|---:|
| Macro F1 | +0.01429 | −0.00786 to +0.03780 |
| DR1 F1 | +0.02330 | −0.01471 to +0.06053 |
| DR3 F1 | +0.01730 | −0.04897 to +0.08935 |
| QWK | +0.02590 | +0.01698 to +0.03559 |
| AP01 | +0.01429 | −0.00994 to +0.04045 |
| AP23 | +0.07882 | +0.02050 to +0.13410 |

The pair beat F on DR1 F1 in all ten partitions and DR3 F1 in eight. MLP GDC improved both in all ten, producing 132 correct DR1 and 69 correct DR3 classifications in the primary run. Its lower precision and 0.84198 accuracy make it a useful alternative for studying the trade-off. The evidence for improvements in QWK and AP23 is stronger than for macro F1.

## Error dependence and ConvNeXt

Pearson correlation of two binary argmax error indicators is the phi coefficient. For each grade-specific column we restrict to that true grade. A large value indicates co-occurring errors.

| Pair | Overall | DR1 | DR3 | Both wrong | Disagreements |
|---|---:|---:|---:|---:|---:|
| GD | 0.6960 | 0.4662 | 0.7547 | 544 | 452 |
| GF | 0.8576 | 0.6886 | 0.7993 | 619 | 228 |
| GC | 0.7928 | 0.6184 | 0.7681 | 567 | 295 |
| DF | 0.6812 | 0.5516 | 0.6912 | 539 | 470 |
| DC | 0.6661 | 0.5348 | 0.5248 | 517 | 481 |
| FC | 0.7263 | 0.5408 | 0.6228 | 532 | 390 |

GF had the strongest error dependence, consistent with the shared Global encoder. ConvNeXt alone got 60 eyes right that all three Lens classifiers missed. These included 20 DR0, one DR1, 38 DR2 and one DR3. Its value for difficult classes largely comes from the full scores. Its standalone AP23 of 0.58147 exceeded Frozen's 0.47246.

Applying the same logistic procedure to F alone (`control_F`) gave 0.60224. Adding C raised this by 0.02733 (0.00799 to 0.04611). A second check compared the nested selector with one restricted to G, D and F. Allowing C improved macro F1 by 0.01850 in the primary run (0.00076 to 0.03567), won eight of ten partitions and increased the mean from 0.61487 to 0.62323. The unrestricted selector used C in 45 of 50 outer folds. These are exploratory controls. [Error correlations](../../runs/lens-ensemble/20261215T141736Z-33e58a27/error_correlations.csv) · [Unique ConvNeXt hits](../../runs/lens-ensemble/20261215T141736Z-33e58a27/unique_convnext.csv)

## Binary operating points

| Model | ROC-AUC | PR-AUC | F1 | F2 | Tuned F2 | Tuned recall | Achieved specificity |
|---|---:|---:|---:|---:|---:|---:|---:|
| G | 0.92007 | 0.87773 | 0.80035 | 0.76132 | 0.79632 | 0.80643 | 0.90535 |
| D | 0.91538 | 0.87282 | 0.79502 | 0.77950 | 0.80171 | 0.81446 | 0.90240 |
| F | 0.92585 | 0.88515 | 0.80853 | 0.77961 | 0.82352 | 0.84257 | 0.89944 |
| C | 0.92295 | 0.88086 | 0.80070 | 0.76042 | 0.80079 | 0.81365 | 0.90180 |
| soft_GDF | 0.93086 | 0.89233 | 0.81580 | 0.78331 | 0.82431 | 0.84337 | 0.89973 |
| weighted_GDF | 0.93049 | 0.89232 | 0.81697 | 0.78527 | 0.82300 | 0.84257 | 0.89825 |
| lr_FC | 0.93312 | 0.89537 | 0.81425 | 0.81582 | 0.82136 | 0.83534 | 0.90802 |
| lr_GDC | 0.93120 | 0.89262 | 0.81434 | 0.81825 | 0.82016 | 0.83373 | 0.90831 |
| lr_GFC | 0.93290 | 0.89495 | 0.81320 | 0.81203 | 0.82333 | 0.83775 | 0.90802 |
| mlp_GDC | 0.92969 | 0.89129 | 0.81300 | 0.81962 | 0.81775 | 0.82892 | 0.91186 |
| lr_GDFC | 0.93359 | 0.89582 | 0.81807 | 0.82024 | 0.82900 | 0.84578 | 0.90594 |
| nested | 0.93251 | 0.89505 | 0.81877 | 0.81955 | 0.82887 | 0.84498 | 0.90713 |
| nested_lens | 0.92726 | 0.89188 | 0.81363 | 0.81461 | 0.82583 | 0.84016 | 0.90920 |

The standard threshold is 0.5 on summed DR1–4 probability. Tuned F2 maximizes F2 at specificity ≥0.90 on fitting data. Each held-out prediction uses its own fold's threshold. The achieved OOF specificity can fall below the fitting target. This explains why Frozen's tuned F2 differs from its earlier retrospective estimate. For logistic FC, binary balanced accuracy at 0.5 was 0.87353 with precision 0.81165, recall 0.81687 and specificity 0.93020.

On true DR0/DR1 eyes, logistic FC DR1 recall was 0.64688 and 0.55937 at achieved DR0 specificities 0.90476 and 0.95001. Frozen obtained 0.62813 and 0.55625 at 0.90033 and 0.94883. The [full scores](../../runs/lens-ensemble/20261215T141736Z-33e58a27/metrics.csv) include achieved specificity at both targets, class precision, recall and F1, adjacent AP and AUC, binary metrics and confusion counts.

## Method and audit

1. **Outer evaluation.** Use shuffled StratifiedGroupKFold by patient with five folds, primary seed 42, then seeds 43–51. The primary folds match the previous experiment. Hold both eyes together. Score each eye once per partition and pool held-out predictions before calculating metrics. Use shared inner grouped three-fold splits on each outer fit, with seed 100 times the outer seed plus the zero-based fold index.
2. **Voting.** Average native five-grade softmax distributions or maximize fitting macro F1 over all nonnegative weights summing to one in increments of 0.05, adding exact equal weights for triples. The search covers 21, 232 and 1,771 candidates respectively. Ties prefer smaller squared weight norm then lexicographic order. Zero weights are allowed. For calibration and method selection, repeat the search on each inner fitting part before predicting its held-out rows.
3. **Stacking.** Concatenate all five log probabilities from each member (10, 15 or 20 inputs). Fit standardization on the current fitting patients. Use multinomial L2 logistic regression with C in {0.03, 0.3}, or one eight-unit tanh layer with L2 alpha in {10, 2}. Both use L-BFGS. The MLP has 133–213 parameters and seed 42. For each prediction divide class probabilities by the fitting prevalence raised to a common power in {0, 0.15, 0.30, 0.45, 0.60}, then renormalize. Select regularization and power jointly by pooled inner macro F1. The first grid entry wins ties. Refit on the outer fit only. Inputs contain no images, embeddings or patient attributes. `prior_F` and `prior_soft_FC` tune just the exponent. The single-input logistic control uses the same tuning as the two-model stack.
4. **Calibration.** Set all data-dependent thresholds from inner OOF scores on the outer fit. For fixed predictions these equal direct predictions on the same fit rows. For pairwise ranking use only the two true grades and the high-minus-low logit or log probability margin. DR1 decisions use a strict cutoff against sorted negative margins at 90% and 95% target specificity. Binary decisions include ties at the threshold. PR-AUC is average precision. Five-grade scoring uses argmax, macro F1 and quadratic weighted kappa over all five labels. Five-grade confusion matrices have true rows and predicted columns.
5. **Uncertainty.** Draw 2,000 paired bootstrap replicates of 2,489 patients with replacement, seed 42. Keep all eyes for each patient and their multiplicities. Recompute metrics with ties grouped for ranking. Use the 2.5th and 97.5th percentiles of paired differences. [All comparisons](../../runs/lens-ensemble/20261215T141736Z-33e58a27/paired_deltas.csv) · [Split sensitivity](../../runs/lens-ensemble/20261215T141736Z-33e58a27/metrics_by_seed.csv).
6. **Verification.** Some initial MLP fits reached the 500-iteration budget. All affected inner searches and outer fits were repeated with a 2,000-iteration cap. All final fits passed convergence checks. This changed the nested macro F1 on one of ten partitions by +0.00056 and left the primary nested score unchanged. The [verification](../../runs/lens-ensemble/20261215T141736Z-33e58a27/verification.json) replayed 2,650 fold outputs, checked scaler statistics and patient separation, verified 530 pooled confusion matrices, QWK and macro F1, and reconstructed primary operating points from the saved thresholds.

## Implications for distillation

**Validate the two-model logistic ensemble before committing to distillation.** Its macro F1 advantage is practically interesting for a grading objective, especially the 24 additional correct DR1 decisions, but the increase in DR0→1 errors matters. The best decision rule and best probability estimates differ. On primary OOF predictions the four-model equal average had the lowest log loss (0.42556) and multiclass Brier score (0.21556). Logistic FC yielded 0.46841 and 0.23577, and Frozen 0.48960 and 0.23745. Brier is the mean sum of squared deviations from the one-hot grade. [Probability quality](../../runs/lens-ensemble/20261215T141736Z-33e58a27/probability_quality.csv)

Use the pair as the candidate decision rule and the four-way mean as a soft-target control. Lock the comparison, evaluate it on patients excluded from all checkpoint and ensemble selection, and track macro F1, DR1/DR3 precision and recall, QWK and probability quality. A consistent benefit with acceptable false promotions would justify a small multi-teacher study. The extra Global output gains only 0.00111 mean macro F1 over FC. The MLP adds complexity without a consistent macro F1 lead. Do not treat validation OOF scores as training-set teacher targets. No student, new LensNet or distillation procedure was implemented.

## Reproduction and files

Run the following from the project root using the project environment. The first module creates a new run and prints its path. Assign that path to `$run` for fresh reproduction. To inspect the existing run, use `runs/lens-ensemble/20261215T141736Z-33e58a27`. The [input audit](../../runs/lens-ensemble/20261215T141736Z-33e58a27/inputs.json), [search settings](../../runs/lens-ensemble/20261215T141736Z-33e58a27/config.json) and [resolved configuration](../../runs/lens-ensemble/20261215T141736Z-33e58a27/resolved/config.json) record the sources and protocol.

```powershell
.\.venv\Scripts\python.exe -B -m src.classification.ensemble_inputs
.\.venv\Scripts\python.exe -B -m src.classification.ensemble_cv $run
.\.venv\Scripts\python.exe -B -m src.classification.ensemble_refine $run
.\.venv\Scripts\python.exe -B -m src.classification.ensemble_metrics $run
.\.venv\Scripts\python.exe -B -m src.classification.verify_ensemble $run
.\.venv\Scripts\python.exe -B -m src.classification.plot_ensemble $run
```

[Primary fold assignments](../../runs/lens-ensemble/20261215T141736Z-33e58a27/folds_42.csv) follow the [roster](../../runs/lens-ensemble/20261215T141736Z-33e58a27/roster.csv). Each inner column uses zero for its excluded outer fold. Use [resolved outputs](../../runs/lens-ensemble/20261215T141736Z-33e58a27/resolved/) for final predictions and parameters, including the separate `control_F` arrays. Root-level `fits_*.json` and `oof_*.npz` preserve the initial solver run. The resolved JSON files include outer coefficients, biases, scales, prior powers, grid scores and inner vote weights. [Fold metrics](../../runs/lens-ensemble/20261215T141736Z-33e58a27/fold_metrics.csv) and [stability summaries](../../runs/lens-ensemble/20261215T141736Z-33e58a27/stability.csv) accompany the pooled results. The identifiers and scores are local research artifacts.
