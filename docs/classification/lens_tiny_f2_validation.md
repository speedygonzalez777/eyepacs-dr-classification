# LENS-Tiny validation after the first training run

Maximizing F2 at a minimum specificity of 90% reduced missed validation cases from 523 to 401 compared with threshold 0.5. On the same cohort, ConvNeXtV2-Pico and ConvNeXt-Tiny with CLAHE each missed 230 cases at their own F2-optimal thresholds under the same constraint.

## 60-epoch training run

Training started from random weights and used unweighted CE, physical batch size 8, gradient accumulation to 32, and native CUDA BF16. The saved checkpoint comes from epoch 54, with binary BCE 0.36358 and 35,910 AdamW updates. History spans 60 epochs. TensorBoard training CE, binary BCE, and LR agree with the history. The F2 values below use saved TP, FP, and FN counts at threshold 0.5. [Configuration](../../results/classification/from_scratch/lens_tiny/lens_tiny_5class/20261205T133403Z-c9b2e9f4/config.json) · [History](../../results/classification/from_scratch/lens_tiny/lens_tiny_5class/20261205T133403Z-c9b2e9f4/history.csv)

| Epoch | LR | CE train | CE val | Binary BCE | ROC-AUC | PR-AUC | Recall | Specificity | F1 | F2 | Five-class accuracy | Macro F1 | QWK |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6.000e-5 | 0.8804 | 0.8453 | 0.5642 | 0.6299 | 0.3844 | 0.0016 | 0.9994 | 0.0032 | 0.0020 | 0.7309 | 0.1689 | 0.0000 |
| 5 | 3.000e-4 | 0.8478 | 0.8349 | 0.5589 | 0.6626 | 0.4395 | 0.0450 | 0.9926 | 0.0845 | 0.0553 | 0.7330 | 0.1791 | 0.0318 |
| 10 | 2.961e-4 | 0.7460 | 0.7301 | 0.4868 | 0.7533 | 0.6048 | 0.2924 | 0.9725 | 0.4277 | 0.3347 | 0.7527 | 0.2779 | 0.3731 |
| 20 | 2.545e-4 | 0.6616 | 0.6526 | 0.4375 | 0.7980 | 0.6933 | 0.3952 | 0.9716 | 0.5368 | 0.4418 | 0.7793 | 0.4147 | 0.5817 |
| 30 | 1.798e-4 | 0.5773 | 0.6140 | 0.4106 | 0.8286 | 0.7451 | 0.5590 | 0.9358 | 0.6450 | 0.5905 | 0.7985 | 0.4699 | 0.6754 |
| 40 | 9.558e-5 | 0.5279 | 0.5669 | 0.3706 | 0.8536 | 0.7840 | 0.5815 | 0.9524 | 0.6798 | 0.6172 | 0.8165 | 0.4801 | 0.7087 |
| 45 | 5.840e-5 | 0.5047 | 0.5669 | 0.3707 | 0.8500 | 0.7800 | 0.5663 | 0.9589 | 0.6750 | 0.6053 | 0.8169 | 0.4613 | 0.7007 |
| 50 | 2.865e-5 | 0.4899 | 0.5580 | 0.3647 | 0.8577 | 0.7935 | 0.5960 | 0.9577 | 0.6967 | 0.6326 | 0.8188 | 0.4841 | 0.7169 |
| 54 | 1.183e-5 | 0.4813 | 0.5618 | 0.3636 | 0.8590 | 0.7945 | 0.5799 | 0.9630 | 0.6902 | 0.6195 | 0.8173 | 0.4731 | 0.7184 |
| 60 | 2.446e-7 | 0.4782 | 0.5582 | 0.3644 | 0.8593 | 0.7953 | 0.6056 | 0.9550 | 0.7011 | 0.6405 | 0.8178 | 0.4873 | 0.7189 |

Five-class CE reached its minimum and five-class accuracy its maximum at epoch 50 (0.5580 and 0.8188). Peak macro F1 was 0.4886 at epoch 47, QWK 0.7201 at 48, ROC-AUC 0.8607 at 56, and PR-AUC 0.7953 at 60. At threshold 0.5, peak recall was 0.6273 at epoch 36, F1 0.7011 at 60, and F2 0.6461 at 55. The maxima come from different checkpoints.

Mean training CE declined from 0.5065 in epochs 41–50 to 0.4807 in epochs 51–60. Mean validation CE declined from 0.5660 to 0.5618 and binary BCE from 0.3713 to 0.3669, while ROC-AUC rose from 0.8545 to 0.8586. The widening CE gap is consistent with increasing fit to training while mean validation metrics continued to improve slowly. LR fell to 1.18×10⁻⁵ at epoch 54 and 2.45×10⁻⁷ at 60. The history shows diminishing gains as training converges and LR decays. A single run cannot isolate their effects.

## Five-class and binary errors

Rows of the epoch-54 argmax confusion matrix are ground-truth grades and columns are predicted grades.

| True grade | DR0 | DR1 | DR2 | DR3 | DR4 | Exact-grade recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DR0 | 3291 | 6 | 83 | 0 | 1 | 97.34% |
| DR1 | 274 | 9 | 36 | 0 | 1 | 2.81% |
| DR2 | 265 | 12 | 420 | 19 | 14 | 57.53% |
| DR3 | 7 | 0 | 68 | 32 | 11 | 27.12% |
| DR4 | 6 | 0 | 29 | 13 | 29 | 37.66% |

The model assigned DR0 to 274 of 320 DR1 images and 265 of 730 DR2 images. DR3 and DR4 were more often confused with DR2. At binary threshold 0.5, it missed 261, 252, 5, and 5 images of grades DR1–DR4, respectively. DR1 and DR2 account for 513 of 523 binary false negatives (98.1%). At the F2-optimal threshold with specificity ≥90%, false negatives by grade are 213, 181, 5, and 2.

## Checkpoint comparison on shared validation

The `clean_dataset` validation split contains 4,626 images, including 3,381 DR0 and 1,245 DR1–DR4. Inference was replayed in BF16 with the saved preprocessing and validation batch settings. Reference checkpoints were chosen by minimum validation BCE from runs using the same manifest. The primary comparison holds CLAHE fixed. Crop-and-resize ConvNeXt-Tiny is an additional reference. Replayed ROC-AUC differed from the archived value by less than 0.00007 for each checkpoint. All thresholds and outcomes are from validation.

- LENS-Tiny, epoch 54. [Configuration](../../results/classification/from_scratch/lens_tiny/lens_tiny_5class/20261205T133403Z-c9b2e9f4/config.json) · [History](../../results/classification/from_scratch/lens_tiny/lens_tiny_5class/20261205T133403Z-c9b2e9f4/history.csv)
- ConvNeXtV2-Pico, epoch 7. [Configuration](../../results/classification/transfer_learning/convnextv2_pico/convnextv2_pico_5class/20261204T123633Z-7e00b500/config.json) · [History](../../results/classification/transfer_learning/convnextv2_pico/convnextv2_pico_5class/20261204T123633Z-7e00b500/history.csv)
- ConvNeXt-Tiny, epoch 4. [Configuration](../../results/classification/transfer_learning/convnext_tiny/convnext_tiny_5class/20261204T175843Z-2f30a63e/config.json) · [History](../../results/classification/transfer_learning/convnext_tiny/convnext_tiny_5class/20261204T175843Z-2f30a63e/history.csv)
- ConvNeXt-Tiny without CLAHE, epoch 4. [Configuration](../../results/classification/transfer_learning/convnext_tiny/convnext_tiny_5class_no_clahe/20261204T231704Z-c045394c/config.json) · [History](../../results/classification/transfer_learning/convnext_tiny/convnext_tiny_5class_no_clahe/20261204T231704Z-c045394c/history.csv)

PR-AUC denotes average precision. The DR0/DR1 analysis compares the binary `P(DR)` score restricted to true DR0 and DR1 with ranking by logit difference `z1 − z0`. The last two columns use thresholds fitted to the logit difference. DR1 recall in the later threshold tables uses `P(DR)`.

| Model | Epoch | ROC-AUC | PR-AUC | DR0/1 AUC (score DR) | DR0/1 AP (score DR) | DR0/1 AUC (z1 − z0) | DR0/1 AP (z1 − z0) | DR1 at specificity ≥90% (z1 − z0) | DR1 at specificity ≥95% (z1 − z0) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LENS-Tiny | 54 | 0.8591 | 0.7945 | 0.6912 | 0.2126 | 0.6950 | 0.2357 | 33.75% | 23.44% |
| ConvNeXtV2-Pico | 7 | 0.9161 | 0.8777 | 0.7987 | 0.4098 | 0.8097 | 0.4719 | 56.25% | 48.13% |
| ConvNeXt-Tiny | 4 | 0.9229 | 0.8809 | 0.8225 | 0.4239 | 0.8245 | 0.4733 | 60.00% | 46.56% |
| ConvNeXt-Tiny without CLAHE | 4 | 0.9261 | 0.8851 | 0.8281 | 0.4420 | 0.8331 | 0.4893 | 57.50% | 50.31% |

The thresholds use `P(DR) >= threshold`. Candidate thresholds include entire groups with tied scores. Ties in the objective favor higher specificity, then higher recall, then a higher threshold. In the grade breakdowns, the DR0/DR1 subset uses the same threshold and excludes DR2–DR4 from denominators.

### LENS-Tiny

| Criterion | Threshold | Precision | Recall | Specificity | F1 | F2 | Balanced accuracy | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Threshold 0.5 | `0.5` | 0.8524 | 0.5799 | 0.9630 | 0.6902 | 0.6195 | 0.7715 | 3256 | 125 | 523 | 722 |
| Max. F1 | `0.2694471776485443` | 0.7159 | 0.6779 | 0.9009 | 0.6964 | 0.6852 | 0.7894 | 3046 | 335 | 401 | 844 |
| Max. F2 | `0.12215831875801086` | 0.5159 | 0.8225 | 0.7158 | 0.6341 | 0.7351 | 0.7691 | 2420 | 961 | 221 | 1024 |
| Max. F2, Sp ≥90% | `0.2694471776485443` | 0.7159 | 0.6779 | 0.9009 | 0.6964 | 0.6852 | 0.7894 | 3046 | 335 | 401 | 844 |
| Max. recall, Sp ≥90% | `0.2694471776485443` | 0.7159 | 0.6779 | 0.9009 | 0.6964 | 0.6852 | 0.7894 | 3046 | 335 | 401 | 844 |
| Max. recall, Sp ≥95% | `0.4167686700820923` | 0.8178 | 0.6056 | 0.9503 | 0.6959 | 0.6388 | 0.7780 | 3213 | 168 | 491 | 754 |

| Criterion | DR1 recall (FN) | DR2 recall (FN) | DR3 recall (FN) | DR4 recall (FN) | DR0/1 precision | DR0/1 F1 | DR0/1 F2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Threshold 0.5 | 18.44% (261) | 65.48% (252) | 95.76% (5) | 93.51% (5) | 0.3207 | 0.2341 | 0.2015 |
| Max. F1 | 33.44% (213) | 75.21% (181) | 95.76% (5) | 97.40% (2) | 0.2421 | 0.2808 | 0.3107 |
| Max. F2 | 58.75% (132) | 88.22% (86) | 97.46% (3) | 100.00% (0) | 0.1636 | 0.2560 | 0.3870 |
| Max. F2, Sp ≥90% | 33.44% (213) | 75.21% (181) | 95.76% (5) | 97.40% (2) | 0.2421 | 0.2808 | 0.3107 |
| Max. recall, Sp ≥90% | 33.44% (213) | 75.21% (181) | 95.76% (5) | 97.40% (2) | 0.2421 | 0.2808 | 0.3107 |
| Max. recall, Sp ≥95% | 22.50% (248) | 67.95% (234) | 95.76% (5) | 94.81% (4) | 0.3000 | 0.2571 | 0.2368 |

### ConvNeXtV2-Pico

| Criterion | Threshold | Precision | Recall | Specificity | F1 | F2 | Balanced accuracy | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Threshold 0.5 | `0.5` | 0.8633 | 0.7558 | 0.9559 | 0.8060 | 0.7751 | 0.8559 | 3232 | 149 | 304 | 941 |
| Max. F1 | `0.4845276176929474` | 0.8621 | 0.7582 | 0.9553 | 0.8068 | 0.7770 | 0.8568 | 3230 | 151 | 301 | 944 |
| Max. F2 | `0.2105090618133545` | 0.7348 | 0.8233 | 0.8906 | 0.7765 | 0.8039 | 0.8569 | 3011 | 370 | 220 | 1025 |
| Max. F2, Sp ≥90% | `0.2298717498779297` | 0.7502 | 0.8153 | 0.9000 | 0.7814 | 0.8014 | 0.8576 | 3043 | 338 | 230 | 1015 |
| Max. recall, Sp ≥90% | `0.2298717498779297` | 0.7502 | 0.8153 | 0.9000 | 0.7814 | 0.8014 | 0.8576 | 3043 | 338 | 230 | 1015 |
| Max. recall, Sp ≥95% | `0.4567214846611023` | 0.8487 | 0.7614 | 0.9500 | 0.8027 | 0.7774 | 0.8557 | 3212 | 169 | 297 | 948 |

| Criterion | DR1 recall (FN) | DR2 recall (FN) | DR3 recall (FN) | DR4 recall (FN) | DR0/1 precision | DR0/1 F1 | DR0/1 F2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Threshold 0.5 | 43.44% (181) | 83.42% (121) | 98.31% (2) | 100.00% (0) | 0.4826 | 0.4572 | 0.4432 |
| Max. F1 | 44.06% (179) | 83.56% (120) | 98.31% (2) | 100.00% (0) | 0.4829 | 0.4608 | 0.4485 |
| Max. F2 | 57.50% (136) | 88.77% (82) | 98.31% (2) | 100.00% (0) | 0.3321 | 0.4211 | 0.5016 |
| Max. F2, Sp ≥90% | 55.31% (143) | 88.36% (85) | 98.31% (2) | 100.00% (0) | 0.3437 | 0.4240 | 0.4930 |
| Max. recall, Sp ≥90% | 55.31% (143) | 88.36% (85) | 98.31% (2) | 100.00% (0) | 0.3437 | 0.4240 | 0.4930 |
| Max. recall, Sp ≥95% | 44.38% (178) | 83.97% (117) | 98.31% (2) | 100.00% (0) | 0.4566 | 0.4501 | 0.4463 |

### ConvNeXt-Tiny

| Criterion | Threshold | Precision | Recall | Specificity | F1 | F2 | Balanced accuracy | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Threshold 0.5 | `0.5` | 0.8782 | 0.7357 | 0.9624 | 0.8007 | 0.7604 | 0.8491 | 3254 | 127 | 329 | 916 |
| Max. F1 | `0.5218931436538696` | 0.8872 | 0.7325 | 0.9657 | 0.8025 | 0.7590 | 0.8491 | 3265 | 116 | 333 | 912 |
| Max. F2 | `0.16425243020057678` | 0.6713 | 0.8498 | 0.8468 | 0.7501 | 0.8069 | 0.8483 | 2863 | 518 | 187 | 1058 |
| Max. F2, Sp ≥90% | `0.24273815751075745` | 0.7519 | 0.8153 | 0.9009 | 0.7823 | 0.8017 | 0.8581 | 3046 | 335 | 230 | 1015 |
| Max. recall, Sp ≥90% | `0.24273815751075745` | 0.7519 | 0.8153 | 0.9009 | 0.7823 | 0.8017 | 0.8581 | 3046 | 335 | 230 | 1015 |
| Max. recall, Sp ≥95% | `0.42872726917266846` | 0.8479 | 0.7566 | 0.9500 | 0.7997 | 0.7733 | 0.8533 | 3212 | 169 | 303 | 942 |

| Criterion | DR1 recall (FN) | DR2 recall (FN) | DR3 recall (FN) | DR4 recall (FN) | DR0/1 precision | DR0/1 F1 | DR0/1 F2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Threshold 0.5 | 42.81% (183) | 80.14% (145) | 99.15% (1) | 100.00% (0) | 0.5189 | 0.4692 | 0.4437 |
| Max. F1 | 42.50% (184) | 79.86% (147) | 98.31% (2) | 100.00% (0) | 0.5397 | 0.4755 | 0.4439 |
| Max. F2 | 65.00% (112) | 89.86% (74) | 99.15% (1) | 100.00% (0) | 0.2865 | 0.3977 | 0.5184 |
| Max. F2, Sp ≥90% | 57.50% (136) | 87.26% (93) | 99.15% (1) | 100.00% (0) | 0.3545 | 0.4386 | 0.5114 |
| Max. recall, Sp ≥90% | 57.50% (136) | 87.26% (93) | 99.15% (1) | 100.00% (0) | 0.3545 | 0.4386 | 0.5114 |
| Max. recall, Sp ≥95% | 46.56% (171) | 82.05% (131) | 99.15% (1) | 100.00% (0) | 0.4686 | 0.4671 | 0.4662 |

### ConvNeXt-Tiny without CLAHE

| Criterion | Threshold | Precision | Recall | Specificity | F1 | F2 | Balanced accuracy | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Threshold 0.5 | `0.5` | 0.8972 | 0.7357 | 0.9689 | 0.8085 | 0.7632 | 0.8523 | 3276 | 105 | 329 | 916 |
| Max. F1 | `0.4423161745071411` | 0.8805 | 0.7518 | 0.9624 | 0.8111 | 0.7744 | 0.8571 | 3254 | 127 | 309 | 936 |
| Max. F2 | `0.15784171223640442` | 0.6644 | 0.8538 | 0.8412 | 0.7473 | 0.8078 | 0.8475 | 2844 | 537 | 182 | 1063 |
| Max. F2, Sp ≥90% | `0.2357427030801773` | 0.7522 | 0.8193 | 0.9006 | 0.7843 | 0.8049 | 0.8599 | 3045 | 336 | 225 | 1020 |
| Max. recall, Sp ≥90% | `0.2357427030801773` | 0.7522 | 0.8193 | 0.9006 | 0.7843 | 0.8049 | 0.8599 | 3045 | 336 | 225 | 1020 |
| Max. recall, Sp ≥95% | `0.39295411109924316` | 0.8518 | 0.7663 | 0.9509 | 0.8068 | 0.7820 | 0.8586 | 3215 | 166 | 291 | 954 |

| Criterion | DR1 recall (FN) | DR2 recall (FN) | DR3 recall (FN) | DR4 recall (FN) | DR0/1 precision | DR0/1 F1 | DR0/1 F2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Threshold 0.5 | 43.44% (181) | 80.00% (146) | 98.31% (2) | 100.00% (0) | 0.5697 | 0.4929 | 0.4560 |
| Max. F1 | 46.25% (172) | 81.51% (135) | 98.31% (2) | 100.00% (0) | 0.5382 | 0.4975 | 0.4759 |
| Max. F2 | 64.06% (115) | 90.82% (67) | 100.00% (0) | 100.00% (0) | 0.2763 | 0.3861 | 0.5069 |
| Max. F2, Sp ≥90% | 57.81% (135) | 87.67% (90) | 100.00% (0) | 100.00% (0) | 0.3551 | 0.4400 | 0.5136 |
| Max. recall, Sp ≥90% | 57.81% (135) | 87.67% (90) | 100.00% (0) | 100.00% (0) | 0.3551 | 0.4400 | 0.5136 |
| Max. recall, Sp ≥95% | 47.81% (167) | 83.29% (122) | 98.31% (2) | 100.00% (0) | 0.4796 | 0.4789 | 0.4784 |
