# Model comparisons

[Index](README.md) · [Registry](experiments.md) · [Protocols](protocols.md)

Each table specifies its cohort and endpoint. Values are rounded for readability. The linked artifacts contain the source values. A dash indicates that a comparable measurement is unavailable.

## clean_dataset test – five-class classifiers

The recorded test contains 4,608 images and uses manifest SHA-256 `eb1cff9611774ce6e66e8343d545b34fc2c17f93656bb10dad28b39aafb2e1ad`. All models use 512 px inputs, full ImageNet fine-tuning, five logits, and checkpoint selection by minimum validation binary BCE. AUC and AP refer to DR0 vs. DR1–4. CLAHE and crop-only runs use their respective preprocessing at evaluation. Parameter counts are for five-logit models. Comparable latency and MAC measurements are unavailable for this series. Each run folder contains the effective configuration, history, and test results. [Base configuration and parameter counts](../../README.md#imagenet-five-grade-experiments)

| Model | Parameters | Input and run | Epoch | Macro F1 | ROC-AUC | AP |
|---|---:|---|---:|---:|---:|---:|
| ConvNeXt-Tiny | 27 823 973 | [CLAHE](../../results/classification/transfer_learning/convnext_tiny/convnext_tiny_5class/20261204T175843Z-2f30a63e/) | 4 | 0.5889 | 0.9220 | 0.8865 |
| ConvNeXt-Tiny | 27 823 973 | [Crop](../../results/classification/transfer_learning/convnext_tiny/convnext_tiny_5class_no_clahe/20261204T231704Z-c045394c/) | 4 | 0.5831 | 0.9252 | 0.8888 |
| ConvNeXt V2 Pico | 8 555 845 | [CLAHE](../../results/classification/transfer_learning/convnextv2_pico/convnextv2_pico_5class/20261204T123633Z-7e00b500/) | 7 | 0.6188 | 0.9234 | 0.8879 |
| ConvNeXt V2 Pico | 8 555 845 | [Crop](../../results/classification/transfer_learning/convnextv2_pico/convnextv2_pico_5class/20261204T182219Z-45c9f263/) | 7 | 0.6011 | 0.9221 | 0.8849 |
| ConvNeXt V2 Atto | 3 389 005 | [CLAHE](../../results/classification/transfer_learning/convnextv2_atto/convnextv2_atto_5class/20261204T131533Z-47eb9225/) | 8 | 0.5850 | 0.9018 | 0.8603 |
| ConvNeXt V2 Atto | 3 389 005 | [Crop](../../results/classification/transfer_learning/convnextv2_atto/convnextv2_atto_5class/20261204T185839Z-8a371b90/) | 11 | 0.5829 | 0.9030 | 0.8640 |
| EfficientNet V2 B3 | 12 829 091 | [CLAHE](../../results/classification/transfer_learning/efficientnetv2_b3/efficientnetv2_b3_5class/20261204T015729Z-4002948d/) | 11 | 0.5469 | 0.8684 | 0.8173 |
| EfficientNet V2 B3 | 12 829 091 | [Crop](../../results/classification/transfer_learning/efficientnetv2_b3/efficientnetv2_b3_5class/20261204T223307Z-c1fe9291/) | 9 | 0.5331 | 0.8755 | 0.8277 |
| MobileNetV3-Large | 4 208 437 | [CLAHE](../../results/classification/transfer_learning/mobilenetv3_large/mobilenetv3_large_5class/20261204T135906Z-42121e54/) | 22 | 0.5355 | 0.8653 | 0.8060 |
| MobileNetV3-Large | 4 208 437 | [Crop](../../results/classification/transfer_learning/mobilenetv3_large/mobilenetv3_large_5class/20261204T210829Z-d7502c30/) | 22 | 0.5352 | 0.8778 | 0.8200 |
| MobileViT-S | 4 940 837 | [CLAHE](../../results/classification/transfer_learning/mobilevit_s/mobilevit_s_5class/20261204T163919Z-202b082d/) | 16 | 0.5875 | 0.9151 | 0.8760 |
| MobileViT-S | 4 940 837 | [Crop](../../results/classification/transfer_learning/mobilevit_s/mobilevit_s_5class/20261204T194417Z-fb50deff/) | 13 | 0.5843 | 0.9143 | 0.8739 |

With CLAHE, Pico has the highest macro F1 in the table. MobileViT-S is close to Tiny with about 18% of its parameters. Atto has the fewest parameters. A matched benchmark would establish any latency savings. Individual runs do not quantify sensitivity to seed.

## Original 5,270-image test – earlier binary protocol

Selected binary classifier results on `versioned_eyePACS_5270` with CLAHE 512. The presets vary in checkpoint selection and fine-tuning scope. All listed models were evaluated on the same cohort. [Full registry and status](../classification/classification_experiments.csv)

| Model and variant | Parameters | Epoch | ROC-AUC | AP |
|---|---:|---:|---:|---:|
| ConvNeXt-Base scheduler | 87 567 489 | 4 | 0.9171 | 0.8778 |
| ConvNeXt-Large partial | 196 231 873 | 17 | 0.8200 | 0.7190 |
| ConvNeXt-Tiny regularized | 27 820 897 | 5 | 0.9172 | 0.8754 |
| ConvNeXt-Tiny partial | 27 820 897 | 6 | 0.8447 | 0.7615 |
| EfficientNet-B3 full | 10 697 769 | 17 | 0.8910 | 0.8432 |
| EfficientNet-B3 partial | 10 697 769 | 17 | 0.8260 | 0.7293 |

The same CSV labels historical results with unknown test membership as `historical_membership_not_archived`. These include SwinV2-Tiny (27,583,339 parameters, AUC 0.9056 / AP 0.8569) and DINOv3 ViT-S/16 (21,596,929 parameters, 385 trainable, AUC 0.8096 / AP 0.6994). The DINOv3 head count describes training on cached embeddings. Image inference also requires the backbone. [CSV](../classification/classification_experiments.csv)

## clean_dataset validation – LensNet

The [ensemble comparison](../classification/eyepacs_ensemble.md) reports pooled out-of-fold predictions on these patients. Macro F1 reached 0.62957 for regularized logistic regression on Frozen and ConvNeXt-Tiny, 0.62897 for an eight-unit MLP on Global, Detail and ConvNeXt, 0.62466 for weighted Global/Detail/Frozen, and 0.62051 for their equal average. The procedure selecting among all 44 candidates inside each outer fitting split scored 0.62634. Checkpoints were chosen on reused validation. Operating thresholds were fitted outside the scored fold. [All endpoints](../../runs/lens-ensemble/20261215T141736Z-33e58a27/metrics.csv) · [Paired uncertainty](../../runs/lens-ensemble/20261215T141736Z-33e58a27/paired_deltas.csv)

The [December 15 checkpoint comparison](../classification/lensnet_v4_prediction_fusion.md) used all 4,626 validation eyes. Selected macro F1 was 0.60549 for Global 72, 0.58359 for Detail 40, 0.61528 for the best Frozen Split (seed 43, epoch 5) and 0.61046 for Full (seed 42, epoch 10). Equal averaging yielded 0.60460 and grouped five-fold weight selection yielded 0.60565 pooled OOF. These selected checkpoints differ from the matched fixed-epoch comparison below. [Per-class, pairwise and binary results](../../runs/lens-v4/prediction-fusion/20261215T121920Z-a3453eb9/tables.md)

4,626 images, with macro F1 computed from argmax. Selection criteria identify the checkpoints. KD 60 and CE 60 are matched at epoch 60. GMAC at 512 px covers the counted operations, including branch weighting for V3-A. [Generations audits](../classification/lensnet_generations/README.md) · [Compute and KD audit](../classification/lensnet_v3a.md)

| Model | Input | Parameters | GMAC | Epoch and criterion | Macro F1 |
|---|---|---:|---:|---|---:|
| Tiny V1 CE F2 | 512 CLAHE | 4 874 625 | 3.74 | 77, F2 | 0.561 |
| Tiny V1 KD | 512 CLAHE | 4 874 625 | 3.74 | 72, CE | 0.565 |
| V1 Capacity Matched | 512 CLAHE | 11 748 329 | 8.02 | 59, Macro F1 | 0.474 |
| V2 CE | 512 CLAHE | 11 654 748 | 8.24 | 60, Macro F1 | 0.563 |
| V2 KD | 512 CLAHE | 11 654 748 | 8.24 | 60, snapshot | 0.593 |
| V2 KD | 512 CLAHE | 11 654 748 | 8.24 | 72, Macro F1 | 0.606 |
| V3-A KD | 512 CLAHE | 11 873 679 | 8.55 | 47, historical maximum | 0.602 |
| Dual-Tiny CE | 512 + 768 CLAHE | 6 905 196 | — | 56, Macro F1 | 0.589 |

The matched RTX 4070 Ti SUPER benchmark for V2 KD and V3-A KD used BF16, batch size 16, and 2 accumulation steps. Training throughput was 125.7 / 65.7 images/s and peak reserved memory was 4,472 / 5,858 MiB. Student-only inference on CUDA tensors at batch size 1 took a median 14.78 / 20.92 ms. V3-A macro F1 comes from the Git history. V2 and the other points come from the audit's validation replay. [V3-A history](experiments.md#gaps-and-availability) · [Measurement method](../classification/lensnet_v3a.md#benchmark-and-tests)

### V4 and the cost of the local branch

On the same validation cohort, the frozen-embedding study with 3 seeds at fixed epoch 12 yielded macro F1 of 0.6121 for flat_both and 0.6109 for split, with AP01 of 0.4691 and 0.5158. In the archived RTX 4070 Ti SUPER inference benchmark, using BF16 encoders, an FP32 head, batch size 8, and GPU-resident tensors, factor_g (11,740,700 parameters) reached 661.7 images/s with 301 MiB peak allocated memory. Split (13,711,613 parameters) reached 213.6 images/s with 1,044 MiB. The factor_g–split cost comparison measures the added branch. The flat_both–split quality comparison holds both branches in place. [Results, controls, and benchmark](../classification/lensnet_v4_boundary.md#5-results-and-compute-cost)

## clean_dataset validation – DR0/DR1 specialists

Metrics use images with ground-truth DR0 or DR1 (3,381 / 320). Each cell gives the maximum in its saved history and the corresponding epoch. Columns may refer to different checkpoints. Changes in initialization and training recipe between 768 and 1024 limit conclusions about resolution alone. [Variant definitions](../../README.md#standalone-detail-dr0dr1)

| Detail | Max AUC01 (ep.) | Max AP01 (ep.) |
|---|---:|---:|
| [768 scratch](../../results/classification/from_scratch/lens_detail_dr01/lens_detail_dr01/20261207T190548Z-59ce958a/history.csv) | 0.6278 (47) | 0.1362 (44) |
| [768 fine-tune](../../results/classification/fine_tuning/lens_detail_dr01_finetune/lens_detail_dr01_finetune/20261207T215446Z-3aca4c49/history.csv) | 0.8213 (10) | 0.5133 (17) |
| [1024 fine-tune](../../results/classification/fine_tuning/lens_detail_dr01_finetune_1024/lens_detail_dr01_finetune_1024/20261208T013049Z-1acb62e1/history.csv) | 0.8456 (9) | 0.5190 (15) |

The 1024 hierarchy bundle uses the epoch-15 Detail checkpoint. It has 6,862,051 parameters and costs 3.74 GMAC for the global path, 11.56 GMAC when routed to Detail, and 10.19 GMAC on average at the observed 82.4% routing rate. The average depends on the cohort. [Bundle cost](../../results/classification/hierarchy/lens_dual_tiny_dr01/hierarchy_1024/1796721614531/performance.json)

### Detail Scratch training cost

RTX 4070 Ti SUPER, BF16, batch 8 × 4 accumulation, 3 warmup steps and 10 measured updates. Classification Scratch reached 92.46 EyePACS images/s at 5.92 GiB peak reserved memory. MultiTask Scratch reached 86.98 and 5.94 GiB, including DDR patches in the measured step. This was a short training benchmark. The paired quality evaluation is underway. [Benchmark](../classification/lens_detail_joint_scratch.md#benchmark-rtx-4070-ti-super-16-gb)

## Original validation – anomaly ranking

5,268 eyes, DR0 vs. DR1–4, on repeatedly explored validation. The representative readouts below differ in supervision and compute cost. The RGB and feature readouts within V3 use the same reconstruction. The bank, feature extraction, and decoder contribute to inference cost, for which a common measurement is unavailable. [Aggregates](eyepacs_research_results.csv) · [Methods](eyepacs_anomaly_research_summary.md)

| Model and readout | Model parameters | ROC-AUC | AP |
|---|---:|---:|---:|
| AE V1, RGB residual | 1 775 619 | 0.4807 | 0.2635 |
| AE V2, inpainting residual | 446 499 | 0.4703 | 0.2582 |
| WideResNet-50-2, random healthy-bank 1-NN | — | 0.6358 | 0.3863 |
| Restoration V3, RGB top 1% | 3 535 875 | 0.5152 | 0.2885 |
| Restoration V3, bottleneck cosine discrepancy | 3 535 875 | 0.6614 | 0.4592 |

See the [locked V4 table](eyepacs_anomaly_research_summary.md#v4--locked-supervised-readouts) for grading comparisons between CE, SupCon, and frozen readout A. The [comparison of restoration variants A–D](restoration/retinal_restoration_healthy_comparison.md#reviewed-healthy-anatomy-and-compute) covers synthetic localization, training time, and VRAM.
