# Audit of LensNet V2 and V1 Capacity Matched

**Keep V2's top-down fusion, learned gates, and attention pooling.** V2 raised macro F1 from 0.474 to 0.563 and QWK from 0.677 to 0.775 over Capacity Matched at nearly the same parameter count. Gains over Tiny CE F2 were about 0.002 macro F1 and 0.019 QWK. Dual had higher macro F1 and QWK with 6.91 million parameters, and Tiny KD retained greater class separation in S3 and S4 with 4.87 million. V2 has the most room to improve in feature quality, particularly for DR1–DR3. These results favor a controlled change to backbone supervision before widening fusion.

## Protocol and checkpoints

All comparisons use the same `clean_dataset` cohort: 21,250 training images from 11,469 patients and 4,626 validation images from 2,489 patients. Grade counts DR0–DR4 are **15,477 / 1,535 / 3,337 / 535 / 366** in training and **3,381 / 320 / 730 / 118 / 77** in validation. The two patient sets are disjoint. Only training and validation images were used. Each row represents one SHA-256-verified checkpoint. AUC and AP are macro averages over five one-vs-rest scores. Macro F1 and QWK use `argmax`. Independently replayed CUDA BF16 inference with different batching occasionally changes predictions with close logits. The CSV records replayed and archived metrics for the same checkpoint. [IDs and checksums](checkpoint_manifest.csv) · [Full metrics](checkpoints.csv)

| Model | Epoch and criterion | Parameters | Macro F1 | QWK | Macro AUC | Macro AP | CE |
|---|---|---:|---:|---:|---:|---:|---:|
| Tiny V1 CE | 54, binary BCE | 4 874 625 | .472 | .718 | .871 | .544 | .562 |
| Tiny V1 CE F2 | 77, binarne F2 | 4 874 625 | .561 | .756 | .889 | .584 | .571 |
| Tiny V1 KD | 64, binarne F2 | 4 874 625 | .557 | .789 | .912 | .629 | .465 |
| Tiny V1 KD | 72, CE | 4 874 625 | .565 | .797 | .917 | .630 | .463 |
| Dual-Tiny | 48, CE | 6 905 196 | .557 | .787 | .916 | .610 | .469 |
| Dual-Tiny | 56, Macro F1 | 6 905 196 | .589 | .800 | .916 | .611 | .470 |
| Dual-Tiny | 59, binarne F2 | 6 905 196 | .565 | .790 | .913 | .603 | .481 |
| V2 | 39, CE | 11 654 748 | .537 | .757 | .897 | .590 | .503 |
| V2 | 51, binarne F2 | 11 654 748 | .538 | .772 | .896 | .585 | .514 |
| V2 | 60, Macro F1 | 11 654 748 | .563 | .775 | .899 | .574 | .526 |
| Capacity Matched | 42, original macro F1 | 11 748 329 | .459 | .646 | .844 | .503 | .619 |
| Capacity Matched | 47, CE | 11 748 329 | .453 | .655 | .850 | .515 | .608 |
| Capacity Matched | 59, Macro F1 | 11 748 329 | .472 | .676 | .844 | .515 | .622 |
| Capacity Matched | 62, binarne F2 | 11 748 329 | .472 | .665 | .841 | .506 | .649 |

For shared 512 px inputs, convolutions, linear layers, and attention BMM account for **3.74 / 8.02 / 8.24 GMAC** for Tiny, Capacity Matched, and V2. The count excludes BN, interpolation, and memory overhead. S3 and S4 contain 90% of V2 parameters and about 70% of counted MACs. Fusion itself uses about 100,000 parameters and 0.218 GMAC. [Cost by module](architecture_cost.csv)

Using 400 paired patient draws, the 95% intervals for V2 60 minus Capacity 59 are `[0.051, 0.129]` in macro F1, `[0.075, 0.121]` in QWK, and `[0.032, 0.090]` in macro AP. Against Tiny CE F2, macro F1 and AP intervals include zero, and QWK is higher by 0.001–0.038. Against Dual 56 and Tiny KD 72, the intervals indicate lower V2 macro AP and QWK. These intervals describe cohort variation for selected checkpoints and exclude seed-to-seed variation and checkpoint selection on the same validation split. [Model and probe intervals](paired_patient_bootstrap.csv)

## Training configuration and continuity

### Tensor flow at 512 px

The diagram groups the implemented five-grade models by their pooling path. Tensor sizes are shown per image as channels × height × width. The table gives output channels and residual block counts for S1–S4. [V1 implementation](../../../src/classification/lens_net.py) · [V2 and Capacity Matched](../../../src/classification/lens_net_v2.py) · [V3-A](../lensnet_v3a.md#architecture-and-measured-cost)

```mermaid
flowchart TD
    rgb["RGB: 3 × 512 × 512"] --> stem["Progressive stem: two stride-2 convolutions<br/>V2 and V3-A add a residual block between them"]
    stem --> s1["S1: C1 × 128 × 128"]
    s1 -->|"stride 2"| s2["S2: C2 × 64 × 64"]
    s2 -->|"stride 2"| s3["S3: C3 × 32 × 32"]
    s3 -->|"stride 2"| s4["S4: C4 × 16 × 16"]
    s1 --> collect["Retain all four stage maps"]
    s2 --> collect
    s3 --> collect
    s4 --> collect
    collect --> v1["V1 and Capacity Matched<br/>GAP at S1–S4 + two attention pools each at S1 and S2"]
    collect --> v2["V2 and V3-A<br/>1 × 1 lateral projections to 96 channels"]
    v2 --> td["Upsample and add from S4 to S1<br/>Gate context at S2 and S1"]
    td --> pool["GAP and attention pooling<br/>96 + 96 = 192 features"]
    v1 --> head["Classifier projection to 192 features<br/>Linear output: 5 grade logits"]
    pool --> head
```

| Model | Stage channels | Blocks per stage | Depthwise branches | Default pooled features |
|---|---|---|---|---:|
| V1 Nano | 32 / 64 / 128 / 256 | 2 / 2 / 4 / 3 | 3 × 3 and 7 × 7 on channel halves | 672 |
| V1 Tiny | 48 / 96 / 192 / 384 | 2 / 3 / 6 / 3 | 3 × 3 and 7 × 7 on channel halves | 1008 |
| V1 Base | 64 / 128 / 256 / 512 | 2 / 3 / 7 / 3 | 3 × 3 and 7 × 7 on channel halves | 1344 |
| V1 Capacity Matched | 64 / 128 / 288 / 512 | 2 / 3 / 8 / 4 | 3 × 3 and 7 × 7 on channel halves | 1376 |
| V2 Tiny | 64 / 128 / 288 / 512 | 2 / 3 / 8 / 4 | 3 × 3, 5 × 5, and dilated 5 × 5 on 1/2, 1/4, and 1/4 of channels | 192 |
| V3-A Tiny | 64 / 128 / 288 / 512 | 2 / 3 / 8 / 4 | Same kernels as V2, each on all channels, with spatial softmax weighting | 192 |

V1 ablations can replace nested pooling with final-stage GAP, remove spatial attention, or change the depthwise kernels. [V1 training variants](../../../README.md#lens-net-five-grade-experiments)

### Recorded training setup

All five-class studies initialized the student randomly and used AdamW, one active LR (3 × 10⁻⁴), weight decay (10⁻⁴), dropout 0.2, drop path 0.05, effective batch size 32, and BF16. Model and loader seeds were 42. Inputs came from the crop → CLAHE → resize cache with ImageNet normalization. Single-view augmentation was training-only: horizontal flip p=0.5, ±15° rotation, zoom 1.00–1.05 with p=0.3, and brightness and contrast changes (α 0.9–1.1, β ±10). Dual synchronized these ranges across 512 and 768 views and the support mask with a common affine transform. Its local branch encoded 288 px windows and pooled them with MIL. Ordinal and DR01 auxiliary losses had weight 0.

| Configuration | Loss | Physical batch / accumulation | Warmup / horizon / patience | Selection and loader details |
|---|---|---|---|---|
| Tiny CE | Unweighted CE | 8 / 4 | 5 / 60 / 8 | Binary BCE, min delta 0. Persistent workers and cuDNN benchmark enabled. |
| Tiny CE F2 | Unweighted CE | 16 / 2 | 5 / 120 / 12 | Binary F2 at specificity ≥90%, min delta .001. Persistent workers and cuDNN benchmark enabled. |
| Tiny KD F2 | 0.5 CE + 0.5 KL × T², T=3 | 16 / 2 | 5 / 120 / 12 | As in Tiny CE F2, with an additional CE checkpoint. Frozen ConvNeXt-Tiny teacher from epoch 4. |
| Dual | Global CE + 0.2 × local classification with weights [1, 3, 2.154, 3, 3] | 8 / 4 | 5 / 120 / 12 | Primary checkpoint F2, additional CE and macro F1. Early stopping follows F2 and macro F1. Persistent workers enabled, benchmark disabled. |
| V2 and Capacity Matched | Unweighted CE | 16 / 2 | 10 / 120 / 12 | Early stopping by macro F1, min delta .001. Additional CE and binary F2 checkpoints. Benchmark and persistent workers disabled, epoch-dependent training RNG. |

Each schedule used linear warmup and cosine decay to zero over the specified horizon. Shared `lens_kernel_sizes` and `lens_expansion_ratio` fields are inherited configuration values. Effective widths are [64, 128, 288, 512], depths [2, 3, 8, 4], and expansions [2, 2, 3, 3] in both models. Capacity Matched uses 3/7 branches, concatenated GAP across all stages, and two attention maps at S1 and S2. V2 uses 3/5/5 branches with dilations 1/1/2, a residual stem, SE at the ends of S2–S4, and top-down fusion at width 96. V2 and Capacity Matched hold the recorded training settings fixed. Several architecture components change together, and tensor count affects the order of initialization draws. Besides architecture, the only execution difference was the interruption and resume of Capacity Matched. [Configuration differences](configuration_diff.json)

Capacity Matched has **continuous epoch numbering from 1 to 71**. The first 44 CSV records and source configuration match the original byte for byte. Separate TensorBoard logs cover 1–44 and 45–71. AdamW advanced from 29,260 to 47,215 steps, at 665 per epoch. The last epoch-44 state had LR 0.00023466648, exactly matching the first resumed epoch 45. The state stored weights, optimizer, scheduler, CPU/CUDA RNG, and patience. The original format did not save loader RNG. The preset seeds the training RNG by epoch and validates without augmentation. No qualifying improvement occurred in the 12 epochs after epoch 59, so epoch 71 is terminal. V2 likewise stopped at 72 after its best epoch 60. The epoch-45 validation decline while training CE continued to fall is within the curve's variability. Saved state confirms continuity, although an uninterrupted comparison was not measured. [Training histories](learning_history.csv) · [Resume verification](../result_migration/verification.json)

![Loss, metrics, and learning-rate curves over training epochs. Points mark evaluated checkpoints. The vertical line marks the Capacity Matched resume boundary.](learning.svg)

## Probes and representations

Freeze models in `eval` and cache embeddings with checkpoint SHA-256, manifest SHA-256, and ordered IDs. Each probe is balanced logistic regression with C=0.1. Fit StandardScaler, PCA, and component rescaling on training. The primary projection has 48 dimensions, with some stem features also compared at 24. Key combinations were checked at 96 and native dimensions. Feature maps were probed using GAP and a 2 × 2 average grid. `s34_high` combines GAP from S3 and S4 with S1 and S2 grids. In addition to five classes, conditional DR0/DR1 and DR2–DR4 probes and four adjacent grade-pair probes use embeddings, fusion, and S3+S4. `train_fit` measures fit on the images used to train the probe. [Probes and dimensionalities](probes.csv) · [Classwise and conditional probes](probe_classes.csv) · [Spectra](spectra.csv)

| Representation, macro AP in PCA48 | Tiny CE F2 77 | Tiny KD 64 | Capacity 59 | V2 39 | V2 51 | V2 60 |
|---|---:|---:|---:|---:|---:|---:|
| Stem before second downsampling, grid | .229 | .229 | .231 | .235 | .235 | .239 |
| Stem after second downsampling, grid | .237 | .239 | .232 | .241 | .239 | .240 |
| GAP S1 | .307 | .334 | .279 | .333 | .334 | .348 |
| GAP S2 | .417 | .451 | .356 | .403 | .400 | .401 |
| GAP S3 | .515 | .545 | .441 | .473 | .459 | .474 |
| GAP S4 | .529 | .554 | .444 | .460 | .450 | .456 |
| GAP S3 + S4 | .526 | .567 | .439 | .484 | .459 | .458 |
| GAP of all four stages | .534 | .572 | .448 | .486 | .468 | .459 |
| GAP S3 + S4 and grids S1, S2 | .533 | .575 | .446 | .487 | .463 | .458 |
| Model fusion | .539 | .574 | .461 | .539 | .535 | .531 |
| Fusion V2 + GAP S3, S4 | — | — | — | .535 | .532 | .521 |
| Embedding before the final linear layer | .546 | .580 | .488 | .560 | .550 | .549 |

**S3/S4 and resolution.** V2 outperforms Capacity Matched at S1–S4 at matched dimensionality, but Tiny CE F2 and KD have stronger GAP probes at S3 and S4. V2's advantage over Tiny emerges mainly at fusion and the head. The stem reduces 256→128 px, and S1–S4 are 128², 64², 32², and 16². Grid probes show no clear loss at the second downsampling step. Adding high-resolution S1/S2 grids to S3/S4 did not help V2 at epoch 60. The current stride remains a suitable control. Dual demonstrates the usefulness of its entire 768 px detail branch with separate pooling and supervision. Resolution alone was not isolated.

**Projections and fusion.** At epoch 60, pre- to post-projection macro AP goes from 0.474 to 0.473 at S3 and from 0.456 to 0.453 at S4. Both paired AP intervals include zero, although the S3 probe loses 0.001–0.015 QWK after projection. Entropic rank after standardization declines from 9.84 to 4.31 and 13.53 to 4.86, respectively, so projection removes some variation. GAP readouts of top-down stages give 0.448 → 0.466 → 0.470. The first mixing stage lowers macro AP at epoch 60 and later stages recover it. At fusion output, GAP gives 0.470, attention 0.500, their concatenation 0.531, and the final embedding 0.549. Direct S3+S4 gives 0.458. Adding these features to existing fusion gives 0.521. In PCA96, adding S3/S4 raises AP slightly from 0.522 to 0.532 with similar F1 and QWK. At native dimensions the AP gain shrinks to 0.004 and F1 falls. The added features yield no consistent gain across controlled dimensions. From 192D fusion to the 192D embedding, effective rank falls from 24.37 to 14.53 as separation improves.

**Gates and pooling.** At epoch 60, median S1 and S2 context weights were 1.48 and 0.95. The 5th–95th percentile ranges were 0.17–1.81 and 0.20–1.57. Mean within-image spatial variation was 0.55 and 0.41, well above variation of image means at 0.12 and 0.07. Median RMS of weighted context divided by RMS of the lateral input was 2.05 at S1 and 1.21 at S2. S1 typically amplifies context and S2 more often attenuates it. The effective attention area (1/Σp²) has median 1.6% of the 128² map, and median cosine similarity between attention and GAP vectors is 0.39. S3/S4 map RMS drops from 3.73/2.62 to 0.93/0.96 after projection. RMS measures scale. The probes assess whether class separation survives.

With frozen V2 at epoch 60, setting both gates to 1 yields **0.424** macro F1, replacing them with each image's spatial mean gives **0.397**, removing only S2 context gives **0.386**, and removing S1 context gives **0.065**, compared with **0.563** for the native model. Making attention uniform gives **0.182**. The direction held at epochs 39 and 51. The frozen head depends on learned spatial attention and gating. Zeroing S1 context also cuts the path from previously fused stages. These interventions measure dependence in the existing model. Performance after retraining with simpler fusion remains unknown. [Activations and classwise distributions](activations.csv) · [Interventions](interventions.csv) · [Interventions by grade](interventions_classes.csv)

![PCA48 probes by stage and checkpoint](probes.svg)

![Validation plots of V2 context weight versus density and mean attention mass](gates_attention.svg)

## Classwise errors and Capacity Matched diagnosis

| Grade | N | Capacity 59 AUC / AP | V2 60 AUC / AP | Capacity P / R / F1 | V2 P / R / F1 |
|---|---:|---|---|---|---|
| DR0 | 3381 | .825 / .907 | .897 / .946 | .846 / .947 / .894 | .890 / .969 / .927 |
| DR1 | 320 | .628 / .128 | .758 / .266 | .600 / .019 / .036 | .458 / .222 / .299 |
| DR2 | 730 | .838 / .555 | .897 / .657 | .570 / .511 / .539 | .686 / .601 / .641 |
| DR3 | 118 | .954 / .418 | .964 / .399 | .418 / .390 / .404 | .461 / .347 / .396 |
| DR4 | 77 | .976 / .568 | .980 / .604 | .514 / .468 / .490 | .623 / .494 / .551 |

- **DR0 and DR1.** Capacity Matched correctly predicts 6 of 320 DR1 images, versus 71 for V2. Direct DR0–DR1 AUC rises from 0.623 to 0.778, and direct PCA48 embedding probe AUC from 0.612 to 0.771. Tiny KD 64 reaches 0.797 on the same probe. Capacity has weak separation before the head, and the 10:1 imbalance worsens its effect on decisions. A balanced Capacity probe raises DR1 recall to 0.350 at precision 0.106 and AP 0.117. Reweighting the head finds more DR1 cases at the cost of more false positives.
- **DR2.** V2 improves AUC, AP, and F1 over Capacity. Its AP of 0.657 trails Tiny CE F2 at 0.679 and KD 72 at 0.734. Native DR1–DR2 margin AUC rises from 0.817 to 0.850, versus 0.868 for KD 72. Both grades still have room for better representation.
- **DR3 and DR4.** For DR3, V2 gains AUC and precision over Capacity and loses AP, recall, and F1. Margin AUC for 2–3 is 0.822 versus 0.828. V2 at epoch 39 reaches 0.845 for this pair. For DR4, F1 rises from 0.490 to 0.551 and 3–4 margin AUC from 0.825 to 0.870. Small DR3/DR4 cohorts and confusion between similar grades partly explain the gap between AUC and AP. [All checkpoints by grade](classes.csv) · [Four adjacent pairs](adjacent.csv)
- **Disagreements on the same images.** For Capacity 59 and V2 60, counts of cases correct only for Capacity / only for V2 are 67/141, 2/67, 77/143, 17/12, and 11/13 in grade order DR0–DR4. Against Tiny CE F2 they are 69/35, 15/32, 64/77, 18/12, and 5/12. V2's gains vary by grade. Per-image labels, predictions, and quality are in `runs/lensnet-generations/disagreement_cases.csv`. [Aggregated disagreements](disagreement.csv)
- **Image quality.** V2 error is 14.9% in 3,931 cases with reject probability <0.1 and 31.3% in 163 cases at ≥0.5. Capacity gives 19.6% and 37.4%. Grade composition differs across bins, including DR0 and DR2. The CSV contains within-grade counts and errors, including errors of at least two grades. For the 1,531 images with EyeQ, V2 error is 13.5% for Good and 19.7% for Usable. Reject probability comes from the quality model. These associations describe the retained cohort. [Quality and errors by grade](quality.csv)

**Capacity Matched fits training data less well.** Around epochs 59–60, augmented training CE is 0.485 for Capacity and 0.354 for V2. In inference mode on training, native CE is 0.423 vs. 0.307. On validation, it is 0.622 vs. 0.526. Balanced PCA48 embedding probe macro AP from train to validation is 0.724 → 0.488 for Capacity and 0.802 → 0.549 for V2. Capacity retains higher final effective rank but has weaker class separation already in S1–S4. Its readout recovers from 0.439 on S3+S4 GAP to 0.461 at fusion and 0.488 at the embedding. Replacing the head with an unweighted PCA48 probe yields about 0.489 macro F1 and 0.513 AP, close to the native 0.515 AP. CE, AUC, and training results suggest weaker learning of useful features in this configuration. The probes and single seed cannot isolate a block, the wide-V1 schedule, or their interaction. A resume error is less plausible because divergence began before epoch 44 and persisted across all selection points. [Training and validation comparison](native_train_val.csv)

V2 also shows worsening generalization with longer training. From epoch 39 to 60, training AP rises from 0.674 to 0.810 and validation AP falls from 0.590 to 0.574, even as macro F1 increases. Tiny KD has a smaller train-to-validation gap at epoch 64 (0.718 → 0.629). Unweighted versus balanced probes and changes in argmax show that decision rules contribute to macro F1. The next training priority is stronger validation separation as measured by AP, AUC, and adjacent grade pairs.

![Confusion matrices with ground-truth labels on rows and predictions on columns. Color shows the within-grade fraction. Cell labels are image counts.](confusion.svg)

![ROC and precision–recall for each of the five grades](roc_pr.svg)

[AUC, AP, and F1 by grade](classes.svg)

## Follow-up experiments by research value

1. **Distillation on the same V2 backbone.** This hypothesis follows from Tiny KD's stronger S3 and S4 probes, DR1/DR2 AP, and smaller train–validation gap. Compare V2 CE with V2 CE+KL (same teacher, T=3, weight 0.5). Keep top-down fusion, resolution, schedule, augmentation, and macro F1 selection fixed. Report macro AP, AP for DR1–DR4, QWK, adjacent margins, and S3/S4 probes at prespecified epochs 39 and 60. This tests the effect of supervision on generalization at fixed capacity. Repeat both arms with matched seeds.
2. **Multiscale block ablation at fixed fusion.** The V2 control uses 3/5/5 branches with dilation 1/1/2. Change only the spatial branch decomposition to 3/7, retaining SE, stem, widths, depths, and fusion. The hypothesis is that some of V2's improvement emerges before projection. Track GAP and 2×2 readouts at S2–S4 after matched warmup and through the end of training to assess whether the block merits further work.
3. **Reduce late-stage capacity while preserving fusion.** Use full V2 as the control. Change S3/S4 widths from 288/512 to 192/384, retaining depth, map geometry, and 96-channel projections. The hypothesis is that fusion quality holds at lower cost because the wide stages account for about 90% of parameters and have weaker GAP probes than Tiny. If the narrower model mainly loses DR3/DR4 performance or QWK, those endpoints justify the additional capacity. The current probes offer little support for widening fusion or increasing global resolution.

Use the commands below to reproduce probes and interventions. Training console output and the probe cache are separate paths.

```powershell
python -B scripts/audit_lens_generations.py
python -B scripts/audit_lens_generations.py v2_39 v2_51 v2_60 --interventions
python -B scripts/report_lens_generations.py --probe --report --bootstrap
```
