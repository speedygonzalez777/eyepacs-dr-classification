# Detail before 256D projection: do MA features help on EyePACS?

After DDR pretraining, local responses help the post-DDR Detail branch. DR0–DR1 AP rises from 0.3835 to 0.4136 with a lightweight head and to 0.4421 with the pretrained head. Original Detail remains stronger, and adding these features to V4 shows no convincing improvement.

## Representation controls

The references are [DDR pretraining](lens_detail_lesions.md) and the [re-pooling control](lens_detail_repool.md). Use only the original patient-disjoint `clean_dataset` training split (21,250 images, 11,469 patients) and validation split (4,626 images, 2,489 patients). Both encoders use the same CLAHE 1024 images and 16 windows of 288 × 288 pixels, with weights from epoch 15 for Detail and epoch 24 for DDR. Encoders are frozen. Mask supervision is kept separate from the EyePACS readout.

Each encoder received three independent MA probes with the same initializations, DDR masks, and patches. The probes have separate weights and do not backpropagate through the encoder. Each variant has 107,859 trainable parameters. Seed 42, AdamW, 0.002 LR with cosine decay to 0.0002, weight decay 0.01, batch size 128, and 6 × 4,096 patches. Evaluate the fixed final epoch. Sampling and augmentation follow pretraining. Training uses the 314 DDR training images annotated for MA. Validation uses 129 DDR images and 2,064 patches, 982 with MA. AP is conditional on images with a positive mask.

1. **Spatial map.** Five encoder levels, 1 × 1 projections to 16 channels, GroupNorm, sum at quarter resolution, a 3 × 3 convolution, GELU, and one MA logit. Use masked focal loss. Patch-presence AP uses the maximum over the map. Cell-level AP uses only non-overlapping window interiors.
2. **Before projection.** The original 1232D vector of means and maxima from all five stages. Predict MA presence with parameter-free LayerNorm, 64 hidden units, GELU, dropout 0.1, a linear logit, and BCE.
3. **After projection.** Apply the same type of presence readout to the 256D vector.

| Encoder | Cell-level MA localization AP | Map-based presence AP | AP from 1232D | AP from 256D |
|---|---:|---:|---:|---:|
| Detail | 0.4088 | 0.9046 | 0.9062 | 0.9021 |
| Post-DDR | 0.4100 | 0.9106 | 0.8892 | 0.8809 |

A further control reproduces the original DDR pretraining branches. The MA map channel and MA-presence logit matched the full forward pass on 16 patches (maximum error 0). That head trained longer, jointly with the encoder and on four lesion types. The 32-channel vector at the MA peak may encode other lesions as well.

## Aggregation

Assign cells in overlapping patches to the nearest window based on their centers. Exclude cells outside the field-of-view mask. Retain the highest MA logit per window. Each image gets five statistics: means of its top 1, 2, 4, 8, and 16 scores, capped by the number of valid windows. Aggregate both presence-probe scores the same way. The context variant appends a local feature vector at the maximum before the final 1 × 1 convolution. Average vectors from the four strongest windows using softmax weights over their peak scores. The result has 21 or 37 values. The dimensionality-matched control uses spatial averages in place of local maxima and context.

Replay the `readout` procedure for each feature set. Fit standardization and logistic regression (C=0.01) on training. Use argmax for five-class predictions and separate probes for the grade pairs. AP01 and recall use DR0/DR1 only. DR1 F1 includes all five classes. Standalone MA probes provide little information about the other classes, so their five-class results are diagnostic.

## EyePACS readout

| Variant | AP 01 | F1 DR1 | R@90 | R@95 | AP 23 | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Detail, MA from 256D | 0.4600 | 0.0843 | 0.6094 | 0.5469 | 0.4091 | 0.3625 |
| Detail, MA from 1232D | 0.4856 | 0.1138 | 0.6094 | 0.5344 | 0.4101 | 0.3772 |
| Detail, MA peaks | 0.4492 | 0.1237 | 0.6125 | 0.5344 | 0.3972 | 0.3804 |
| DDR, MA from 256D | 0.2451 | 0.0000 | 0.4125 | 0.2406 | 0.4475 | 0.3261 |
| DDR, MA from 1232D | 0.2383 | 0.0000 | 0.3844 | 0.2500 | 0.4111 | 0.3259 |
| DDR, spatial mean | 0.1148 | 0.0000 | 0.1531 | 0.0938 | 0.3950 | 0.2270 |
| DDR, MA peaks | 0.3246 | 0.0184 | 0.4719 | 0.3250 | 0.3994 | 0.3255 |
| DDR, peaks and context | 0.3539 | 0.0651 | 0.4906 | 0.3469 | 0.4102 | 0.3433 |
| Pretrained head, peaks and context | 0.3916 | 0.1099 | 0.5500 | 0.4188 | 0.4287 | 0.4024 |

For post-DDR features, substituting peaks for MA presence readouts improved AP01 by +0.0795 [0.0429, 0.1120] relative to 256D and +0.0863 [0.0535, 0.1155] relative to 1232D. For the original Detail, the difference relative to 256D was −0.0107 [−0.0413, 0.0154]. Original Detail peaks exceed DDR peaks by 0.1246 AP01 despite similar localization AP on DDR validation.

## Primary control: added signal with pooling fixed

Load both epoch-20 heads from the completed re-pooling runs. Compare each 256D whole-image readout with the same readout augmented by the listed features. Verify reference labels and margins, IDs, and cache hashes before comparison.

| Variant | AP 01 | F1 DR1 | R@90 | R@95 | AP 23 | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Original Detail, new pooler | 0.5117 | 0.3401 | 0.6406 | 0.5531 | 0.5224 | 0.5398 |
| Original Detail + own MA context | 0.5100 | 0.3327 | 0.6375 | 0.5437 | 0.5219 | 0.5330 |
| DDR, new pooler | 0.3835 | 0.2062 | 0.4844 | 0.4031 | 0.5392 | 0.5013 |
| DDR + MA from 256D | 0.3842 | 0.1981 | 0.4844 | 0.4031 | 0.5399 | 0.5000 |
| DDR + MA from 1232D | 0.3870 | 0.1946 | 0.4813 | 0.4063 | 0.5391 | 0.4993 |
| DDR + peaks | 0.4091 | 0.2158 | 0.5219 | 0.4344 | 0.5381 | 0.5083 |
| DDR + means, 21D | 0.3877 | 0.2024 | 0.4875 | 0.4063 | 0.5427 | 0.5003 |
| DDR + peaks and context, 21D | 0.4136 | 0.2389 | 0.5313 | 0.4437 | 0.5382 | 0.5048 |
| DDR + means, 37D | 0.3841 | 0.1907 | 0.4875 | 0.4063 | 0.5456 | 0.5054 |
| DDR + pretrained peaks | 0.4159 | 0.2378 | 0.5500 | 0.4469 | 0.5364 | 0.5119 |
| DDR + pretrained context, 37D | 0.4421 | 0.2318 | 0.5687 | 0.4813 | 0.5345 | 0.5063 |

- Peaks outperform appending the same number of 256D features after DDR. ΔAP01 is +0.0248 [0.0111, 0.0384]. The 21D context beats dimensionality-matched averages by +0.0259 [0.0083, 0.0441].
- Compared with each encoder's own pooler, 21D context changes AP01 by +0.0301 [0.0122, 0.0484] for DDR and −0.0017 [−0.0065, 0.0038] for original Detail. The difference in gains is +0.0318 [0.0115, 0.0519].
- The 37D context improves AP01 by +0.0586 [0.0350, 0.0830] over DDR's own pooler. Recall at 90% and 95% specificity improves by 0.0844 and 0.0781. DR1 F1 changes by +0.0256 [−0.0128, 0.0621] and macro F1 by +0.0050 [−0.0096, 0.0180]. Correct DR1 decisions rise from 43 to 51 out of 320. DR0→DR1 errors rise from 28 to 39.
- Bypassing compression recovers some post-DDR signal. This comparison does not isolate irreversible loss in the linear projection. Map probes use local supervision, while presence probes use window-level labels. The remaining gap may reflect the encoder, domain differences, or the readout.

## Complementarity with original Detail and V4

For original Detail, append features before logistic regression. For frozen V4 split (seed 42, epoch 12, `20261212T211602Z-de2114cc`), fit only a linear correction to the 01 margin on training DR0/DR1, with L2 regularization, C=0.01, and no intercept. Preserve the joint probability mass of DR0 and DR1, which holds AP23 constant by construction. Verify the cache against the checkpoint. V4 image_split epoch 10, selected by macro F1 on the same manifest, serves as a historical reference. The correction uses the frozen V4 split instead.

| Variant | AP 01 | F1 DR1 | R@90 | R@95 | AP 23 | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Original Detail | 0.5180 | 0.3121 | 0.6344 | 0.5656 | 0.5206 | 0.5245 |
| Detail + own context | 0.5198 | 0.3029 | 0.6344 | 0.5563 | 0.5222 | 0.5264 |
| Detail + DDR context 21D | 0.5199 | 0.3064 | 0.6344 | 0.5625 | 0.5242 | 0.5186 |
| Detail + DDR context 37D | 0.5091 | 0.3035 | 0.6344 | 0.5563 | 0.5219 | 0.5272 |
| V4 split | 0.5178 | 0.3701 | 0.6375 | 0.5531 | 0.4625 | 0.6120 |
| V4 + own peaks | 0.5197 | 0.3684 | 0.6375 | 0.5531 | 0.4625 | 0.6117 |
| V4 + own context | 0.5183 | 0.3565 | 0.6406 | 0.5687 | 0.4625 | 0.6091 |
| V4 + DDR peaks | 0.5191 | 0.3677 | 0.6375 | 0.5500 | 0.4625 | 0.6116 |
| V4 + DDR context 21D | 0.5218 | 0.3708 | 0.6438 | 0.5563 | 0.4625 | 0.6123 |
| V4 + DDR context 37D | 0.5092 | 0.3616 | 0.6375 | 0.5594 | 0.4625 | 0.6105 |
| V4 image_split epoch 10 | 0.5141 | 0.3665 | 0.6344 | 0.5500 | 0.4765 | 0.6118 |

Adding 21D DDR context to Detail changes AP01 by +0.0019 [−0.0023, 0.0064]. For V4, the largest observed AP01 gain is +0.0039 [−0.0014, 0.0096], also with 21D DDR context. Macro F1 changes by +0.0003 [−0.0017, 0.0024]. The 37D variant decreases V4 AP01 by 0.0087 [−0.0210, 0.0019]. Adding DDR features to original Detail or V4 would require a second encoder at inference.

The 95% intervals use the same 2,000 draws over 2,489 validation patients. Each draw refits specificity thresholds and handles ties as groups. These are pointwise intervals for fixed models. They exclude effects from repeated validation selection, multiple comparisons, and training variability. The extra re-pooling control was evaluated after inspecting the standalone probes.

## Compute cost and decision

On an RTX 4070 Ti SUPER with GPU-resident BF16 inputs at batch size 8, the benchmark used the median of three series of 16 passes after warmup. Each pair shares one encoder. Timing includes patch extraction, encoding, pooling, and MA aggregation and excludes file loading and the final logistic regression. Additional parameters cover the map branch without auxiliary probes.

| Variant | Additional parameters | Baseline ms/batch | With maps ms/batch | Overhead |
|---|---:|---:|---:|---:|
| Original Detail, 5 features | 12 369 | 26.45 | 32.54 | 23.0% |
| DDR, 21 features | 12 369 | 26.36 | 32.61 | 23.7% |
| DDR, 37 features | 29 444 | 26.34 | 38.01 | 44.3% |

Keep original Detail. A future multitask experiment should start from its original weights and shared maps. At the same update budget, compare classification alone with classification plus auxiliary localization. Measure the effect of supervision after removing the auxiliary head and the separate contribution of the 21D readout. Proceed if EyePACS AP01 and recall improve without material regression in DR1 F1 or macro F1. Joint training had not started at the time of this report.

## Artifacts

[Detail probe history](../../results/classification/pretraining/lens_detail/lens_detail_ma_probe_detail/20261213T142712Z-a2e3143a/history.csv) · [DDR probe history](../../results/classification/pretraining/lens_detail/lens_detail_ma_probe_pretrained/20261213T142712Z-a2e3143a/history.csv) · [Results and intervals](../../runs/lens_detail_patches/20261213T003248Z-fe652c46/spatial/20261213T142712Z-a2e3143a/comparison.json) · [CSV summary](../../runs/lens_detail_patches/20261213T003248Z-fe652c46/spatial/20261213T142712Z-a2e3143a/metrics.csv) · [Control using each encoder's own pooler](../../runs/lens_detail_patches/20261213T003248Z-fe652c46/spatial/20261213T142712Z-a2e3143a/control.json) · [Predictions](../../runs/lens_detail_patches/20261213T003248Z-fe652c46/spatial/20261213T142712Z-a2e3143a/predictions.csv) · [Control predictions](../../runs/lens_detail_patches/20261213T003248Z-fe652c46/spatial/20261213T142712Z-a2e3143a/control_predictions.csv)

The cache contains entries for both encoders and the pretrained head, totaling 14 files and 231.5 MB. Use `python -m src.classification.detail_spatial` to create fresh probes and `--resume-id` to resume. With existing weights and cache, use the commands below from the repository root to reproduce the readout.

```powershell
$py = '.\.venv\Scripts\python.exe'
$id = '20261213T142712Z-a2e3143a'
& $py -m src.classification.detail_spatial_cache $id
& $py -m src.classification.eval_detail_spatial $id
& $py -m src.classification.detail_spatial_control $id
& $py scripts/benchmark_detail_spatial.py $id --context pretrained
& $py scripts/benchmark_detail_spatial.py $id --context decoder
& $py -m unittest discover -s tests/classification -p test_detail_spatial.py
```
