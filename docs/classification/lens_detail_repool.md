# Can DetailPooling explain the AP drop after DDR pretraining?

[Pretraining](lens_detail_lesions.md) selected epoch 24. The [training history](../../results/classification/pretraining/lens_detail/lens_detail_lesions_ddr/20261213T003248Z-fe652c46/history.csv) shows DDR validation localization macro AP rising from 0.3204 to 0.5400 and MA AP from 0.3527 to 0.4422. The corresponding IDRiD results were 0.5265 and 0.4124. [Transfer to EyePACS](../../results/classification/pretraining/lens_detail/lens_detail_lesions_ddr/20261213T003248Z-fe652c46/transfer.json) through the original pooler reduced AP01 from 0.5180 to 0.2827. AP23 rose by 0.0251, with a 95% interval of [−0.0273, 0.0806].

## Control protocol

- Use the same 21,250 training and 4,626 validation images from `clean_dataset`. Patient disjointness was verified. Both encoders run in `eval()` with gradients disabled only during caching. Readout training uses the cached features without the encoders.
- Both encoders use the same CLAHE 1024 and BF16 path. Cache 16 × 256 pre-`DetailPooling` features and window validity masks per image and encoder. Each cache shard records IDs, grades, patients, window geometry, and source hashes. On the same eight images, the original pooled results matched direct readouts from both encoders bit for bit.
- Train the same `DetailPooling` from scratch with attention, max, and mean pooling, followed by dropout 0.2 and a 256 → 5 linear layer. Total trainable parameters: 231,622. Both variants use verified identical initialization hashes, seed 42, and matched epoch-wise permutations.
- AdamW, LR 0.001 with cosine decay to 0.00005, weight decay 0.01, gradient clipping at 1, batch size 256. Five-class CE plus auxiliary CE computed from the same logits restricted to the true grade pair, with weights 0.5 for 01 and 0.25 for 23. Compare both variants at epoch 20, fixed before training. Best-AP and best-macro-F1 checkpoints are supplementary.
- The direct readout uses five-class argmax and appropriate logit differences for ranking. To control for pooling, repeat the pre-experiment `readout` procedure on the new 256D vectors. Fit standardization on training and use logistic regression with C=0.01 for the five-class task and each pair, without tuning.
- Differences are DDR minus original Detail. The 95% intervals are based on 2,000 paired validation patient draws. The change in AP01 gap uses identical draws across all four conditions. Recall thresholds correspond to 90% and 95% specificity among validation DR0 images.

## Results after 20 epochs

| Metric | Detail epoch 15 | Post-DDR epoch 24 | Difference | 95% CI |
|---|---:|---:|---:|---:|
| AP 01 | 0.5124 | 0.3805 | −0.1320 | −0.1729 to −0.0905 |
| ROC-AUC 01 | 0.8387 | 0.7739 | −0.0647 | −0.0889 to −0.0405 |
| F1 DR1 | 0.3128 | 0.1891 | −0.1237 | −0.1782 to −0.0667 |
| Recall DR1 at 90% | 0.6406 | 0.5000 | −0.1406 | −0.1917 to −0.0889 |
| Recall DR1 at 95% | 0.5719 | 0.3969 | −0.1750 | −0.2370 to −0.1053 |
| AP 23 | 0.5330 | 0.5523 | 0.0193 | −0.0295 to 0.0680 |
| ROC-AUC 23 | 0.8470 | 0.8418 | −0.0052 | −0.0278 to 0.0169 |
| F1 DR3 | 0.3608 | 0.3842 | 0.0234 | −0.0528 to 0.0969 |
| Macro F1 | 0.5365 | 0.5073 | −0.0292 | −0.0548 to −0.0017 |

Of 320 DR1 images, the original encoder made 76 correct decisions and 181 DR1→DR0 errors. After DDR it made 38 correct decisions and 236 such errors. Of 3,381 DR0 images, the variants predicted DR1 for 45 and 22, respectively. Both variants achieved specificity of 90.003% and 95.001% at their ROC operating points. Peak post-DDR AP01 was 0.3835 at epoch 17. Over the final five epochs it ranged from 0.3788 to 0.3835, compared with 0.5105 to 0.5129 for original Detail.

## Linear probes from transfer.json with the new pooler

| Metric | Detail epoch 15 | Post-DDR epoch 24 | Difference | 95% CI |
|---|---:|---:|---:|---:|
| AP 01 | 0.5117 | 0.3835 | −0.1282 | −0.1699 to −0.0865 |
| ROC-AUC 01 | 0.8348 | 0.7733 | −0.0615 | −0.0863 to −0.0369 |
| F1 DR1 | 0.3401 | 0.2062 | −0.1338 | −0.1870 to −0.0768 |
| Recall DR1 at 90% | 0.6406 | 0.4844 | −0.1563 | −0.2035 to −0.1039 |
| Recall DR1 at 95% | 0.5531 | 0.4031 | −0.1500 | −0.2046 to −0.0984 |
| AP 23 | 0.5224 | 0.5392 | 0.0168 | −0.0349 to 0.0668 |
| ROC-AUC 23 | 0.8371 | 0.8276 | −0.0095 | −0.0331 to 0.0158 |
| F1 DR3 | 0.3731 | 0.3568 | −0.0163 | −0.0968 to 0.0702 |
| Macro F1 | 0.5398 | 0.5013 | −0.0386 | −0.0674 to −0.0073 |

| Encoder | Original pooling, AP 01 | New pooling, AP 01 | Change | 95% CI |
|---|---:|---:|---:|---:|
| Detail | 0.5180 | 0.5117 | −0.0063 | −0.0151 to +0.0022 |
| Post-DDR | 0.2827 | 0.3835 | +0.1008 | +0.0618 to +0.1445 |

The encoder gap narrowed from 0.2353 to 0.1282, a reduction of 0.1071 (95% CI [0.0694, 0.1495]), or 45.5% of the original gap. This percentage describes the comparison and does not estimate a causal share.

Refitting the pooler helps after DDR, but post-DDR patch features still perform worse on DR0–DR1 under both readouts. Earlier spatial maps may retain information, and other aggregators remain untested. The original encoder had previously trained on the 01 boundary. The mismatch between DDR localization and EyePACS grading is one possible explanation, which this comparison cannot isolate from domain shift. Both AP23 change intervals include zero. Keep original Detail in the classifier. Limitations include one seed, one pooler, checkpoint selection on reused validation, and no estimate of training variability from the patient bootstrap.

## Artifacts and reproduction

[Detail history](../../results/classification/fine_tuning/lens_detail/lens_detail_5class_repool_detail/20261213T011633Z-511d2c40/history.csv) · [DDR history](../../results/classification/fine_tuning/lens_detail/lens_detail_5class_repool_pretrained/20261213T011633Z-511d2c40/history.csv) · [JSON report](../../runs/lens_detail_patches/20261213T003248Z-fe652c46/comparison/20261213T011633Z-511d2c40/comparison.json) · [Predictions](../../runs/lens_detail_patches/20261213T003248Z-fe652c46/comparison/20261213T011633Z-511d2c40/predictions.csv)

The cache for both variants occupies 849,193,798 bytes. On an RTX 4070 Ti SUPER, training, validation, and checkpoint writes took 9.1 s and 8.8 s, respectively. Reloading `last_checkpoint.pt` verified predictions and both FP32 margins for all 4,626 validation images. Three unit tests cover cache handling, gradients, masking, and a batch without one of the grade pairs.

```powershell
.\.venv\Scripts\python.exe -m src.classification.detail_patch_cache
.\.venv\Scripts\python.exe -m src.classification.train_detail_repool
```

The first command reuses valid existing cache shards. The second creates a new run pair. Use `--resume-id 20261213T011633Z-511d2c40` to resume. Read the saved artifacts directly to inspect existing results.
