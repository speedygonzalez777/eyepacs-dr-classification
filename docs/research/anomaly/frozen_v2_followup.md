# EyePACS — three experiments with the frozen V2 autoencoder

The baseline is `full_512_seed42_01/best_model.pt` from epoch 29. The model has 446,499 parameters. Minimum healthy-validation masked L1 was 0.013171, and final training masked L1 was 0.013359. The four-mask V2 report covers 5,268 validation images with DR prevalence 0.2663. Archived results support comparisons on the same eyes.

| Archived method | ROC-AUC | AP |
| --- | ---: | ---: |
| V2 `mean` | 0.4703 | 0.2582 |
| V2 `top5pct` | 0.4769 | 0.2615 |
| V2 `patch_max` | 0.4945 | 0.2649 |
| V2 `patch_topk` | 0.4912 | 0.2652 |
| V1 `local_knn_top5pct_mean` | 0.5382 | 0.2928 |

Higher scores always indicate greater anomaly. The primary comparisons can use the previously chosen `top5pct` for residuals and `local_knn_top5pct_mean` for kNN. The pilot checks coverage, maps, reproducibility, and compute. Repeated comparisons on the same validation split are exploratory. DR grades apply to whole images. Suspicious structures in maps need separate localization annotations.

## 1. Sensitivity to the retinal border

For each eye, one reconstruction from four masks gives an L1 residual map. All variants share the same map and coverage. The Euclidean distance transform includes background pixels inside the image and a one-pixel background frame around it. The evaluation mask retains pixels farther than 0, 8, 16, 24, or 32 px from background at 512 × 512. The 0 px variant directly uses the four original aggregations. Eroded variants still require at least 50% eligible area in each 32 × 32 window. If none qualify, window scores are missing and available pixel scores are retained.

The report gives, per image and in aggregate, the fraction of excluded FOV pixels and the fraction of the original FOV residual sum removed. It averages both fractions across images and by DR grade. Strong border residuals may reflect anatomy, image quality, or mask geometry. Erosion can also remove true peripheral lesions. This is a sensitivity analysis of image scoring.

**Optic disc.** The repository has no verified localizer. A conservative option for separate validation is to detect major vessels, vote for their convergence point, and accept a single candidate only if its contour and position in the FOV agree. Brightness could support a consistent candidate. Exudates, uneven illumination, blur, and cropping can affect both signals. Before excluding the disc, review overlays on annotated images spanning image quality and DR severity, report errors, and allow abstention on uncertain locations. Disc exclusion and the combined variant were deferred. [Foracchia et al., vessel geometry method](https://pubmed.ncbi.nlm.nih.gov/15493687/)

## 2. Frozen encoder features

- `full_rgb` supplies full RGB with a zero mask channel. This input is outside the masked training distribution. Score cells with full support inside the FOV.
- `masked` uses the training mask sampler. Generate one deterministic mask per eye using the checkpoint seed, image ID, and epoch 0. Window size and target masked fraction come from training state. Reference and validation images use the same procedure. Zero hidden RGB before the first convolution.
- `discrepancy` is an optional variant. Compare features from original RGB and the four-mask reconstruction mosaic, copying original RGB outside the FOV. Both encoder passes use a zero mask channel. Score the mean absolute feature-channel error, aggregated as mean, maximum, and top 5% of cells. The mosaic can introduce seams. This option fits no distribution and builds no bank.

Stage numbering starts at 1. Stage 2 has shape 64 × 128 × 128 and a 19 × 19 px convolutional receptive field. Stage 3 has shape 128 × 64 × 64 and a 43 × 43 px field. Local vectors combine both stages on the stage-3 grid, sampling stage 2 at the exact stage-3 cell centers. Default 3 × 3 pooling gives maximum convolutional support of 59 × 59 px on a stride-8 grid. Exclude cells whose support touches hidden pixels, background, or padding. GroupNorm uses statistics from other positions within the image. Filtering removes direct convolutional contact with the mask, while normalization can still transmit its influence. `masked` evaluates fewer locations than `full_rgb`, particularly affecting maximum and top-5% aggregation. Lesions hidden by the mask can be missed.

By default, each protocol fits a separate reference on the same 250 deterministically selected grade-0 training eyes. It reuses V1 functions for sampling 32 cells per image, channel standardization, L2 normalization, and a bank of up to 4,096 192D vectors. Local scores are the maximum and mean of the largest 5% of neighbor distances (default `k=1`). The global score is Mahalanobis distance with Ledoit–Wolf estimation after averaging stage-3 features across eligible cells. The archived V1 global reference used 18,070 images. Resolution, encoder, cell geometry, and input also differ from V1. Patient pairing supports a ranking comparison without isolating the source of differences.

Images with no eligible cells have missing scores and an explicit count. Comparisons use the intersection of finite scores. Examples show stage-2 and stage-3 activation RMS and a distance or discrepancy map. The report records coverage and masking, actual bank sizes, distance counts, distance matrix chunk size, and peak CUDA process memory measured by PyTorch. On CPU it reports bank size and maximum matrix chunk size without measuring total RSS.

## 3. Paired comparison of 4 and 16 masks

Both runs share the checkpoint, eye order, preprocessing, window size, nominal 25% masking fraction, and aggregation. Each FOV pixel is measured once with 4 masks and four times with 16. The first cycle in the 16-mask schedule is identical to the four-mask run. The existing implementation shifts the grid in later cycles, allowing a comparison between one cycle and the average of four dependent cycles.

The report includes paired ROC-AUC and AP differences, Spearman rank correlation for four aggregations, mean residual, and map MAE, RMSE, and Pearson correlation at matched pixels. The seam metric compares the average residual jump across the original grid line with the mean of two adjacent jumps, requiring all four pixels to lie in the FOV. It measures artifacts aligned with the original grid. Inspect shifted artifacts using paired maps on a shared scale and the difference map. By default, both residual maps and the difference map use a 0 to 0.4 range based on the smoke run. After warmup, timing covers mask generation, inference, map assembly, and scoring. Variant order alternates across batches and timing synchronizes CUDA. File loading, figure writes, and bootstrapping are excluded.

Pass `--baseline-report` to include archived four-mask scores for the exact same eyes, after checking checkpoint SHA-256, epoch, and the full list of eyes, patients, and labels. The historical report lacks per-eye maps, inference times, and AMP records. The current pair records them. Agreement with archived scores is reported separately, including the maximum difference.

## Execution order and PowerShell commands

Run the paired mask pilot first, then the border and feature analyses on the same 128 images. Subset selection uses DR grades and checkpoint seed 42. After reviewing coverage, maps, and cost, run full validation in the same order. The three commands are independent. Each creates a new UTC-timestamped directory by default. An explicit `--output-dir` must point to a new directory under `results/autoencoder_v2/`.

```powershell
# Run this block from the repository root.
$Python = '.\.venv\Scripts\python.exe'
$Eval = 'scripts/evaluate_frozen_v2.py'
$Checkpoint = 'results/autoencoder_v2/full_512_seed42_01/best_model.pt'
$V2Report = 'results/autoencoder_v2/full_512_seed42_01/validation_quick_20261123T215223_240775Z'
$V1Report = 'results/autoencoder_features/ae256_long_seed42'
$Common = @('--checkpoint', $Checkpoint, '--device', 'cuda', '--batch-size', '1', '--pattern-batch-size', '2')

# Validation pilot. Commands can run independently.
& $Python $Eval patterns @Common --max-validation-samples 128 --baseline-report $V2Report
& $Python $Eval border   @Common --max-validation-samples 128
& $Python $Eval features @Common --max-validation-samples 128 --v1-report $V1Report

# Full validation after reviewing the pilot.
& $Python $Eval patterns @Common --max-validation-samples 0 --baseline-report $V2Report
& $Python $Eval border   @Common --max-validation-samples 0
& $Python $Eval features @Common --max-validation-samples 0 --v1-report $V1Report

# Optional feature comparison between original RGB and the mosaic.
& $Python $Eval features @Common --protocol discrepancy --max-validation-samples 128

# Tests for new features and existing scoring and inference paths.
& $Python -B -m unittest -v tests.test_frozen_v2 tests.test_feature_anomaly tests.test_anomaly_scoring tests.test_inpainting_autoencoder.InpaintingInferenceTests
```

## Artifacts and interpretation

| Default folder under `results/autoencoder_v2/frozen_followup/` | Additional artifacts |
| --- | --- |
| `patterns_<UTC>/` | `timings.csv`, 4- and 16-mask maps, and difference maps, with coverage in NPZ |
| `border_<UTC>/` | Excluded fractions, erosion examples, and distance transform in NPZ |
| `features_<UTC>/` | `reference_*_used.csv` for kNN, bank size, compute, and stage maps |

Each `run_config.json` records settings, seeds, checkpoint provenance, and environment versions. `validation_used.csv` lists eyes. `scores.csv` records image scores. `metrics.json` stores ROC-AUC, AP, DR prevalence, statistics by grade 0–4, and AUC for grade 0 against each other grade.

The report defaults to percentile 95% confidence intervals from 1,000 patient bootstrap replicates. Draw both eyes of each patient together, and use the same draw for both variants when computing ROC-AUC and AP differences. Report the valid draw count and skip single-class draws. Comparisons condition on fixed checkpoints, masks, and banks. Intervals are pointwise and unadjusted for multiplicity. Validation results and intervals inform development. Full validation and test were outside the scope of the completed trials.

## Verification on November 24, 2026

The recorded verification passed 33 targeted automated tests, including 11 new ones. CUDA trials executed the three experiments and optional discrepancy variant on the same 8 of 5,268 validation images. Both feature banks used 64 vectors from 8 healthy training images. The mean number of scored cells per eye was 2,272 for full RGB and 248 for masked input. Saved PNG examples and NPZ coverage were verified. Repeating the mask comparison with two loading workers on Windows gave identical results.

Four-mask scores reproduced archived values on the same eyes with maximum absolute difference below `1e-15`. The original `--preset comprehensive` reproduced 16-mask scores. Mean L1 residual was 0.01246 with 4 masks and 0.15749 with 16. On one of the eight images, the four separate cycles measured 0.01875, 0.21738, 0.26365, and 0.29204 with AMP. An FP32 repeat gave similar results. For that eye the difference came mainly from grid-shifted cycles. This is a residual diagnostic on a small sample.

Artifacts are under `results/autoencoder_v2/frozen_followup/smoke_20261124_9b21098a/`. `preservation_audit.json` verifies 310 existing files and the presence of 63 directories. SHA-256 checks cover 270 files, including 14 checkpoints. File metadata was checked for 40 artifacts tied to earlier test evaluations or reconstruction previews.

## Optional 16-mask inference aligned to encoder stride

`--include-stride-aligned` adds a third variant to the paired comparison. Four cycles use offsets `(0, 0)`, `(8, 8)`, `(16, 16)`, and `(24, 24)` in `(y, x)` order. The protocol uses a 32 px grid and four groups per cycle. Each FOV pixel is hidden exactly once per cycle. The first cycle is shared by all three methods. At 512 × 512 with seed 42, both 16-mask variants assign identical group labels to corresponding tiles in each cycle. Original offsets are `(0, 0)`, `(2, 6)`, `(23, 12)`, and `(19, 26)`. Without the flag, the comparison runs the existing 4- and 16-mask variants.

`metrics.json` reports ROC-AUC, AP, and grade-0-vs-each-grade AUC for the four aggregations. All three pair comparisons include paired patient-bootstrap differences, residual map MAE and RMSE, map Pearson correlation, and score Spearman rank correlation. L1 averages absolute RGB residuals over measurements of hidden pixels. Timing covers masking, inference, assembly, and scoring after warmup while rotating variant order. Scores and coverage are written separately to `patterns_4/`, `patterns_16/`, and `patterns_16_aligned/`. The summary, shared maps, and timings live in the parent `patterns_stride_aligned_<UTC>/`.

```powershell
# Run this block from the repository root.
$Python = '.\.venv\Scripts\python.exe'
$Run = 'results/autoencoder_v2/full_512_seed42_01'
$Checkpoint = "$Run/best_model.pt"
$Baseline = "$Run/validation_quick_20261123T215223_240775Z"

# Full paired validation of all three variants.
& $Python -B scripts/evaluate_frozen_v2.py patterns --include-stride-aligned `
  --checkpoint $Checkpoint --baseline-report $Baseline --max-validation-samples 0 --device cuda --num-workers 2

# Full validation of the stride-aligned variant alone using the existing script.
& $Python -B scripts/evaluate_inpainting_autoencoder.py --preset comprehensive --mask-schedule stride-aligned `
  --checkpoint $Checkpoint --max-validation-samples 0 --device cuda --num-workers 2
```

### CUDA pilot, November 25, 2026

The shared sample contained 128 eyes from 128 patients. Grade counts for 0–4 were 94, 9, 19, 3, and 3. DR prevalence was 0.2656. ROC-AUC and AP below use the prespecified `top5pct` score.

| Variant | Mean L1 | ROC-AUC | AP | Time, ms/eye |
| --- | ---: | ---: | ---: | ---: |
| Original 4 | 0.01240 | 0.4991 | 0.3156 | 19.0 |
| Original 16 | 0.16949 | 0.4443 | 0.2902 | 69.0 |
| Stride-aligned 16 | 0.01274 | 0.5044 | 0.3214 | 68.5 |

Mean map MAE between four masks and original 16 was 0.15716 and Pearson correlation was 0.125. For four masks vs. aligned 16, these were 0.00424 and 0.796. The paired `top5pct` ROC-AUC difference for aligned 16 vs. four masks was +0.0053 with a 95% interval of [−0.0238, +0.0321]. Map agreement improved in the pilot. An advantage in DR ranking remains unestablished.

The full pilot is saved under `results/autoencoder_v2/frozen_followup/patterns_stride_aligned_20261125T003741_470544Z/`. Regression tests checked the shared first cycle, identical group assignments in both 16-mask schedules, averaging of hidden-pixel measurements only, and coverage. The recorded result was 20 passing tests and one run on 128 validation images.
