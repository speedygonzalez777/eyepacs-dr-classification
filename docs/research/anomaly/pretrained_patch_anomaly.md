# EyePACS: frozen WideResNet50-2 features and a healthy patch bank

This experiment tests whether pretrained features improve anomaly ranking under matched V2 reference data and scoring. [Earlier V1 and V2 results](../eyepacs_anomaly_research_summary.md)

## Data and methods

`evaluate_pretrained_patch_anomaly.py` checks the label SHA-256 and reconstructs the patient split saved in the V2 configuration. The reference bank uses the same 250 grade-0 training eyes in the same order. The pilot uses the same 128 validation eyes. IDs, patients, labels, and FOV cell counts are matched to the archive. Full validation uses 5,268 eyes with the same 250 reference images. The smoke run deterministically selects 8 reference and 8 validation eyes.

WideResNet50-2 uses TorchVision `IMAGENET1K_V1` weights with SHA-256 verification. It receives 512 × 512 RGB `crop_resize` images with ImageNet channel normalization. Only the channel means and standard deviations are taken from the provided transform specification. Features are extracted through `layer3`. Shapes are 512 × 64 × 64 for `layer2` and 1024 × 32 × 32 for `layer3`. The common grid has stride 8 px, with cell centers aligned through bilinear interpolation and border replication on the coarser grid. Eligibility follows the V2 Full RGB geometry with 59 × 59 px support inside the FOV. This matches evaluated cells without ensuring that WideResNet's entire receptive field stays inside the FOV. [TorchVision weight documentation](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.wide_resnet50_2.html)

| Command | Representation and bank selection |
| --- | --- |
| `--protocol matched --bank-selection random` | Align, concatenate, and spatially average over 3 × 3 using V2 geometry. 1536 local channels. |
| `--protocol patchcore --bank-selection random` | Explicit 3 × 3 neighborhoods on native grids. Adaptive averaging reduces each neighborhood to 512 components per layer. Alignment and concatenation yield 1024 components. |
| `--protocol patchcore --bank-selection coreset` | Same representation. Select farthest candidates in a deterministic 128D projection instead of uniform random sampling. Store the full vectors. |

Sample 32 locations per eye uniformly without replacement from the same eligible cells as V2. Fit channel standardization on 8,000 healthy training candidates and L2-normalize vectors. Select a 4,096-vector bank by random sampling or coreset with seed 42. Compute exact Euclidean 1-NN distances in PyTorch batches and aggregate by maximum, mean, and mean of the top 5% of eligible cells. Pixel maps interpolate measured cells on a common scale. Pixels outside the FOV or without local support are blank. Maps visualize feature distance.

The baseline draws from PatchCore for local neighborhoods, multiscale representation, a healthy reference bank, and coreset reduction. It uses EyePACS instead of MVTec, 512 px inputs, cell-center alignment, a fixed number of cells per image, reduction to 512 components per layer before alignment, V2 normalization, and FOV geometry. Greedy coreset uses one randomly selected starting point and a vector of minimum distances instead of an all-pairs matrix. The pipeline uses PyTorch distances instead of FAISS and omits Gaussian map smoothing. [Roth et al.](https://arxiv.org/abs/2106.08265) · [Aggregation code](https://github.com/amazon-science/patchcore-inspection/blob/main/src/patchcore/patchcore.py) · [Sampler code](https://github.com/amazon-science/patchcore-inspection/blob/main/src/patchcore/sampler.py)

## Pilot results, November 25, 2026

Each variant used 128 eyes with 34 positives and DR prevalence 0.2656. The primary endpoint is grade 0 vs. 1–4. The exploratory endpoint drops 9 grade-1 eyes, leaving 119 eyes and prevalence 0.2101. The table uses local `MAX`, which matches the full-validation V2 reference. Full reports include mean and top-5% aggregation, ROC and PR curves, and score distributions by grade for both endpoints.

| Variant MAX | ROC-AUC | AP | AUC 0 vs 1 | AUC 0 vs 2 | AUC 0 vs 3 | AUC 0 vs 4 | AUC / AP for 0 vs 2–4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Archived V1 | 0.4931 | 0.3037 | 0.6749 | 0.4558 | 0.1489 | 0.5284 | 0.4277 / 0.2326 |
| Archived V2 Full RGB | 0.5447 | 0.2877 | 0.2872 | 0.6669 | 0.4539 | 0.6348 | 0.6374 / 0.2785 |
| WRN with V2 protocol | 0.6568 | 0.4028 | 0.5177 | 0.7144 | 0.6596 | 0.7057 | 0.7068 / 0.3746 |
| PatchCore, random bank | 0.6874 | 0.4371 | 0.6631 | 0.6708 | 0.7305 | 0.8227 | 0.6962 / 0.3461 |
| PatchCore, coreset | 0.6589 | 0.4129 | 0.6253 | 0.6506 | 0.7730 | 0.6986 | 0.6711 / 0.3191 |

For WRN with the V2 protocol versus V2 Full RGB, paired gains were 0.1120 AUC and 0.1151 AP. Patient-bootstrap percentile 95% intervals over 1,000 draws were [−0.0190, 0.2408] and [−0.0145, 0.2603], respectively. Changing to PatchCore aggregation with a random bank increased MAX AUC by 0.0307 [−0.0437, 0.1049]. Changing random selection to coreset changed it by −0.0285 [−0.0835, 0.0284]. For top 5%, AP was 0.4283 for WRN with V2, 0.4631 for random PatchCore, and 0.4777 for coreset. The pilot does not establish a coreset advantage. Grades 3 and 4 had only three images each. The planned full comparison retains MAX and endpoint 0 vs. 1–4 as primary. Other aggregations, 0 vs. 2–4, and coreset remain additional analyses. Matched scoring and data do not isolate architecture, channel count, receptive field, or input normalization.

| Variant | Bank | GPU peak allocated | Reference loading and extraction | Bank fitting | Validation with I/O | Compute per eye |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| WRN with V2 protocol | 4096 × 1536, 24 MiB | 0.234 GiB | 20.0 s | 0.12 s | 10.4 s | 11.1 ms |
| PatchCore, random bank | 4096 × 1024, 16 MiB | 0.304 GiB | 19.8 s | 0.07 s | 10.6 s | 11.5 ms |
| PatchCore, coreset | 4096 × 1024, 16 MiB | 0.304 GiB | 19.7 s | 0.48 s | 10.4 s | 10.5 ms |

Compute time includes batch transfer, extraction, and kNN with CUDA synchronization. Validation time with I/O includes writing five examples. Reports also include peak reserved memory and distance counts. The recorded checks passed 31 tests, including 6 new ones. The CUDA smoke run used 8 healthy references, 8 validation eyes, and 64 bank vectors.

WRN/V2 (`results/pretrained_patch_anomaly/pilot_matched_random_20261125T010924_498628Z`, private archive) · Random PatchCore (`results/pretrained_patch_anomaly/pilot_patchcore_random_20261125T011032_865230Z`, private archive) · Coreset (`results/pretrained_patch_anomaly/pilot_patchcore_coreset_20261125T011140_741506Z`, private archive) · Paired comparison (`results/pretrained_patch_anomaly/pilot_comparison_20261125T011347_624251Z/paired_protocol_comparison.json`, private archive) · Preservation audit (`results/pretrained_patch_anomaly/pilot_comparison_20261125T011347_624251Z/preservation_audit.json`, private archive)

## PowerShell

Default weights are stored under `results/pretrained_weights/` and verified by full SHA-256. Each command creates a new directory under `results/pretrained_patch_anomaly/`, with manifests, `bank.npz`, per-eye results, `metrics.json`, `run_config.json`, and PNG/NPZ examples.

```powershell
# Run this block from the repository root.
$Python = '.\.venv\Scripts\python.exe'
$Eval = 'scripts/evaluate_pretrained_patch_anomaly.py'

# Tests and smoke run
& $Python -B -m unittest -v tests.test_pretrained_patch_anomaly tests.test_feature_anomaly tests.test_frozen_v2
& $Python -B $Eval --scope smoke --device cuda --bank-size 64 --workers 0 --bootstrap-draws 30

# Full validation after pilot review
& $Python -B $Eval --scope full --device cuda --protocol matched --bank-selection random
& $Python -B $Eval --scope full --device cuda --protocol patchcore --bank-selection random

# Additional bank-selection sensitivity analysis
& $Python -B $Eval --scope full --device cuda --protocol patchcore --bank-selection coreset
```
