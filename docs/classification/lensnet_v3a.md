# LensNet V3-A and V2 KD audit

## V2 KD checkpoint selection

In run `20261210T221431Z-3a6c6509`, both `best_macro_f1_model.pt` and `best_model.pt` point to epoch **72**, which reached the raw maximum of **0.6054860440**. The patience reference was epoch 61 at 0.6049354393. The gain of 0.0005506047 triggered a checkpoint save while the counter continued to use `min_delta=0.001`. Training stopped at epoch 73 after 12 epochs without a qualifying improvement. The best CE and binary F2 came from epochs 73 and 52, respectively. Checkpoint metadata agrees with the corresponding history rows. [Epochs, metric values, and SHA-256](../../runs/lensnet-v3a/v2-kd-audit/selection.json)

## Validation and representations

CUDA BF16 inference used 4,626 `clean_dataset` validation images from 2,489 patients, with 3,381 / 320 / 730 / 118 / 77 for DR0–DR4. Predicted labels use `argmax`. Macro AP and AUC are one-vs-rest averages. Rebatching in BF16 produces small differences from the history. V2 CE retains selected checkpoints at epochs 39, 51, and 60. The matched-epoch comparison uses **KD 60 and CE 60**.

| Model / selection | Epoch | Macro F1 | QWK | Macro AP | Macro AUC |
|---|---:|---:|---:|---:|---:|
| V2 KD, snapshot | 20 | 0.479 | 0.733 | 0.554 | 0.889 |
| V2 KD, snapshot | 40 | 0.549 | 0.790 | 0.640 | 0.914 |
| V2 KD, snapshot | 60 | 0.593 | 0.805 | 0.648 | 0.921 |
| **V2 KD, best macro F1** | **72** | **0.606** | 0.807 | 0.644 | 0.919 |
| V2 KD, best CE | 73 | 0.605 | 0.819 | 0.644 | 0.922 |
| V2 KD, best binary F2 | 52 | 0.575 | 0.798 | 0.639 | 0.920 |
| V2 CE, best macro F1 | 60 | 0.563 | 0.775 | 0.574 | 0.899 |
| V2 CE, best CE | 39 | 0.537 | 0.757 | 0.590 | 0.897 |
| V2 CE, best binary F2 | 51 | 0.538 | 0.772 | 0.585 | 0.896 |
| Tiny V1 KD, best CE | 72 | 0.565 | 0.797 | 0.630 | 0.917 |
| Tiny V1 KD, best binary F2 | 64 | 0.557 | 0.789 | 0.629 | 0.912 |
| Original Dual-Tiny, best macro F1 | 56 | 0.589 | 0.800 | 0.611 | 0.916 |

### Per-grade metrics and confusion matrices

Cells contain precision / recall / F1 / AP. The primary comparison uses Tiny V1 KD epoch 72, the stronger saved checkpoint in macro F1 and QWK. [Per-grade metrics for all evaluated checkpoints](../../runs/lensnet-v3a/v2-kd-audit/classes.csv)

| Grade | V2 KD 72 | V2 CE 60 | Tiny V1 KD 72 | Dual-Tiny 56 |
|---|---|---|---|---|
| DR0 | 0.901 / 0.969 / 0.933 / 0.958 | 0.890 / 0.969 / 0.927 / 0.946 | 0.892 / 0.977 / 0.933 / 0.956 | 0.902 / 0.964 / 0.932 / 0.956 |
| DR1 | 0.503 / 0.241 / 0.326 / 0.327 | 0.458 / 0.222 / 0.299 / 0.266 | 0.550 / 0.191 / 0.283 / 0.329 | 0.517 / 0.244 / 0.331 / 0.338 |
| DR2 | 0.699 / 0.670 / 0.684 / 0.719 | 0.686 / 0.601 / 0.641 / 0.657 | 0.714 / 0.637 / 0.673 / 0.734 | 0.671 / 0.662 / 0.666 / 0.676 |
| DR3 | 0.517 / 0.381 / 0.439 / 0.496 | 0.461 / 0.347 / 0.396 / 0.399 | 0.475 / 0.322 / 0.384 / 0.482 | 0.529 / 0.390 / 0.449 / 0.471 |
| DR4 | 0.820 / 0.532 / 0.646 / 0.718 | 0.623 / 0.494 / 0.551 / 0.604 | 0.537 / 0.571 / 0.553 / 0.651 | 0.667 / 0.494 / 0.567 / 0.612 |

Rows are ground-truth grades. Entries in each vector follow prediction order DR0–DR4. [Matrices for all checkpoints](../../runs/lensnet-v3a/v2-kd-audit/confusion.json)

| Ground truth | V2 KD 72 | V2 CE 60 | Tiny V1 KD 72 | Dual-Tiny 56 |
|---|---|---|---|---|
| DR0 | 3275 / 37 / 69 / 0 / 0 | 3275 / 27 / 78 / 0 / 1 | 3303 / 18 / 56 / 0 / 4 | 3258 / 30 / 93 / 0 / 0 |
| DR1 | 193 / 77 / 49 / 0 / 1 | 211 / 71 / 37 / 0 / 1 | 208 / 61 / 50 / 0 / 1 | 189 / 78 / 53 / 0 / 0 |
| DR2 | 166 / 37 / 489 / 32 / 6 | 187 / 54 / 439 / 34 / 16 | 189 / 29 / 465 / 30 / 17 | 163 / 43 / 483 / 27 / 14 |
| DR3 | 2 / 1 / 68 / 45 / 2 | 4 / 2 / 66 / 41 / 5 | 1 / 1 / 62 / 38 / 16 | 1 / 0 / 66 / 46 / 5 |
| DR4 | 0 / 1 / 25 / 10 / 41 | 4 / 1 / 20 / 14 / 38 | 1 / 2 / 18 / 12 / 44 | 0 / 0 / 25 / 14 / 38 |

V2 KD's largest F1 gain over V2 CE is for DR4 (+0.095). Dual-Tiny retains slightly higher F1 for DR1 and DR3. V2 KD assigns 193 of 320 DR1 cases to DR0 and 68 of 118 DR3 cases to DR2. DR0–DR1 margin AUC rises from 0.778 to 0.823 versus V2 CE, just below Dual-Tiny's 0.830. DR2–DR3 rises from 0.822 to 0.852, near Dual-Tiny (0.850) and below Tiny V1 KD (0.863). [Adjacent grade pairs](../../runs/lensnet-v3a/v2-kd-audit/adjacent.csv)

### Linear probes

Use the same random unaugmented training sample for all models, with seed 42 and up to 600 images per class (2,701 total). Training and validation patients are disjoint. Frozen features are measured after GAP on S1–S4, after fusion, and immediately before the final linear layer. Fit standardization, PCA48, a second standardization, and balanced logistic regression (`C=0.1`) on training. For Dual-Tiny, stages and fusion come from the global branch. The final embedding combines 192 global features and 128 from the correction head. Together the vectors reconstruct Dual-Tiny's final logits.

| Model / epoch | S1 | S2 | S3 | S4 | S3 + S4 | Fusion | Embedding |
|---|---:|---:|---:|---:|---:|---:|---:|
| V2 KD 20 | 0.326 | 0.401 | 0.454 | 0.442 | 0.463 | 0.511 | 0.510 |
| V2 KD 40 | 0.348 | 0.434 | 0.487 | 0.497 | 0.497 | 0.567 | 0.568 |
| V2 KD 60 | 0.351 | 0.428 | 0.489 | 0.467 | 0.479 | 0.559 | 0.582 |
| V2 KD 72 | 0.349 | 0.425 | 0.491 | 0.483 | 0.490 | 0.553 | 0.584 |
| V2 KD 73 | 0.355 | 0.435 | 0.498 | 0.484 | 0.496 | 0.555 | 0.577 |
| V2 KD 52 | 0.347 | 0.427 | 0.488 | 0.484 | 0.492 | 0.576 | 0.578 |
| V2 CE 60 | 0.338 | 0.398 | 0.457 | 0.447 | 0.452 | 0.521 | 0.546 |
| Tiny V1 KD 72 | 0.318 | 0.439 | 0.535 | 0.542 | 0.555 | 0.562 | 0.569 |
| Tiny V1 KD 64 | 0.327 | 0.435 | 0.526 | 0.541 | 0.552 | 0.556 | 0.567 |
| Dual-Tiny 56 | 0.261 | 0.331 | 0.352 | 0.346 | 0.353 | 0.366 | 0.553 |

The table reports validation probe macro AP. At epoch 60, KD improves V2 before fusion. Gains on S1–S4 are +0.013 / +0.031 / +0.032 / +0.020, with +0.038 at fusion and +0.036 at the embedding. For DR1, S3 AP rises from 0.103 to 0.120, S4 is about 0.090 for both models, and fusion and the embedding improve by +0.052 and +0.038. For DR3, S2 gains +0.097, S3 +0.023, and S4 +0.013, while the final embedding stays around 0.382. KD improved backbone separation in this run, with the largest DR1 gain after fusion. Tiny V1 KD has clearly stronger S3 and S4 probes than V2 KD. V2 KD 72 has higher macro AP at the final embedding. The readouts measure linear separation for this seed and probe protocol. [Probes and per-grade metrics](../../runs/lensnet-v3a/v2-kd-audit/probes.csv) · [AP by grade](../../runs/lensnet-v3a/v2-kd-audit/probe_classes.csv)

At epoch 60, 400 paired patient bootstrap draws give 95% KD–CE macro AP differences of 0.009–0.050 for S2, 0.007–0.055 for S3, 0.012–0.063 for fusion, and 0.008–0.060 for the embedding. S1 and S4 intervals include zero. The final Dual-Tiny probe reaches 0.553 macro AP versus 0.366 for its global fusion. The gain incorporates both the local branch and the correction head. [Bootstrap intervals](../../runs/lensnet-v3a/v2-kd-audit/paired_bootstrap_epoch_60.csv)

KD validation macro AP reaches 0.648 at epoch 60. Macro F1 continues improving through epoch 72, when macro AP is 0.644. The late macro F1 gain reflects better argmax decisions, while probability ranking peaks earlier. The CE-selected checkpoint at epoch 73 has the highest evaluated QWK (0.819).

## Architecture and measured cost

```mermaid
flowchart TD
    x["Block input: B × C × H × W"] --> a["Depthwise 3 × 3, dilation 1"]
    x --> b["Depthwise 5 × 5, dilation 1"]
    x --> c["Depthwise 5 × 5, dilation 2"]
    a --> gate["One 1 × 1 score per branch<br/>FP32 softmax across scales: B × 3 × H × W"]
    b --> gate
    c --> gate
    a --> fuse["Per-position weighted sum<br/>B × C × H × W"]
    b --> fuse
    c --> fuse
    gate --> fuse
    fuse --> transform["Pointwise expansion and projection<br/>Stage-end SE on S2–S4, then stochastic depth"]
    x --> sum["Residual add: B × C × H × W"]
    transform --> sum
```

Each of the 17 blocks applies full-channel depthwise filters `3×3`, `5×5`, and `5×5, d=2` to the same `B×C×H×W` input. Padding 1/2/4 preserves spatial size. The third filter has a 9×9 effective receptive field and 25 learned coefficients per channel. Three `1×1 C→1` projections, one per branch, produce `B×3×H×W` logits. Zero weights and biases initialize each scale to 1/3 at every position. Branch softmax and weighted summation run in FP32 under BF16 AMP. Cast the result to the branch dtype before BN, `1×1` expansion, BN, GELU, `1×1` projection, BN, SE where present in V2, stochastic depth, and residual addition.

V3-A inherits the residual stem, downsampling, widths 64/128/288/512, depths 2/3/8/4, expansion ratios 2/2/3/3, and SE at the ends of S2–S4. Top-down fusion still projects stages to 96 channels, combines GAP and attention pooling, and outputs a 192D vector to the five-class head.

| Module | Parameters V2 | Parameters V3-A | GMAC V2 | GMAC V3-A |
|---|---:|---:|---:|---:|
| S1, 128×128 | 35 968 | 41 734 | 0.573 | 0.673 |
| S2, 64×64 | 210 448 | 227 737 | 0.832 | 0.908 |
| S3, 32×32 | 4 064 580 | 4 168 284 | 4.117 | 4.230 |
| S4, 16×16 | 6 412 864 | 6 505 036 | 1.620 | 1.645 |
| Stem, downsampling, fusion and classifier | 930 888 | 930 888 | 1.098 | 1.098 |
| **Full network** | **11 654 748** | **11 873 679** | **8.240** | **8.554** |

A block with `C` channels adds `45C+3` parameters. Depthwise coefficients increase from 17 to 59 per channel. Gates add `3C+3` parameters and `3CHW` MACs. In total, V3-A adds 218,931 parameters (+1.88%) and 0.315 GMAC (+3.82%). The count includes convolutions, linear layers, attention pooling products, and the length-three weighted sum. Convolutions, linear layers, and attention pooling alone account for 8.534 GMAC in V3-A. Timing captures softmax, other elementwise operations, interpolation, BN, and memory traffic.

## Benchmark and tests

The RTX 4070 Ti SUPER benchmark used PyTorch 2.11.0+cu128, `cudnn.benchmark` disabled, the same CLAHE 512 cache, seed 42, AdamW, BF16, and the epoch-4 KD teacher. Training throughput is the median of three runs of 384 images, excluding the first 64. Inference covers the student forward pass on 512×512 CUDA tensors and reports the median of 40 iterations after 10 warmups. [Measurements and operator profile](../../runs/lensnet-v3a/benchmark.json)

| Measurement | V2 KD | V3-A KD |
|---|---:|---:|
| Physical batch / accumulation | 16 / 2 | 16 / 2 |
| Training, images/s | 125.7 | 65.7 |
| Peak training allocation / reservation, MiB | 4220 / 4472 | 5636 / 5858 |
| Inference, batch 1, ms/batch | 14.78 | 20.92 |
| Inference, batch 16, ms/batch | 22.33 | 44.71 |

Batch size 16 fit in memory, and all parameters had finite, nonzero gradients during the benchmark. Throughput fell by about 48%. GMAC measures arithmetic, while execution time also reflects three full-channel filters, gating operations, and data movement.

A CUDA BF16 smoke run covered two epochs on 37 training and 25 validation images. It was interrupted after the atomic full-state write for epoch 1 and before snapshot publication. The standard `--resume` recovered snapshot publication and completed epoch 2. The check verified six physical batches, four AdamW updates, scheduler state, the frozen teacher, the loss calculation, and strict loading of both snapshots and all four selected checkpoints. [Smoke results](../../runs/lensnet-v3a/smoke-16/smoke_verification.json)

Regression coverage for LensNet, KD, evaluation, console output, and result writing passed 52 tests (33 subtests). The full `tests/classification` run had 117 passes and 3 errors in `retinal_metric`. Those test paths point to missing local archive artifacts under `results/retinal_restoration`, `results/retinal_metric_v3`, and `results/retinal_metric_long`.

## Run instructions and diagnostics

```powershell
$env:EYEPACS_DATASET_ROOT = 'F:/ZPB/dataset/original'
python scripts/train_transfer_learning.py --experiment lens_v3a_tiny_5class_kd
```

The preset uses `clean_dataset`, the crop → CLAHE → resize 512 cache, and V2 KD augmentation. The student starts from random weights. The frozen ConvNeXt-Tiny CLAHE teacher from epoch 4 is pinned by SHA-256. The loss is `0.5 × CE + 0.5 × T² × KL` at `T=3`. AdamW uses LR 0.0003 and weight decay 0.0001, with 10 warmup epochs and cosine decay over a 120-epoch horizon. Early stopping uses patience 12 and `min_delta=0.001`. The shared reporter preserves the metrics and output format of `lens_tiny_5class_kd_f2`.

Runs are written to `results/classification/knowledge_distillation/lens_v3a_tiny/lens_v3a_tiny_5class_kd/<run_id>/`. `last_checkpoint.pt` is the atomic full-epoch state. The selected checkpoints are `best_model.pt`, `best_macro_f1_model.pt`, `best_val_ce_model.pt`, and `best_tuned_f2_model.pt`. Snapshots `epoch_20.pt`, `epoch_40.pt`, and `epoch_60.pt` are written after the corresponding epochs. Resume with `python scripts/train_transfer_learning.py --resume <run_dir>`.

```powershell
python scripts/diagnose_lens_v3a.py --checkpoint <run_dir>/best_macro_f1_model.pt --output <run_dir>/scale_diagnostics.json --per-grade 32 --gradients
```

Diagnostics aggregate weight histograms, mean branch shares, spatial and between-image variance, entropy, argmax frequency, and the share of positions with weight below 0.01 online. They also report activation RMS and optionally gradient RMS for branch outputs, depthwise kernels, and gates. Weight statistics are available by block, stage, and grade DR0–DR4. `--uniform` sets all branch weights to 1/3 on the same checkpoint, also available via `set_uniform_scales()`. Diagnostics do not save activation maps and are not run during training.

On the epoch-2 smoke snapshot, the adaptive readout showed small spatial variation and 204 finite, nonzero gradient RMS statistics. In uniform mode, each branch had mean weight 1/3, zero variation, and normalized entropy 1. [Adaptive diagnostics](../../runs/lensnet-v3a/scale-adaptive-smoke.json) · [Uniform diagnostics](../../runs/lensnet-v3a/scale-uniform-smoke.json)

## Reproducing measurements

```powershell
python scripts/benchmark_lens_v2.py --experiment lens_v2_tiny_5class_kd --experiment lens_v3a_tiny_5class_kd --batch-size 16 --inference --repeats 3 --output runs/lensnet-v3a/benchmark.json
python scripts/smoke_lens_v2_kd.py --experiment lens_v3a_tiny_5class_kd --output runs/lensnet-v3a/smoke-recheck
python scripts/compare_lens_v2_kd.py --v2-kd-run results/classification/knowledge_distillation/lens_v2_tiny/lens_v2_tiny_5class_kd/20261210T221431Z-3a6c6509 --output runs/lensnet-v3a/v2-kd-audit --bootstrap
```
