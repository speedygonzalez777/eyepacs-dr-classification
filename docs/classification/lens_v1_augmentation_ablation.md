# LensNet V1 Tiny augmentation and oversampling ablation

The 2 × 2 design measures the effect of heavy augmentation, the effect of oversampling, and their interaction on five-grade diabetic retinopathy classification. The four presets are configured and the data pipeline has been verified. Training and evaluation results are pending.

| Arm | Preset | Training augmentation | Training sampling |
|---|---|---|---|
| Baseline | `lens_tiny_5class_aug_ablation_baseline` | Legacy | Uniform shuffle without replacement |
| Oversampling | `lens_tiny_5class_aug_ablation_oversampling` | Legacy | ClassBalancedSampler |
| Heavy Augmentation | `lens_tiny_5class_aug_ablation_heavy` | Heavy | Uniform shuffle without replacement |
| Heavy Augmentation + Oversampling | `lens_tiny_5class_aug_ablation_heavy_oversampling` | Heavy | ClassBalancedSampler |

## Shared training and evaluation

All arms use the archived `lens_tiny_5class_f2` protocol with random initialization at seed 42, unweighted five-grade cross-entropy, AdamW at 0.0003 with weight decay 0.0001, and CUDA BF16. Physical batches contain up to 16 images and the effective batch size is 32. The 512 × 512 RGB inputs use the existing crop → CLAHE → resize PNG cache and ImageNet normalization. Each arm uses the versioned `clean_dataset` patient split. DataLoader workers restart at validation boundaries so that the saved generator state reproduces worker seeds on resume. [Presets](../../src/classification/presets.py) · [Archived reference configuration](../../results/classification/from_scratch/lens_tiny/lens_tiny_5class_f2/20261205T174012Z-8c8c7ede/config.json) · [Split manifest](../../manifests/clean_dataset/manifest.csv)

Each validation interval takes 21,250 training draws, 1,329 physical batches and 665 optimizer steps. The shared trainer flushes the final partial accumulation window of two images in each arm. The original five-interval warmup and cosine schedule run on the same optimizer-step boundaries, including 3,325 warmup steps. Early stopping is disabled to guarantee 79,800 updates and 120 validations per arm. The run history records cumulative `optimizer_steps` at each validation. [Budget calculation](../../src/classification/augmentation_ablation.py) · [Shared trainer](../../src/classification/train_convnext_tiny_5class.py)

Validation uses 4,626 images at their original class frequencies. The shared evaluator reports binary metrics at threshold 0.5 and tunes the binary threshold by maximizing F2 subject to specificity of at least 0.90. The best validation tuned F2 selects `best_model.pt` and its saved threshold. The existing saved-run evaluator applies that threshold to the locked test split when explicitly requested. Test evaluation is a separate step after checkpoint selection. [Shared evaluator](../../src/classification/train_convnext_tiny_5class.py) · [Saved-run evaluation](../../src/classification/saved_run.py)

For the factorial analysis, report validation tuned F2, five-grade macro F1 and QWK at the common final update, alongside each arm's validation-selected checkpoint and locked-test scores. For any one metric measured at a common update, let B, O, H and HO denote the four arms in table order. Report the average heavy augmentation effect `((H − B) + (HO − O)) / 2`, the average oversampling effect `((O − B) + (HO − H)) / 2`, and the interaction `(HO − O) − (H − B)`. A single shared seed controls initialization and provides a within-seed comparison.

## Class-balanced sampling

| Grade | Training images | Draws per full balanced sampling epoch | Unique images verified |
|---|---:|---:|---:|
| DR0 | 15,477 | 15,477 | 15,477 |
| DR1 | 1,535 | 15,477 | 1,535 |
| DR2 | 3,337 | 15,477 | 3,337 |
| DR3 | 535 | 15,477 | 535 |
| DR4 | 366 | 15,477 | 366 |
| Total | 21,250 | 77,385 | 21,250 |

The sampler shuffles the grade slots before batching and fills each grade's slots with successive random permutations of its images. Every image in a grade is used before the next cycle for that grade begins. A partially consumed cycle continues across sampling epoch boundaries. The seed and sampling epoch determine the complete sequence. Duplicated image IDs receive a fresh online augmentation on each fetch. [Sampler](../../src/classification/class_balanced_sampler.py)

For an oversampling arm, the trainer's displayed epoch counts validation intervals. Each interval takes the next 21,250 draws from the balanced stream, including when it crosses a sampling epoch boundary. Exact class equality holds for all 32 complete sampling epochs. The fixed budget ends after 73,680 draws of the 33rd epoch. Total per-grade exposures at seed 42 are 510,016, 510,034, 509,974, 509,991 and 509,985. This final prefix keeps the optimizer budget and validation cadence identical across the four arms.

## Heavy augmentation

Section 3.2 of Islam et al. motivates the geometry and PCA lighting. This experiment uses signed horizontal shear from −20° to +20° as specified for the ablation. Each fetch samples a square crop with side length 85–95% of the input, a uniform rotation of 0–360°, isotropic zoom of 0.77–1.30 and independent horizontal and vertical flips with probability 0.5 each. The crop is taken at a random valid offset. Resizing, shear, rotation, zoom, flips and output-space translation are composed into a bilinear warp with reflected borders. Horizontal and vertical translations are sampled independently in ±25 px on the 512 × 512 canvas. [Islam et al., §3.2](https://arxiv.org/pdf/1812.10595#page=5)

RGB lighting adds `P @ (λ * α)` in [0, 1] RGB units, with independent `α ~ N(0, 0.1²)` along the three eigenvectors. The same vector is added to every pixel before clipping and ImageNet normalization. The fitted covariance uses 1,048,576 pixels on a stride-16 grid from 1,024 uniformly sampled preprocessed training images, with seed 42. The PCA artifact records the split digest and is shared by the two Heavy arms. Augmentation runs in memory during training. [Krizhevsky et al., §4.1](https://proceedings.neurips.cc/paper_files/paper/2012/file/c399862d3b9d6b76c8436e924a68c45b-Paper.pdf#page=5) · [PCA artifact](../../configs/lens_v1_tiny_augmentation_pca.json) · [Implementation](../../src/classification/fundus_augmentation.py)

## Verification and cost

The audit found all 25,876 expected train and validation cache files and disjoint train and validation patient IDs. It verified the full balanced histogram, per-grade coverage, no repeats inside each grade cycle, the complete sequence of 120 validation windows, fresh augmentations on ten training images and identical tensors on ten validation images. Unit checks cover sampler reproducibility and boundaries, transform parameters and pixel geometry, PCA offsets, common initialization, and the shared learning-rate schedule. [Audit script](../../scripts/verify_lens_v1_augmentation_ablation.py) · [Unit tests](../../tests/classification/test_lens_v1_augmentation_ablation.py)

The queue requires 319,200 optimizer steps, 10.20 million training image draws and 2,220,480 validation image evaluations. The median time between the 80 archived V1 F2 TensorBoard entries is 181 s, including validation. Extrapolation gives approximately 6.0 hours per arm and 24.1 hours total on the RTX 4070 Ti SUPER class of hardware. Budget roughly **24–28 hours** for the sequential queue, allowing for worker restarts and cache throughput. A CPU transform-only check on 128 preloaded cache images measured roughly 4.8 ms/image for Legacy and 3.8 ms/image for Heavy. It excluded image decoding and GPU work. Expect roughly 0.5 GB for four copies of the reference-size best and last checkpoints, plus logs and transient checkpoint writes. [Reference run](../../results/classification/from_scratch/lens_tiny/lens_tiny_5class_f2/20261205T174012Z-8c8c7ede/)

## Running the queue

From the repository root in PowerShell, verify the input data and resolve all four presets.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_lens_v1_augmentation_ablation.ps1 -VerifyOnly
```

Run all four arms sequentially.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_lens_v1_augmentation_ablation.ps1
```

The script uses `.venv\Scripts\python.exe` by default, checks native CUDA BF16, and stops at the first failure. The four preset names define separate output roots under `results/classification/from_scratch/lens_tiny/`. All runs in one queue share a generated ID inside their respective roots. Each run commits `config.json`, `history.csv`, `last_checkpoint.pt`, `best_model.pt` and TensorBoard events. Existing run directories are rejected. `-Python` and `-RunId` can set the interpreter and queue ID. [Queue script](../../scripts/run_lens_v1_augmentation_ablation.ps1)

Use the existing CLI to resume an interrupted arm from its last committed interval or to evaluate a completed arm on the locked test split.

```powershell
$run = 'results/classification/from_scratch/lens_tiny/lens_tiny_5class_aug_ablation_baseline/<run-id>'
.\.venv\Scripts\python.exe -B scripts/train_transfer_learning.py --resume $run
.\.venv\Scripts\python.exe -B scripts/train_transfer_learning.py --evaluate-test $run
```

To reproduce the RGB PCA fitting in a new file, run the preflight script with `--fit-pca`.

```powershell
.\.venv\Scripts\python.exe -B scripts/verify_lens_v1_augmentation_ablation.py --fit-pca lens_v1_pca_refit.json
```
