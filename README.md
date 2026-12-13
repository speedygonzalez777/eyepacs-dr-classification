# EyePACS DR Classification

Binary diabetic retinopathy classification on EyePACS fundus images:

- `0 = no DR`
- `1 = DR`

The current training pipeline uses a patient-level split, selectable transfer-learning models, and selectable preprocessing variants for comparing image preparation strategies.

[EyePACS research knowledge base](docs/research/README.md) covers the project-wide experiment registry, evaluation protocols, findings, decisions and roadmap. [Classification documentation](docs/classification/README.md) indexes implementation details and audit reports.

## Project structure

| Location | Contents |
| --- | --- |
| `scripts/` | Command-line entry points. Run the commands below from the repository root. |
| `src/data/` | Image preprocessing, cleaning, quality filters and patient splits. |
| `src/classification/` | Transfer learning, five-grade classification, DINOv3 linear probe and supervised retinal metric learning. |
| `src/autoencoders/` | Reconstruction, inpainting and retinal restoration. |
| `src/anomaly/` | Residual, frozen-feature and patch-based anomaly scoring. |
| `manifests/`, `metadata/eyeq/` | Versioned rosters, filtering decisions, train-evaluation sample and upstream EyeQ annotations. |
| `tests/`, `notebooks/` | Tests grouped by domain, exploratory analysis and preprocessing examples. |

## Environment

Recommended:

- Windows or Linux with Python 3.12-compatible PyTorch environment.
- NVIDIA GPU with CUDA for practical ConvNeXt-Large training.
- Enough disk space for EyePACS images and local training outputs.

Create and activate a local virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Check PyTorch and CUDA:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Dataset Paths

The training script resolves the dataset relative to the project directory:

```python
DATASET_ROOT = PROJECT_ROOT / "dataset" / "original"
LABELS_CSV = DATASET_ROOT / "trainLabels.csv"
IMAGES_DIR = DATASET_ROOT / "train"
```

Place the data in:

```text
dataset/original/trainLabels.csv
dataset/original/train/
```

Download the Kaggle dataset into this layout from the project root:

```powershell
python -m pip install kagglehub
python scripts/download_dataset.py
```

KaggleHub downloads directly to `dataset/kagglehub_download` on the project
drive. The script then moves the labels and JPEG images (including files inside
ZIP archives) into `dataset/original`, which is the location used by the
training scripts. If `dataset/original` is already complete, the script exits
without downloading again. Kaggle authentication and acceptance of the
dataset's terms may be required.

To use a dataset stored elsewhere, set `EYEPACS_DATASET_ROOT` to the directory that contains `trainLabels.csv` and `train/`. Transfer learning, DINOv3 and the train-only quality filters share this setting.

```powershell
$env:EYEPACS_DATASET_ROOT = 'F:/ZPB/dataset/original'
```

Image files use the EyePACS filenames from `trainLabels.csv`, with `.jpeg` appended by the dataset loader.

## Transfer-Learning Models

Set `model_name` in `DEFAULT_CONFIG` in `src/classification/presets.py` to one of the supported values:

```python
model_name="convnext_large"
model_name="convnext_base"
model_name="swin_v2_tiny"
model_name="convnext_tiny"
model_name="efficientnet_b3"
```

Available models:

- ConvNeXt-Large: large ImageNet-pretrained baseline.
- ConvNeXt-Base: smaller ConvNeXt variant for comparison.
- SwinV2-Tiny: smaller modern transformer architecture.
- ConvNeXt-Tiny: binary and five-grade experiments.
- EfficientNet-B3: full and partial fine-tuning experiments.

Full fine-tuning is the default. The script also supports partial fine-tuning for ConvNeXt-Large and the ConvNeXt-Base experiments below.

## Cleaned Dataset

Build the cleaned dataset from the original Kaggle images in `dataset/original/train`:

```powershell
python scripts/prepare_dataset.py
```

It writes `dataset/clean_768/images/` (cropped, 768x768) and `dataset/clean_768/labels.csv`, and never modifies the originals. Which images are kept is defined by `manifests/clean_dataset/manifest.csv`: 30,484 of 35,126 images remain after removing those with poor quality (EyeQ labels, a quality model and manual review).

For training, use `dataset/clean_768/images` and `dataset/clean_768/labels.csv`, and take the train/val/test split from the `split` column instead of splitting again.

## Preprocessing Variants

Set `preprocessing` in `DEFAULT_CONFIG` to one of the supported values:

```python
preprocessing="crop_resize"
preprocessing="crop_ben_resize"
preprocessing="crop_clahe_resize"
preprocessing="crop_greenben_resize"
```

The default entry point uses `RUN_NAME` as the experiment name and generates a new run ID. Named experiments also accept `--run-id` and refuse to reuse an existing run directory. The category comes from the effective training method, which is shown with the destination in `--dry-run`.

Classification results use `results/classification/<category>/<model>/<experiment>/<run_id>/`. The available categories are `from_scratch`, `transfer_learning`, `knowledge_distillation`, `fine_tuning`, and `hierarchy`. See the [migration report](docs/classification/result_migration/README.md) for the category rules, historic paths, and resume verification.

## Training

Default training settings when no command-line option is supplied:

- Model: ConvNeXt-Large pretrained on ImageNet.
- Preprocessing: `crop_clahe_resize`.
- Image size: `512`.
- Batch size: configured in `src/classification/presets.py`.
- Epochs: `30`.
- Loss: `BCEWithLogitsLoss`.
- Optimizer: `AdamW`.
- Split: patient-level train/validation/test split from `src/data/splits.py`.

The archived default run already occupies the default output path. Choose an unused RUN_NAME in src/classification/presets.py before running the default training command.

```powershell
python scripts/train_transfer_learning.py
```

## ConvNeXt-Base overfitting experiments

From the project root, run each variant separately:

```powershell
python scripts/train_transfer_learning.py --experiment base_baseline
python scripts/train_transfer_learning.py --experiment base_scheduler
python scripts/train_transfer_learning.py --experiment base_unfreeze
python scripts/train_transfer_learning.py --experiment base_scheduler_unfreeze
```

All four use ImageNet weights, CLAHE at 512 × 512, the same patient split, seeds and DataLoader settings, the same train augmentations, batch size 15, and AdamW with initial LR `1e-4` and weight decay `1e-4`. The classifier has no extra dropout.

- `base_baseline` reproduces the historical Base settings with full fine-tuning from epoch 1 and a constant LR.
- `base_scheduler` fine-tunes all layers from epoch 1 and halves LR after three epochs without a validation ROC-AUC improvement greater than `0.001`. The scheduler uses a one-epoch cooldown and a minimum LR of `1e-6`.
- `base_unfreeze` uses a constant LR and trains the classifier in epochs 1–2, adds stage 4 in epochs 3–5, adds stage 3 in epochs 6–8, then trains the entire model from epoch 9.
- `base_scheduler_unfreeze` uses both techniques with the same settings.

Every epoch is eligible for the selected checkpoint. The monitor is validation ROC-AUC for Base, validation loss for binary Tiny and validation binary BCE for five-grade Tiny. The current preset stops after four epochs without improvement once full fine-tuning begins. The first epoch counted for gradual unfreezing is epoch 9. The archived scheduler runs record their historical patience of eight in `config.json`.

Each run creates `results/classification/transfer_learning/<architecture>/<variant>/<run_id>/` with its effective `config.json`, best checkpoint by validation ROC-AUC, `history.csv`, and TensorBoard logs. The history includes the LR, the number of trainable parameters, and whether early stopping is active for each epoch. Compare validation ROC-AUC and the validation loss curves to the historical Base run in `convnext_base_crop_clahe_resize/legacy`.

Once a run is selected on validation, evaluate its best checkpoint on the saved test split:

```powershell
python scripts/train_transfer_learning.py --evaluate-test results/classification/transfer_learning/convnext_base/base_scheduler/<run_id>
```

Replace `<run_id>` with the actual directory name and use the selected variant's path. This writes `test_results.csv` with the checkpoint epoch and run ID.

## EfficientNet-B3 partial fine-tuning

Run from the project root:

```powershell
python scripts/train_transfer_learning.py --experiment efficientnet_b3_partial
```

The model starts with ImageNet weights and uses the existing patient-level split, 512×512 CLAHE preprocessing, train-only augmentations, and binary DR metrics. Training uses classifier dropout `0.3`, batch size 15, AdamW, CUDA FP16 AMP, and cuDNN benchmarking.

Epochs 1 and 2 train the classifier at `1e-4`. Starting at epoch 3, the last individual MBConv block and final convolution also train at `1e-5`. Frozen layers stay in evaluation mode so their BatchNorm statistics stay fixed. Every epoch can produce the selected checkpoint. The monitor is validation ROC-AUC for Base, validation loss for binary Tiny and validation binary BCE for five-grade Tiny. Early stopping counts four epochs without improvement, starting at epoch 3.

Each run writes `config.json`, `best_model.pt`, `history.csv`, and TensorBoard logs under `results/classification/transfer_learning/efficientnet_b3/efficientnet_b3_partial/<run_id>/`. Use `--evaluate-test RUN_DIR` with a selected run directory to evaluate its best checkpoint on the saved test split.

## EfficientNet-B3 full fine-tuning

Run from the project root:

```powershell
python scripts/train_transfer_learning.py --experiment efficientnet_b3_full
```

All backbone layers train from epoch 1 at `1e-5` and the classifier trains at `1e-4`. The experiment shares the partial variant's ImageNet initialization, data pipeline, classifier dropout, batch size and AdamW weight decay. Early stopping monitors validation ROC-AUC from epoch 1 with patience 4, up to 30 epochs. Learning rates are constant. Each run saves its configuration, split identity, best checkpoint, history and TensorBoard logs under `results/classification/transfer_learning/efficientnet_b3/efficientnet_b3_full/<run_id>/`.

Evaluation now computes sigmoid probabilities in FP32. Earlier CUDA AMP runs computed the sigmoid in FP16, which could introduce extra ties in ROC-AUC and average precision.

The full B3 experiment also runs the validation and test forward pass in FP32. In a replay of epoch 1, the expansion convolution in the final MBConv stage exceeded the FP16 range for `669_right.jpeg` before the sigmoid. Training uses AMP FP16. Numerical failures are recorded in the run's `numerics.jsonl` with one-based epoch and batch numbers, the stage, and image filenames. Backward overflows handled by GradScaler are recorded separately from fatal forward or model-state errors.

## ConvNeXt-Tiny regularized

Run `python scripts/train_transfer_learning.py --experiment convnext_tiny_regularized` from the project root. The run fine-tunes all layers with CUDA BF16, a classifier dropout of 0.3 and constant AdamW learning rates of `1e-5` for the backbone and `1e-4` for the classifier.

Each new minimum validation BCE saves a checkpoint. Early stopping uses patience 4 and a minimum improvement of 0.001. Each epoch also records `train_eval_loss` in evaluation mode on the same 1024 unaugmented training images, sampled proportionally by DR grade with seed 42. The ordered image list is versioned at `manifests/train_eval/convnext_tiny_seed42.csv`.

## ConvNeXt-Tiny partial fine-tuning

Run `python scripts/train_transfer_learning.py --experiment convnext_tiny_partial` from the project root. This run starts from ImageNet weights and trains only `features[7]` and the classifier. Earlier stages stay in evaluation mode during training, disabling their stochastic depth. Data, optimizer settings, BF16, checkpoint selection and early stopping match `convnext_tiny_regularized`.

Each run under `results/classification/transfer_learning/convnext_tiny/convnext_tiny_partial/<run_id>/` records the trainable parameter count and `val_minus_train_eval_loss` in its history and TensorBoard logs. A positive gap means validation loss is higher than evaluation-mode loss on the fixed 1024-image training sample.

## ConvNeXt-Tiny five-grade training

New runs in the shared five-grade trainer save `last_checkpoint.pt` after each completed epoch.
Run `python scripts/train_transfer_learning.py --resume <run-directory>` with the same run directory
to continue with the recorded optimizer, scheduler and early-stopping state. If the first epoch was
interrupted, resume starts it again. The checkpoint also stores the run configuration so that resume
can restore a missing or unreadable `config.json`.

Run `python scripts/train_transfer_learning.py --experiment convnext_tiny_5class` from the project root. Each run uses the versioned [patient split](manifests/original/split.csv) and fine-tunes ImageNet weights using unweighted five-class cross-entropy on grades 0–4. Validation uses the existing binary metrics at threshold 0.5, with the DR score given by the summed softmax probabilities of grades 1–4.

`train_5class_ce` and `val_5class_ce` measure grade prediction. The checkpoint and early stopping monitor `val_binary_bce`, computed in FP32 from the aggregated binary logit. History, TensorBoard events, configuration and best checkpoint are stored under `results/classification/transfer_learning/convnext_tiny/convnext_tiny_5class/<run_id>/`.

### ImageNet five-grade experiments

Run these commands from the repository root with the project environment active.
Set `EYEPACS_DATASET_ROOT` to the directory containing `trainLabels.csv` and `train/`.

```powershell
python scripts/train_transfer_learning.py --experiment efficientnetv2_b3_5class
python scripts/train_transfer_learning.py --experiment convnextv2_pico_5class
python scripts/train_transfer_learning.py --experiment convnextv2_atto_5class
python scripts/train_transfer_learning.py --experiment mobilevit_s_5class
python scripts/train_transfer_learning.py --experiment mobilenetv3_large_5class
```

All five use the `clean_dataset` roster, crop + CLAHE + resize to 512, batch size 32,
ImageNet initialization and full fine-tuning with BF16. AdamW uses backbone LR
1e-5, final classifier LR 1e-4 and weight decay 0.01. Classifier dropout is 0.3.
The existing five-grade loop trains with unweighted cross-entropy and selects
the lowest validation binary BCE. Early stopping uses patience 4 and minimum
improvement 0.001, with a 30-epoch limit.

| Model | timm ImageNet-1k weights | Parameters (1 logit / 5 logits) |
| --- | --- | ---: |
| EfficientNetV2-B3 | `tf_efficientnetv2_b3.in1k` | 12,822,943 / 12,829,091 |
| ConvNeXtV2-Pico | `convnextv2_pico.fcmae_ft_in1k` | 8,553,793 / 8,555,845 |
| ConvNeXtV2-Atto | `convnextv2_atto.fcmae_ft_in1k` | 3,387,721 / 3,389,005 |
| MobileViT-S | `mobilevit_s.cvnets_in1k` | 4,938,273 / 4,940,837 |
| MobileNetV3-Large | `mobilenetv3_large_100.ra_in1k` | 4,203,313 / 4,208,437 |

Append `--no-clahe` for crop + resize, `--dataset original` or
`--dataset eyeq_automorph` to change the roster, and `--random-init` to initialize
without ImageNet weights. Replace the suffix `_5class` with `_binary` to use
the existing single-logit binary training and evaluation protocol.
The selected weight identifier, preprocessing and roster are recorded in each run.

### LENS-Net five-grade experiments

LENS-Nano, LENS-Tiny and LENS-Base share a progressive stem, four residual stages
and a five-logit classifier. The default head pools all four stages and learns
two spatial attention maps in each of the first two stages.

```powershell
python scripts/train_transfer_learning.py --experiment lens_tiny_5class --preprocessed
```

The LENS presets train from scratch on `clean_dataset` with crop + CLAHE + resize
to 512, AdamW, five epochs of warmup and cosine decay. The physical batch size
is 8, accumulated to 32. Override it with a divisor of 32 using `--batch-size`.
Use `--no-clahe` to select crop + resize. Early stopping starts after warmup and
the minimum validation binary BCE selects the checkpoint, including during warmup.

| Experiment | Setting |
| --- | --- |
| `lens_tiny_5class_dw7_gap` | Full-channel depthwise 7×7, final-stage GAP |
| `lens_tiny_5class_mix_gap` | Mixed 3×3 and 7×7, final-stage GAP |
| `lens_tiny_5class_nested_gap` | Mixed kernels, GAP from all four stages |
| `lens_tiny_5class` | Mixed kernels, four-stage GAP and spatial attention |
| `lens_tiny_5class_ordinal` | Default architecture with ordinal BCE (weight 0.1) |
| `lens_tiny_5class_dr01` | Default architecture with balanced DR0/DR1 BCE (weight 0.1) |

Use `--ordinal-loss-weight` and `--dr01-loss-weight` to control the objectives
independently. The base presets use unweighted cross-entropy. The auxiliary
objectives operate on the five logits and require no additional outputs.
`lens_nano_5class` and `lens_base_5class` select the other model sizes.

For the 120-epoch baseline with selection by validation F2, run
`python scripts/train_transfer_learning.py --experiment lens_tiny_5class_f2 --preprocessed`.
The F2 presets use native CUDA BF16, two physical batches of 16 per optimizer
step, five warmup epochs and early-stopping patience 12. They fit a threshold
on the full validation fold each epoch and maximize F2 at specificity of at
least 0.90. A strictly higher F2 saves the checkpoint and its threshold.
An improvement greater than 0.001 resets patience. The run reports performance
at the fitted threshold and at 0.5. Saved-run evaluation applies the persisted
threshold alongside 0.5.

The `_f2` suffix also works for the Nano and Base presets and each LENS ablation
above. Additional presets are `lens_tiny_5class_both_losses_f2` and
`lens_tiny_5class_no_clahe_f2`. Use `--checkpoint-monitor bce` or
`--checkpoint-monitor f2` to override selection in a five-grade run.
Use `--min-specificity` to override the F2 constraint. Physical LENS batches
are limited to 20 and must divide the effective batch size.
The [first LENS-Tiny validation analysis](docs/classification/lens_tiny_f2_validation.md)
compares its saved checkpoint with ConvNeXt checkpoints on the same fold.

#### LensNet V2 and the V1 capacity control

Run the V2 preset first, then the V1 control with the same stage widths, depths and expansion ratios.

```powershell
python scripts/train_transfer_learning.py --experiment lens_v2_tiny_5class
python scripts/train_transfer_learning.py --experiment lens_v1_capacity_matched_5class
```

The [LensNet generations audit](docs/classification/lensnet_generations/README.md) includes the complete resumed Capacity Matched run, validation metrics, frozen probes and fusion interventions.

Both presets use the `clean_dataset` CLAHE cache at 512 pixels, native CUDA BF16, unweighted five-grade CE,
and AdamW at `3e-4` with weight decay `1e-4`. The physical batch is 16 and two batches form each effective batch
of 32. The schedule uses 10 linear warmup epochs and cosine decay over at most 120 epochs. Validation macro F1
controls early stopping with a patience of 12 and a minimum improvement of `0.001` after warmup.

Each run saves `history.csv`, the best macro F1 and validation CE models, and the secondary tuned F2 model.
Resume from the most recent committed epoch, including the optimizer, scheduler and early-stopping state,
using the directory printed by the training command.

```powershell
python scripts/train_transfer_learning.py --resume <run-directory>
```

#### LensNet V2 knowledge distillation

```powershell
python scripts/train_transfer_learning.py --experiment lens_v2_tiny_5class_kd
```

This preset keeps the V2 CE architecture and training settings. It uses the frozen ConvNeXt-Tiny CLAHE teacher from run
`20261204T175843Z-2f30a63e`, epoch 4, with the same temperature-3 objective as Tiny KD F2. The teacher and randomly
initialized student receive the same augmented input. The loader verifies the teacher's SHA-256, epoch, split,
preprocessing and strict weight loading before training or resume.

The physical batch stays at 16 with two batches per optimizer update. Across three repetitions of a 384-image benchmark
on an RTX 4070 Ti SUPER, KD at batch 16 reached a median of 140 images/s and a peak of 4,482 MiB reserved.
V2 CE at batch 16 reached 155 images/s and 4,272 MiB. KD at batch 8 reached 134 images/s and 2,418 MiB.
These timings exclude the first 64 warmup images.

Runs write to `results/classification/knowledge_distillation/lens_v2_tiny/lens_v2_tiny_5class_kd/<run_id>/`.
The shared console uses the Tiny KD format. The CSV stores `train_ce_loss`, `train_kd_loss` and `train_total_loss`.
`train_5class_ce` is the student's unweighted CE, and `val_5class_ce` is computed by evaluating the student.
Macro F1 drives early stopping. The usual best Macro F1, CE and tuned F2 checkpoints remain available.
If reached, epochs 20, 40 and 60 also publish `epoch_20.pt`, `epoch_40.pt` and `epoch_60.pt`. The snapshots contain
the student, epoch metrics and teacher provenance. Resume uses the run's `last_checkpoint.pt`.

To compare S1–S4 and the pre-classifier embedding when those snapshots are available, extract the frozen train and
validation features and fit the same train-only PCA48 probes used in the audit. The comparison records the actual
checkpoint epochs and hashes. The archived V2 CE controls are from epochs 39, 51 and 60, and the V1 KD control is
from epoch 64.

```powershell
python -B scripts/audit_lens_generations.py v2_39 v2_51 v2_60 kd --v2-kd-run <run-directory>
python -B scripts/report_lens_generations.py --v2-kd-run <run-directory>
```

The comparison CSV goes to `runs/lensnet-generations/comparisons/<run_id>/probe_comparison.csv`.

#### LENS-Tiny knowledge distillation

`python scripts/train_transfer_learning.py --experiment lens_tiny_5class_kd_f2 --preprocessed`
uses the F2 protocol above with a frozen ConvNeXt-Tiny teacher from run
`20261204T175843Z-2f30a63e`, epoch 4. On the shared CLAHE validation inputs
it reached F2 0.8017 at specificity ≥0.90 and DR0/DR1 ROC-AUC 0.8247.
The teacher and student use the same
augmented, ImageNet-normalized CLAHE inputs. The objective combines unweighted
cross-entropy and temperature-3 KL (scaled by 9), each with weight 0.5.
The DR0/DR1 and ordinal auxiliary weights are zero. Use `--batch-size 8` to
accumulate across four physical batches while keeping 32 examples per update.

The history and TensorBoard record `train_ce_loss`, `train_kd_loss`,
`train_total_loss`, `val_5class_ce` and `val_binary_bce`. The F2-selected
`best_model.pt` and the minimum-validation-CE `best_val_ce_model.pt`
each contain the student's weights and the validation threshold from their
own epoch. Saved-run evaluation defaults to the F2 checkpoint and accepts
`--use-best-val-ce` for the CE checkpoint. Both load the student independently.

`lens_tiny_5class_kd_ordinal_f2` adds the ordinal BCE with weight 0.1 to this
objective and records its unweighted value separately as `train_ordinal_loss`.

The standard five-grade KD presets pass the same augmented view through the teacher and student. The trained student can be evaluated on its own. [Distillation objective](src/classification/distillation.py)

```mermaid
flowchart TD
    view["Augmented CLAHE 512 input"] --> teacher["Frozen ConvNeXt-Tiny teacher<br/>5 logits"]
    view --> student["LensNet student<br/>5 logits"]
    teacher --> kd["Teacher-to-student KL<br/>T = 3, scaled by T²"]
    student --> kd
    student --> ce["Five-class CE"]
    grades["EyePACS grade labels"] --> ce
    ce --> total["0.5 CE + 0.5 scaled KL"]
    kd --> total
    total -->|"backpropagate"| update["Update student weights only"]
```

#### LENS-Dual-Tiny

LENS-Dual-Tiny pairs the original 512-pixel global branch with a 768-pixel
detail view. It processes nine overlapping 288-pixel patches in a single
shared encoder call. Each patch embedding combines spatial average and
maximum pooling from five stages. Gated attention, maximum and mean pooling
produce the 256-dimensional local embedding. The local head provides
image-level supervision. A zero-initialized residual head combines the
local embedding and the original 192-dimensional global embedding.

```mermaid
flowchart TD
    image["One fundus image"] --> global["Global view: 3 × 512 × 512<br/>LensNet-Tiny → 192 features"]
    image --> local["Local view: 3 × 768 × 768 + FOV mask<br/>9 overlapping RGB windows, each 288 × 288"]
    local --> patch["Shared Detail encoder<br/>9 × 256 patch features"]
    patch --> pool["Mask invalid windows, then gated attention,<br/>max and mean pooling → 256 features"]
    global --> baseline["Global linear head → 5 logits"]
    global --> cat["Concatenate → 448 features"]
    pool --> cat
    cat --> delta["Residual head: 448 → 128 → 5<br/>Final linear layer starts at zero"]
    baseline --> output["Add → 5 final grade logits"]
    delta --> output
    pool -.-> aux["Training auxiliary head: 256 → 5"]
```

In the shared Detail encoder, pixel unshuffle maps each patch to 12 × 144 × 144. The five stages produce 24 × 144², 48 × 72², 96 × 36², 192 × 18², and 256 × 9² feature maps (channels × spatial size). Concatenated spatial means and maxima project 1232 → 256 per patch. The 1024 px Detail view used by later experiments uses 16 windows with the same encoder. [Detail encoder and pooling](src/classification/lens_dual.py)

```powershell
$env:EYEPACS_DATASET_ROOT = 'F:\ZPB\dataset\original'
python scripts/preprocess_lens_dual_images.py --workers 8
python scripts/train_transfer_learning.py --experiment lens_dual_tiny_5class_f2
```

The cache command builds only the `clean_dataset` training and validation
images. It uses the original JPEGs to reproduce the crop and CLAHE and stores
an alpha channel for pixel support before CLAHE. The two resolutions share
geometric and photometric augmentation sampled once per image. The model
masks a patch when its entire support is empty. The global 512-pixel
cache supplies the other input. Append `--verify-only` to check cache
identifiers and decode every local entry.

The baseline trains from scratch in BF16 with physical batch 8 and four
microbatches per 32-image optimizer update. `--local-loss-weight` controls
the default auxiliary weight of 0.2. The optional
`lens_dual_tiny_5class_kd_f2` preset passes only the global image to the
frozen ConvNeXt-Tiny teacher described above.

On an idle RTX 4070 Ti SUPER, batch 8 matched the throughput of batch 16
while reducing peak PyTorch reserved memory from 8,922 to 4,656 MiB.

Run `python scripts/benchmark_lens_dual.py --counts-only` for parameter and
MAC counts. Run the same command without `--counts-only` on an idle GPU to
compare BF16 latency and optimizer throughput. Those timings use resident
synthetic tensors and exclude DataLoader and validation time.

Validation logs full, global and local metrics in the same pass. The run
saves `best_model.pt` by tuned F2, `best_val_ce_model.pt` by validation CE and
`best_macro_f1_model.pt` by macro F1, each with its own validation metrics and
decision threshold. Early stopping resets when either tuned F2 or macro F1
improves by more than 0.001. After training, use
`--evaluate-validation RUN_DIR --use-best-macro-f1 --save-attention` to replay
that checkpoint on validation and save an NPZ with image names, patch boxes
and attention weights. Omit the checkpoint flag for the F2 checkpoint or use
`--use-best-val-ce` for the validation CE checkpoint.

#### LENS-Dual-Tiny DR0/DR1 specialist

`lens_dual_tiny_dr01_specialist` initializes its frozen global branch from
epoch 72 of `lens_tiny_5class_kd_f2/20261206T162657Z-519f1bca/best_val_ce_model.pt`.
The detail encoder, MIL pooling and scalar correction start from scratch.
Training uses only true DR0 and DR1 images from the training split, with
`pos_weight = sqrt(n_DR0 / n_DR1)` by default. Override it with
`--specialist-pos-weight`. The specialist preset runs up to 60 epochs with
three warmup epochs and patience of eight. It uses BF16, batch size 16 and
two gradient accumulation steps. Six persistent workers prefetch two batches
each in pinned memory. The loader decodes the existing caches as RGB and
moves compact uint8 images to the GPU for normalization.

Validation uses all five grades. At startup, the frozen global branch scores
each validation image once with the deterministic 512 px preprocessing.
Later validation epochs look up the logits by image ID in RAM and reuse
the same local correction across fusion policies. Training recomputes
global logits from each dynamically augmented input.

The model returns five log probabilities from `forward(..., mode="soft")`
or `mode="conditional"`. Conditional mode invokes the Detail Encoder only
for images whose global argmax is DR0 or DR1. `mode="strict"` returns labels
using that same routing and confines changed decisions to DR0/DR1.
Conditional argmax can instead select an unchanged higher-grade probability
after the DR0/DR1 mass is split. The validation report compares all three
policies with the frozen baseline on identical images.

Training stops on conditional DR0/DR1 ROC-AUC. It also stores independent
best checkpoints for Macro F1, tuned F2 and unweighted conditional DR0/DR1
BCE. The optional `recommended_model.pt` is the strongest DR0/DR1 ROC-AUC
among epochs whose conditional Macro F1, QWK, binary ROC-AUC and tuned F2
are within 0.01 of the frozen baseline and whose DR0/DR1 ROC-AUC equals or
exceeds it. Use `--evaluate-validation RUN_DIR` with
`--use-best-macro-f1` or `--specialist-checkpoint f2|dr01_bce|recommended`
to select the other checkpoints. The specialist checkpoints include the frozen
weights and can be evaluated without the source run.

The DR0/DR1 analysis uses the logit difference for these two grades among cases
labeled DR0 or DR1. Validation thresholds for minimum DR0 specificity of 90%
and 95% are recorded with the selected checkpoint. Saved-run evaluation applies
those thresholds and reports the realized test specificity and DR1 recall.
Five-grade errors DR0→DR1 and DR1→DR0 use the five-way argmax, with each rate
divided by the number of cases of its true grade.

#### Standalone Detail DR0/DR1

`lens_detail_dr01` trains the Detail Encoder and gated attention, max and mean
MIL pooling from scratch. It uses only the 768-pixel CLAHE cache and predicts a
single DR1 logit per image from nine overlapping patches. It uses the original
patient split with 15,477 DR0 and 1,535 DR1 images for training and 3,381 DR0
and 320 DR1 images for validation.

Training augments the full image and its support mask before creating patches.
The defaults use a 50% horizontal flip, a 50% rotation within ±15° and a 50%
scale/translation perturbation (0.95–1.03 and up to 2% before fitting the
transformed support to the frame). Brightness, contrast, saturation and gamma
vary within ±10%, ±15%, ±10% and 0.9–1.1. Supply a partial JSON object with
`--detail-augmentation-json` to override the defaults shown by `--dry-run`.

The preset uses BF16, batch 16 and two accumulation steps. It trains with
image-level BCE weighted by the square root of the DR0/DR1 ratio in training.
Both weighted and unweighted train and validation BCE are in `history.csv`
and TensorBoard. Early stopping follows validation ROC-AUC. Independent
checkpoints track ROC-AUC, PR-AUC, tuned F1, F2 at specificity of at least
90% and unweighted validation BCE. Each stores the validation thresholds.

```powershell
python scripts/train_transfer_learning.py --experiment lens_detail_dr01 --dataset clean_dataset
python scripts/train_transfer_learning.py --evaluate-validation <RUN_DIR> --detail-checkpoint auc --export-predictions validation_predictions.csv
```

The validation export contains `image`, `grade`, `dr01_logit` and `p_dr1`.
Use `load_detail_dr01` from `src.classification.detail_dr01` to restore the
model and `model.forward_embedding(image, support)` to extract a 256D
embedding from a normalized image. Calling `model(image, support)` returns
the raw DR1 logit.

`lens_detail_dr01_finetune` initializes the encoder and MIL from the local
branch of `dual-20261207T021419Z-baseline/best_macro_f1_model.pt` (epoch 56).
The new 256 → 64 → 1 head uses two complementary GELU units to reproduce
the original DR1 − DR0 logit in FP32 evaluation. The run saves the original
five-output head's DR0/DR1 validation metrics and predictions before training.

The binary head trains for five epochs at 3e-4 with the encoder, MIL and
BatchNorm statistics frozen. Fine-tuning then uses a fresh AdamW optimizer,
encoder/MIL learning rate 1e-5, head learning rate 1e-4 and cosine annealing.
The maximum is 40 epochs total. ROC-AUC patience resets at the transition.
The overall best checkpoints can come from either stage. Additional
`head_*` and `finetune_*` checkpoints preserve each stage's best scores.

```powershell
python scripts/train_transfer_learning.py --experiment lens_detail_dr01_finetune --dataset clean_dataset
python scripts/train_transfer_learning.py --evaluate-validation <RUN_DIR> --detail-stage head --detail-checkpoint auc
```

`lens_detail_dr01_finetune_1024` fine-tunes the complete 768-pixel checkpoint
from epoch 10 with a separate native-resolution CLAHE cache. The existing
288-pixel patch encoder and MIL pool process a 4 × 4 grid at offsets
0, 245, 491 and 736. The initial weights and metrics are saved before updates.
The encoder and MIL start at 3e-5 and the binary head at 1e-4. Both groups
use a three-epoch warmup and cosine decay over at most 40 epochs. The RTX
4070 Ti SUPER benchmark selected batch 8 with four accumulation steps in BF16.

```powershell
python scripts/preprocess_lens_dual_images.py --size 1024 --dr01-only
python scripts/preprocess_lens_dual_images.py --size 1024 --dr01-only --verify-only
python scripts/train_transfer_learning.py --experiment lens_detail_dr01_finetune_1024 --dataset clean_dataset
```

The extended profile applies one randomly selected photometric family per
draw, with optional smooth illumination disabled by default. Pass
`--detail-augmentation-profile legacy` for the previous transforms.
To reuse the existing hierarchy, pass the new `best_model.pt` as
`specialist_checkpoint` to `load_lens_dr01_hierarchy`. The loader preserves
the global branch, and `detail_image_size` reports the expected local input.

#### Validation-only LensNet-Tiny and Detail hierarchy

The hierarchy uses the LensNet-Tiny argmax to route DR0/DR1 predictions
to a frozen Detail specialist. The specialist decides between DR0 and DR1
at a fixed probability threshold. Predictions DR2–DR4 pass through directly.
The evaluation verifies the archived checkpoint hashes, image IDs and patient
folds before replaying the hierarchy on cached validation scores.

```powershell
python scripts/compare_lens_dr01_hierarchy.py results/classification/hierarchy/lens_dual_tiny_dr01/fusion/1796683761013 --bundle
```

Use `load_lens_dr01_hierarchy` from `src.classification.lens_dr01_hierarchy`
to restore the exported bundle. The model accepts normalized 512-pixel and
768-pixel CLAHE tensors and the optional 768-pixel support mask. CUDA BF16
matches the archived validation protocol. The detail branch processes only
routed images, including in mixed batches. The report separates metrics from
final labels from the archived ranking metrics based on continuous scores.
The patient folds hold out threshold fitting and specialist selection within
this study. The source checkpoints were selected on the same validation cohort.

`lens_dual_tiny_dr01_hierarchy_1024` is the inference preset pairing the
same global model with the trained 1024-pixel specialist. Load its packaged
checkpoint using `load_lens_dr01_hierarchy`. It expects a 1024-pixel Detail
tensor and optional support mask for cases routed to DR0/DR1. The validation
study separates the fixed 0.5 checkpoint comparison, patient-held-out
selection and exploratory fitting on all validation patients. See
`collect_lens_hierarchy_1024.py`, `compare_lens_hierarchy_1024.py` and
`package_lens_hierarchy_1024.py` under `scripts`.

#### Multitask Detail specialist at 1024 px

`lens_detail_dr01_multitask_1024` starts with the epoch-15 Detail Encoder,
MIL and DR0/DR1 head. A severity head uses the same 256-dimensional embedding
to score DR2–DR4. The frozen experiment trains a linear readout and a 64-unit MLP
on cached train embeddings. Fine-tuning initializes the preset's MLP from that
experiment and updates both heads and the shared representation.

```powershell
python scripts/preprocess_lens_dual_images.py --size 1024
python scripts/probe_lens_detail_multitask.py
python scripts/analyze_lens_detail_multitask.py
python scripts/benchmark_lens_detail_multitask.py
python scripts/train_transfer_learning.py --experiment lens_detail_dr01_multitask_1024
```

Set `EYEPACS_DATASET_ROOT` to the directory containing the original `train`
JPEG folder when building the image cache. The probe caches all five grades
from train and validation in `runs/lens-detail-multitask-probes-1024/embeddings`.
Fine-tuning uses the 1024 px augmentations and divides each weighted BCE by
its own example count across the four accumulated batches. One patient fold
of train monitors DR0/DR1 ROC-AUC for early stopping.

The five outer validation folds estimate performance after three inner folds
select the checkpoint. Each outer fit calibrates the thresholds with a 5%
false-promotion limit among routed DR0/DR1 images. The observed false-promotion
rate can vary on held-out folds. This is reused validation, including for the
source checkpoints. Continuous evaluation uses threshold-independent joint
probabilities for routed images. The severity head supplies the two group
probabilities, the DR0/DR1 head supplies the conditional probabilities within
the early group, and the global logits supply the conditional probabilities
within DR2–DR4. NLL is computed directly in log space. Hard label decisions
still use the selected thresholds.

Load the fitted thresholds and selected checkpoint with
`load_selected_hierarchy(run_dir, device)` from
`src.classification.detail_multitask_data`. The inputs are a normalized
512 px global view and a 1024 px Detail view with its support mask. The
global epoch-72 KD model supplies both the first decision and the highest
DR2–DR4 logit for escalated cases.

### Reuse prepared 512-pixel images

Build or verify both lossless PNG variants from the original EyePACS images.

```powershell
$env:EYEPACS_DATASET_ROOT = 'F:\ZPB\dataset\original'
python scripts/preprocess_classifier_images.py --workers 4
```

The PNGs live in the sibling `dataset/preprocessed/` directory, with names
`crop_clahe_resize_512/<image>.png` and `crop_resize_512/<image>.png`.
All three dataset rosters share these files. Use `--preprocessed` for PNG
input. Training applies the same augmentations and normalization after decoding.
Use `--no-clahe` to select the second variant in a new ImageNet experiment.
Without `--preprocessed`, training computes preprocessing from the JPEGs.
Evaluation uses the input mode recorded in the run configuration. PNG runs use
three workers, one prefetched batch per worker and pinned memory. Training
workers stay alive between epochs, while validation workers are released.

```powershell
python scripts/train_transfer_learning.py --experiment convnextv2_pico_5class --dataset clean_dataset --preprocessed
```

### Dataset selection for named transfer-learning experiments

| Roster | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| `original` | 24,588 | 5,268 | 5,270 |
| `eyeq_automorph` | 20,761 | 4,497 | 4,494 |
| `clean_dataset` | 21,250 | 4,626 | 4,608 |

Use e.g. `--experiment convnext_tiny_5class_no_clahe --dataset eyeq_automorph`. The selector controls image membership for all three splits. Images use the existing experiment loader and preprocessing. For the physically cropped and resized dataset prepared by Michał, see [Cleaned Dataset](#cleaned-dataset). Omitting the selector retains the previous experiment defaults. Saved runs record the selected manifest and its SHA-256.

The EyeQ + AutoMorph roster keeps Good and Usable images in original roster order. To rebuild it from the recorded quality scores, run `python scripts/prepare_automorph_cleaned.py`. The complete [quality table](metadata/automorph/qualityLabels.csv) includes rejected images, source, probabilities and preprocessing. Source EyeQ labels and their attribution are in [metadata/eyeq](metadata/eyeq/README.md).

The retired experiments `convnext_tiny_5class_no_clahe_cleaned` and `convnext_tiny_5class_no_clahe_cleaned_full` filtered only training (22,937 and 20,761 images respectively). Both retained 5,268 validation and 5,270 test images. Their exact manifests are Git blobs at `cee754f9ea0ae0196d3a30f04b92f09a0138aee8:manifests/<experiment>/split.csv`. The evaluator checks the historical checksum, using the run-local split when available or reading the pinned Git object when needed.

## Test saved classifiers

```powershell
python scripts/train_transfer_learning.py --evaluate-test path/to/run
```

The evaluator checks the saved configuration, manifest, selected history row and checkpoint. The original and train-only protocols use 5,270 test images. Full filtering uses the test cohort of the recorded dataset. Named ConvNeXt-Tiny runs require native CUDA BF16. For five grades the result includes cross-entropy, accuracy, macro-F1, metrics for each grade, the five-grade confusion matrix and binary DR metrics. The legacy `pr_auc` columns report average precision. The command creates a new `test_results.csv` and rejects an existing result file.

See the [classification experiment inventory](docs/classification/classification_experiments.csv) for the status, selected checkpoint and available metrics of the historical runs.

## TensorBoard

TensorBoard logs are written under each run output directory:

```text
results/classification/transfer_learning/<architecture>/<variant>/tensorboard/
```

Start TensorBoard from the project root:

```powershell
tensorboard --logdir results/classification
```

Then open the URL printed by TensorBoard in your browser.

## Outputs

Each preprocessing run saves:

- `best_model.pt` - selected checkpoint. The monitor is validation ROC-AUC for Base, validation loss for binary Tiny and validation binary BCE for five-grade Tiny.
- `history.csv` - per-epoch train/validation loss and validation metrics.
- `test_results.csv` - final test metrics after loading the best checkpoint. The Base experiments generate this file through `--evaluate-test`.
- `tensorboard/` - TensorBoard event logs.

Keep checkpoints, embedding caches and raw images local. The historical configurations, evaluation summaries and small CSVs needed to reproduce documented comparisons are versioned.

## Running Another Experiment

To compare another model or preprocessing method:

1. Wait for the current training run to finish, or use a separate machine/environment.
2. Change `model_name` and/or `preprocessing` in `DEFAULT_CONFIG` in `src/classification/presets.py` and choose a fresh `RUN_NAME`.
3. Run `python scripts/train_transfer_learning.py`.
4. Compare `history.csv`, `test_results.csv`, and TensorBoard curves across `results/classification/transfer_learning/<architecture>/<variant>/`.

## DINOv3 Linear Probe

The separate DINOv3 experiment uses `facebook/dinov3-vits16-pretrain-lvd1689m` as a completely frozen ViT-S/16 backbone. Images are passed through the backbone once, and only a binary linear classifier is trained on the cached embeddings.

This experiment does not modify or fine-tune the DINOv3 backbone. All backbone parameters have `requires_grad=False`, backbone inference runs under `torch.no_grad()`, and only `nn.Linear(hidden_size, 1)` is trainable.

The pipeline uses deterministic `crop_clahe_resize` preprocessing at `512x512` for train, validation, and test. It does not use random augmentations and uses the DINOv3 `AutoImageProcessor` directly, without the ImageNet normalization from `EyePACSDataset`.

Run the required lightweight smoke test:

```powershell
python scripts/train_dinov3_linear_probe.py --smoke-test-only
```

The smoke test loads one or two images and verifies input, embedding, and logits shapes as well as the frozen-backbone configuration. It does not perform full embedding extraction or training.

Start the full experiment:

```powershell
python scripts/train_dinov3_linear_probe.py
```

Embeddings and results are stored under:

```text
results/classification/transfer_learning/dinov3_vits16/vits16_crop_clahe_resize/<run_id>/
```

The directory contains:

- `embeddings/train.pt`
- `embeddings/val.pt`
- `embeddings/test.pt`
- `best_model.pt`
- `history.csv`
- `test_results.csv`
- `tensorboard/`

Existing embedding cache files are reused automatically. Force a new extraction with:

```powershell
python scripts/train_dinov3_linear_probe.py --recompute-embeddings
```

Compare the DINOv3 linear-probe metrics with the fully fine-tuned ConvNeXt and SwinV2 runs. This comparison shows how useful frozen foundation-model embeddings are relative to end-to-end transfer learning.

## Augmentations

Random augmentations are enabled only for the training dataset. Validation and test datasets do not use random augmentations, so metrics are evaluated on deterministic preprocessed images.

Current train-only augmentations are intentionally mild for fundus images:

- random horizontal flip,
- small rotation around +/- 15 degrees,
- light brightness and contrast changes,
- very small optional zoom/crop.

The pipeline intentionally avoids aggressive blur, strong color shifts, large deformations, and random erasing/cutout because these can hide small disease-related lesions.

## Results and manifests

Classification run folders contain the recorded configuration, history, test results and available diagnostics. The inventory includes interrupted and failed runs. Per-run JSON files retain the original paths, source hashes and experiment identities recorded at execution time.

The shared `train_eval.csv` for Tiny partial and regularized is `manifests/train_eval/convnext_tiny_seed42.csv`. Seven historical test results have unarchived cohort membership.

Research summaries and historical TensorBoard events are versioned. New event logs, checkpoints, embeddings, replay batches and image datasets are local. The V1–V4 reproduction guide gives paths relative to the private archive.

## EyePACS V1–V4 research

The research contribution records healthy-only reconstruction and frozen feature anomaly ranking, followed by supervised metric learning and cross-entropy grading. It includes the earlier negative experiments, the fixed patient-level comparisons, the locked original-validation results, and the remaining DR0/DR1 separation problem.

- [Research summary](docs/research/eyepacs_anomaly_research_summary.md)
- [Representative aggregate results](docs/research/eyepacs_research_results.csv)
- [Reproduction, private archive inputs and evaluation scope](docs/research/eyepacs_reproduction.md)

