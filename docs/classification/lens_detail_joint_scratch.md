# Detail 1024 from scratch

The Scratch pair tests whether DDR supervision helps learn representations from the first epoch. Both variants use the same Detail 1024 classification architecture with the existing DetailPooling and five logits. The encoder, pooler, and classifier use standard PyTorch random initialization with seed 42. MultiTask also initializes the `lateral` and `spatial` heads, retaining the default constants for biases and normalization parameters. Initializing the DDR heads leaves the classification RNG state intact. The original Detail checkpoint and archived predictions serve as references.

## Run instructions

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "F:\ZPB\eyepacs-dr-classification\scripts\run_detail_joint.ps1" -Scratch
```

The queue checks inputs, runs Classification Scratch and MultiTask Scratch in order, and compares them. Repeating the command resumes the same pair from the last committed epoch. The pair ID is in `runs/lens_detail_joint/queues_scratch/paired-seed42/pair.txt`. Results are written to `results/classification/fine_tuning/lens_detail/lens_detail_5class_{classification,multitask}_1024_scratch/<pair>/`. The [existing fine-tuning command](lens_detail_joint.md) uses a separate queue. The `-Smoke` and `-CheckOnly` flags also apply to Scratch.

## Protocol

Both Scratch arms use the EyePACS path. The dashed path adds DDR supervision in MultiTask Scratch only. The two backward passes share the spatial encoder weights, with separate running BatchNorm statistics per domain.

```mermaid
flowchart TD
    eye["EyePACS CLAHE 1024 + FOV mask<br/>16 windows of 288 × 288 per image"] --> trunk["Shared spatial Detail encoder"]
    ddr["DDR: 32 annotated RGB patches per update<br/>288 × 288 per patch"] -.-> trunk
    trunk -->|"EyePACS pass"| cls["Patch projection + DetailPooling<br/>256 features → 5 grade logits"]
    trunk -.-> loc["DDR pass: lateral projections + spatial head<br/>4 lesion logits on a 72 × 72 grid"]
    cls --> ce["CE5 + 0.5 CE01 + 0.25 CE23"]
    loc -.-> focal["Masked focal loss<br/>MA, HE, EX, SE annotations"]
    ce --> blend["Shared gradients: c + λd<br/>Cap DDR at 65% globally and 90% per stage"]
    focal -.-> blend
    blend --> step["Clip gradients and update with AdamW"]
```

The classifier head receives only the EyePACS gradient. The localization head receives its own unscaled gradient and is omitted from the classification export.

- The experiment uses the existing patient-disjoint EyePACS `clean_dataset` split and verified DDR cache. Both variants process the same 21,250 EyePACS images in the same order with identical augmentations in each shared epoch. Classification uses CLAHE at 1024 px, 16 windows of 288 × 288 pixels, and `CE5 + 0.5 CE01 + 0.25 CE23`. DDR adds 32 patches per step, the existing lesion sampling policy, and masked focal loss.
- AdamW uses an effective batch size of 32, a peak learning rate of 2e-4 for all groups, weight decay of 0.02 on weights, classifier dropout of 0.2, and gradient norm clipping at 1. Learning rate warms up linearly from 4e-5 to 2e-4 over five epochs, then follows cosine decay to 2e-5 over the 80-epoch budget.
- BatchNorm updates separate running means and variances for EyePACS and DDR. Both tasks train shared convolutional weights and BatchNorm affine parameters in the spatial encoder. Validation uses the statistics for each domain. The export contains the classifier and EyePACS statistics. `last_checkpoint.pt` also stores the DDR heads and statistics for resuming.
- At each step, scale the DDR gradient in shared layers to 65% of the classification gradient norm globally or 90% at the most restrictive stage, whichever yields the lower weight. Measure norms before clipping and AdamW. Localization heads receive their own gradients. `history.csv` records the effective weight, gradient norms and cosine similarity, caps, and separate training and validation losses.
- Early stopping monitors DR0–DR1 AP from epoch 25 and stops a variant after 14 epochs without an improvement greater than 0.001. Checkpoint selection uses the highest observed DR0–DR1 AP and breaks ties in favor of the earlier epoch. The scheduler uses the common 80-epoch budget regardless of the early stopping point.

## Report

`runs/lens_detail_joint/comparison_scratch/<pair>/` contains three files.

- `metrics.csv` compares the models selected by AP01 with the original epoch-15 binary head and an archived five-class readout from the same encoder. Their AP01 scores were 0.5190 and 0.5180, respectively.
- `comparison.json` contains point estimates, training costs, and 95% confidence intervals from 2,000 paired patient bootstrap draws. The intervals describe this validation cohort after epoch selection and exclude variation across seeds.
- `matched_epochs.csv` reports AP01, DR1 F1, DR1 recall at 90% and 95% specificity, AP23, macro F1, and MultiTask minus Classification differences for each completed shared epoch. The script verifies equal EyePACS step and image counts in each such epoch. The report therefore covers both the selected results at the end of training and comparisons at matched exposure.

## Benchmark RTX 4070 Ti SUPER 16 GB

The BF16 benchmark used 3 warmup steps and 10 measured updates. Throughput is in EyePACS images per second, with DDR patch processing included in MultiTask timing. VRAM is peak memory reserved by the PyTorch allocator.

| Batch × accumulation | Classification, images/s | MultiTask, images/s | Classification, VRAM | MultiTask, VRAM |
|---|---:|---:|---:|---:|
| 8 × 4 | 92.46 | 86.98 | 5.92 GiB | 5.94 GiB |
| 16 × 2 | 88.54 | 83.39 | 11.73 GiB | 11.73 GiB |

Batch size 8 with 4 accumulation steps was selected. Initial classification loss was identical between the two variants at each configuration. At batch size 8, median EyePACS and DDR gradient norms before scaling were 5.23 and 6.07. The median DDR weight was 0.528, ranging from 0.356 to 0.740. After weighting, the DDR gradient norm was 38.4–65.0% of the classification gradient norm. [Full benchmark](../../runs/lens_detail_joint/benchmark_scratch.json)

## Preserved five-grade MultiTask classifier and encoder

The preserved model originates from `lens_detail_5class_multitask_1024_scratch`, run `20261213T171708Z-3e88747e`. It was trained from random initialization with seed 42 on the patient-disjoint EyePACS `clean_dataset` training split with auxiliary DDR lesion supervision. The standalone classifier and encoder use epoch 35, the run's original AP01-selected export. Training stopped after epoch 49. The source split SHA-256 is `eb1cff9611774ce6e66e8343d545b34fc2c17f93656bb10dad28b39aafb2e1ad`. [Source configuration](../../results/classification/fine_tuning/lens_detail/lens_detail_5class_multitask_1024_scratch/20261213T171708Z-3e88747e/config.json) · [Source history](../../results/classification/fine_tuning/lens_detail/lens_detail_5class_multitask_1024_scratch/20261213T171708Z-3e88747e/history.csv)

The local archive is `checkpoints/lens_detail_5class_multitask_1024_scratch/20261213T171708Z-3e88747e/`. The archive contains these files.

| File | Contents |
| --- | --- |
| `detail_classifier.pt` | Byte-identical copy of the complete epoch-35 PyTorch inference checkpoint. Load with `load_classifier` from `src.classification.train_detail_joint`. |
| `detail_classifier.torchscript.pt` | Standalone executable epoch-35 TorchScript model, loaded with `torch.jit.load`. The grid is fixed at 1024 × 1024. CPU FP32 inference was verified with batches of size 1 and 2. |
| `detail_encoder.pt` | Epoch-35 `DetailEncoder` weights as `encoder_state_dict`, including the patch projection and EyePACS BatchNorm buffers. Its keys can be loaded directly into a new `DetailEncoder`. |
| `best_dr01_ap_model.pt`, `best_macro_f1_model.pt`, `best_val_ce_model.pt` | Byte-identical copies of the three validation-selected checkpoints, including their validation logits. |
| `source_manifest.json`, `verification.json` | Original and exported SHA-256 digests, source file inventory, input settings, selected metrics, and verification results. The archive also includes the source configuration, epoch history, and AP01-selected validation predictions. |

### Inference architecture and input

`DetailGrades` has **1,972,198 parameters** in total. `DetailEncoder` has **1,740,576**, `DetailPooling` has **230,337**, and the linear 256-to-5 grade head has **1,285**. The spatial encoder begins with pixel unshuffle and uses five depthwise-convolution residual stages with widths `(24, 48, 96, 192, 256)` and depths `(1, 2, 2, 2, 2)`. From each 288 × 288 crop, the stage maps have spatial sizes 144, 72, 36, 18, and 9 pixels per side. Spatial mean and max features across the five stages form a 1,232-feature vector, which the encoder projects to 256 features per patch. The gated pooling readout combines attention-weighted, maximum, and mean patch embeddings into one 256-feature eye representation. The output is five logits ordered DR0 through DR4. The 2,001,642 parameters recorded in the training history include DDR localization heads.

Use black-border cropping, CLAHE, and resizing to 1024 × 1024. Construct the field-of-view support mask from the cropped image before CLAHE and resize it to the same resolution. The inference model accepts normalized `float32` RGB with shape `[N, 3, 1024, 1024]` and a Boolean support mask with shape `[N, 1, 1024, 1024]`. Scale RGB to `[0, 1]`, then subtract `(0.485, 0.456, 0.406)` and divide by `(0.229, 0.224, 0.225)`. The model uses a 4 × 4 grid of 288 × 288 crops and includes patches that intersect the support mask. The source training used CUDA BF16 and its original validation protocol. The exported models retain all 108 running-statistic tensors across 36 EyePACS BatchNorm layers. The DDR running buffers belong to the separate resume state.

```python
from pathlib import Path

import torch

from src.classification.dual_data import prepare_detail, specialist_normalize
from src.classification.lens_dual import DetailEncoder
from src.classification.lens_v4_images import normalization

archive = Path('checkpoints/lens_detail_5class_multitask_1024_scratch/20261213T171708Z-3e88747e')
rgb, support = prepare_detail(Path('eye.jpg'), size=1024)
image = specialist_normalize(torch.from_numpy(rgb)[None], *normalization(torch.device('cpu')))
mask = torch.from_numpy(support)[None, None]
model = torch.jit.load(str(archive / 'detail_classifier.torchscript.pt'), map_location='cpu').eval()
with torch.inference_mode():
    logits = model(image, mask)
    grade = logits.argmax(dim=1)

encoder = DetailEncoder().eval()
saved = torch.load(archive / 'detail_encoder.pt', map_location='cpu', weights_only=True)
encoder.load_state_dict(saved['encoder_state_dict'], strict=True)
```

### Checkpoint selection and verification

All metrics in the table are from the 4,626-eye `clean_dataset` validation cohort. AP01 and AUC01 use the DR1-versus-DR0 margin on grades 0–1. Binary ROC-AUC and PR-AUC measure DR1–4 versus DR0 across the full cohort.

| Checkpoint | Epoch | 5-class accuracy | Macro F1 | AP01 | AUC01 | Validation CE | Binary ROC-AUC | Binary PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Best AP01 and standalone export | 35 | 0.8329 | 0.5644 | 0.4965 | 0.8192 | 0.4903 | 0.9159 | 0.8714 |
| Best Macro F1 | 40 | 0.8346 | 0.5836 | 0.4831 | 0.8218 | 0.4888 | 0.9154 | 0.8728 |
| Lowest validation CE | 36 | 0.8454 | 0.5540 | 0.4754 | 0.8126 | 0.4762 | 0.9137 | 0.8722 |
| History entry only | 38 | 0.8364 | 0.5823 | 0.4935 | 0.8281 | 0.4782 | 0.9209 | 0.8776 |

Epoch 38 achieved the highest binary ROC-AUC in the history. The available run contains selected checkpoints from epochs 35, 36, and 40, plus the epoch-49 resume checkpoint. The separate ZIP archive contains scalar history for epoch 38. No epoch-38 weights were available or reconstructed.

All three selection checkpoints matched their source SHA-256 digests, loaded strictly, and reproduced the stored metrics from their full archived validation logits. A CPU FP32 forward pass over ten validation eyes, two per grade, agreed with the original CUDA BF16 predicted grade on all ten eyes for each checkpoint. The maximum absolute CPU-versus-CUDA logit differences were 0.071880 for AP01, 0.057256 for Macro F1, and 0.040453 for validation CE. On the same sample the standalone classifier and the reloaded TorchScript output matched source checkpoint logits exactly. The standalone encoder matched source patch embeddings exactly and all EyePACS BatchNorm buffers were checked tensor by tensor. This verification used validation data only.

## DR0–DR1 Scratch pair

```powershell
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "F:\ZPB\eyepacs-dr-classification\scripts\run_detail_dr01_scratch.ps1"
```

The queue runs **Detail Classification DR01 Scratch**, **Detail MultiTask DR01 Scratch**, then the comparison. Use `-CheckOnly` to validate the full inputs and reference artifacts without starting training, or `-Smoke` for two short training epochs per arm on 16 train and 16 validation eyes in separate directories. Repeat the same command to continue from the last committed epoch. Completed arms regenerate exports from their saved checkpoints. The full queue stores its pair ID in `runs/lens_detail_joint/queues_scratch_dr01/paired-seed42/pair.txt` and writes each run to `results/classification/from_scratch/lens_detail/lens_detail_dr01_{classification,multitask}_1024_scratch/<pair>/`.

Both arms use the existing patient split and CLAHE 1024 cache, filtered to 15,477 DR0 and 1,535 DR1 training eyes and 3,381 DR0 and 320 DR1 validation eyes. They start with exactly the same seeded encoder, pooler, and classifier weights as the five-grade Scratch pair. The forward pass exposes the DR0 and DR1 logits and trains with unweighted BCE on their margin. Scores, early stopping, and AP01 checkpoint selection use the binary validation cohort.

The batch size, accumulation, augmentation policy, optimizer, LR schedule, and early stopping settings follow the Scratch protocol above. MultiTask keeps the same DDR folds, sampler, 32 patches per update, masked focal loss, domain-specific BatchNorm, and gradient caps. Each arm has 532 updates per epoch over 17,012 EyePACS eyes. The five-grade runs used 665 updates per epoch. Equal epochs give equal DR0/DR1 presentations across scopes, with different optimizer and DDR patch counts.

The report is written to `runs/lens_detail_joint/comparison_scratch_dr01/<pair>/`. It replays the AP01-selected standalone Detail checkpoints at their native resolutions (768 scratch, 768 fine-tune, and 1024 fine-tune) and scores the preceding five-grade Scratch pair's DR0/DR1 margins on the same eyes. `metrics.csv` contains AP01, ROC-AUC, DR1 F1 at a positive margin, and DR1 recall at 90% and 95% specificity. `comparison.json` records sources, selected epochs, training exposure, and paired 95% intervals for AP01 and both recall measures from 2,000 patient bootstrap draws. The difference in DDR effect between training scopes describes the selected runs, whose update budgets and objectives differ. `matched_epochs.csv` compares the two DR01 arms at the same cumulative number of updates and DR0/DR1 eye presentations.
