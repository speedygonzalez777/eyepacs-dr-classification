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
