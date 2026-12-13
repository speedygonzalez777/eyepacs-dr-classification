# LensNet V4 — allocating features to grade boundaries

Experimental study from December 12, 2026. All results are from validation.

Keep a specialized DR0–DR1 representation in five-class training and separately test whether distillation from ConvNeXt V2 Pico can improve DR2–DR3 ranking. The completed controls show a gain in AP for the first pair. Evidence is still insufficient to deploy two resolutions or claim an improvement over the previous best result.

## 1. Baseline and data checks

The retained clean_dataset split contains 21,250 training images from 11,469 patients and 4,626 validation images from 2,489 patients. Validation grade counts for 0–4 are 3,381, 320, 730, 118, and 77. Only 79 patients have a DR3 image. The manifest SHA-256 is `eb1cff9611774ce6e66e8343d545b34fc2c17f93656bb10dad28b39aafb2e1ad`. This study uses only train and validation. Both eyes of each patient stay in the same split. The manifests were kept fixed.

- The [generations audit](lensnet_generations/README.md) reports macro F1 of 0.5653 for V1 KD, 0.5891 for Dual, 0.4725 for the wider V1, and 0.5628 for V2 CE. Parameter count alone does not explain the results.
- The [V2 KD representation audit](lensnet_v3a.md) shows gains before fusion. At epoch 60, macro AP was 0.6475 versus 0.5744 for CE. V2 KD reached 0.6055 macro F1 at epoch 72. For DR1, the pooled S3+S4 linear probe achieved AP 0.0961 versus 0.2474 for V1 KD. The gap disappears after fusion. This measures readout quality after spatial compression. [V3-A archived history](../research/experiments.md#gaps-and-availability) reached 0.6021 with 210 DR1→DR0 errors versus 193. Training throughput fell from 125.7 to 65.7 images/s.
- The [previous 1024 hierarchy](../../runs/lens-detail-multitask-audit-20261208T192808Z-e5b4b689/hierarchy_metrics.csv) improved DR1 F1 from 0.2870 to 0.3987 while DR0→DR1 errors rose from 18 to 116. In V4, all groups receive CE gradients, and probability factorization avoids fitted routing thresholds and hard routing to a second classifier.
- The [76-feature diagnostic](../../runs/fundus-lesions/lesion-probe-analysis/saved_summary.json) found Δmacro F1 +0.00229 [−0.00852, +0.01339]. Correct DR1 predictions declined from 93 to 92, and DR3 held at 53. The [decision audit](../../runs/fundus-lesions/v4-decision-audit/README.md) found 69/177 missed DR1 images without MA activation at 0.20 and 394/466 correct DR2 images with HE activation. These figures do not measure localization sensitivity. V4 uses only the 192-dimensional portion of the existing files, excluding mask statistics.
- The [results catalog](../research/eyepacs_research_results.csv) also uses V4 for an earlier metric learning study. On DR0 vs. DR1–4, the healthy-eye autoencoder achieved 0.481 AUC, inpainting 0.470, restoration cosine distance up to 0.661, and the PatchCore-inspired approach 0.636. DINOv2 block 6 reached 0.671 on a 128-eye pilot. The strongest C1200 SupCon and D1200 CE probe readouts were 0.774 and 0.772 on 5,268 eyes. These results provide little basis for replacing grade supervision with generic anomaly detection or global contrastive learning.
- Peak historical binary validation AUCs in history.csv are 0.9198 for ConvNeXt Large, 0.9053 for Swin V2 Tiny, 0.8875 for EfficientNet B3, and 0.8113 for frozen DINOv3 ViT-S/16 with a linear probe. These earlier experiments detect any DR and do not establish which teacher is best for the 01 boundary.

## 2. Checkpoint and representation audit

Replay 12 saved five-class models with the same manifest hash, using BF16, 512 px inputs, and batch size 16. For each family, compare one completed run with CLAHE and one without. The best_model.pt checkpoints were selected by binary validation BCE. Historical macro F1 maxima of 0.6287 for Pico and 0.6277 for Tiny correspond to different checkpoints. Runs also differ in epochs and configuration, so the CLAHE comparison is observational.

For true grade pairs 01 and 23, score the higher grade minus the lower grade logit. Positive-class prevalence is 8.65% and 13.92%, respectively. Pairwise AP, one-vs-rest grade AP, and five-class F1 measure distinct properties.

| Model | AP01 with / without CLAHE | AP23 with / without CLAHE | Macro F1 without CLAHE | 1→0 / 3→2 without CLAHE |
|---|---:|---:|---:|---:|
| ConvNeXt Tiny | 0.4727 / 0.4896 | 0.5816 / 0.5825 | 0.5842 | 194 / 76 |
| ConvNeXt V2 Pico | 0.4719 / 0.4674 | 0.6223 / 0.6289 | 0.5980 | 205 / 51 |
| ConvNeXt V2 Atto | 0.4032 / 0.4325 | 0.5709 / 0.5875 | 0.5836 | 223 / 64 |
| MobileViT S | 0.4209 / 0.4485 | 0.5573 / 0.5638 | 0.5382 | 224 / 69 |
| MobileNetV3 Large | 0.3268 / 0.3298 | 0.5272 / 0.5292 | 0.5099 | 235 / 68 |
| EfficientNetV2 B3 | 0.2901 / 0.3031 | 0.5030 / 0.5139 | 0.4883 | 253 / 77 |

[Full confusion matrices, epochs, parameters, AUC, AP, and probe results](../../runs/lens-v4-pilot/checkpoint_audit.csv) · [Audit script](../../runs/lens-v4-pilot/checkpoint_audit.py).

Capture the final linear layer input. For each task, sample 256 training examples per grade, using at most one image per patient within a grade. Fit standardization and ridge regression with α=512 exclusively on those 512 observations. Evaluate on the full validation pair. Fixed regularization and different feature widths limit comparability. The probe tests linearly accessible information with a small training sample.

| Representation | AP01 Ridge | AP23 Ridge |
|---|---:|---:|
| Detail 1024, epoch 15 | **0.4511** | 0.4858 |
| V2 KD, epoch 72 | 0.4201 | 0.5444 |
| Pico without CLAHE | 0.4415 | **0.6156** |
| Tiny without CLAHE | 0.4108 | 0.5233 |
| Atto without CLAHE | 0.3839 | 0.5727 |
| MobileViT S without CLAHE | 0.3672 | 0.5630 |
| DINOv3, auxiliary readout | 0.1221 | 0.5233 |

[LensNet results](../../runs/lens-v4-pilot/lens_ridge.csv) and [DINOv3 results](../../runs/lens-v4-pilot/dino.csv). The historical DINOv3 cache lacks IDs. The audit verified sample counts and the entire binary label sequence against reference training and validation before selecting clean_dataset images. This offers weaker assurance than matching filenames. The readout was excluded from training.

Pico without CLAHE (8.56 million parameters) was selected because its margin and probe gave consistent DR23 results. Pico with CLAHE performed similarly. The comparison cannot isolate effects from the block architecture, FCMAE, training configuration, or preprocessing. For DR01, the local encoder was better supported by its historical direct DR0–DR1 supervision.

### Two low-cost checks before selecting the architecture

1. **Separate information sources.** [Logistic regression on embeddings](../../runs/lens-v4-pilot/complement.csv) after training-only standardization, with C=0.01. G alone (192 V2 KD features) gave AP01 0.4430, L alone (256 Detail 1024 features) 0.5180, and both together 0.4630. Adding the 76 auxiliary features gave 0.4608. [Conditional regressions](../../runs/lens-v4-pilot/factor.csv), in group/01/23 order, produced macro F1 and DR1 F1 of 0.6083 and 0.3496 for G/G/G, 0.6122 and 0.3670 for G/L/G, and 0.6052 and 0.3364 for GL/GL/GL. This pilot informed the choice of connections.
2. **Original image and region selection.** The [pilot](../../runs/lens-v4-pilot/roi_pilot.csv) used 80 DR0 and 80 DR1 images from 160 distinct validation patients. The [code](../../runs/lens-v4-pilot/roi_pilot.py) uses eight MA peaks after neighborhood suppression, eight independently sampled FOV points, or 4+4. The existing afb2708d segmenter ran locally without storing maps. The same region, corresponding to 128 px on the 1024 grid, was extracted from the original and resized image. Both were resized to 288 px, processed with CLAHE, and evaluated by the frozen specialist. AUC from 1024 to original was 0.564 → 0.566 for MA, 0.514 → 0.543 for independent sampling, and 0.580 → 0.583 for the hybrid. The hybrid ΔAUC interval was [−0.044, 0.048] from 1,000 stratified draws. Field of view, window count, and local CLAHE differ from specialist training. This tests an existing readout under domain shift. Localization quality and retraining on annotated patches are outside its scope. The results do not justify full ROI extraction at this stage.

## 3. How prior work informs LensNet

| Published evidence | Implication for this project |
|---|---|
| [Sun et al., LAT, CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Sun_Lesion-Aware_Transformers_for_Diabetic_Retinopathy_Grading_CVPR_2021_paper.pdf) used ResNet50, 512 px inputs, and learned lesion filters. On the EyePACS split of 35.126 / 10.906 / 42,670, they reported QWK of 0.893 and 0.884 on two evaluation subsets. Module ablations were on Messidor-2. | Image-level labels can support localization learning. These results do not estimate DR1 macro F1 on our split. Preserve local information before joint compression. |
| [Huang et al., Lesion-based Contrastive Learning](https://arxiv.org/pdf/2107.08274) used lesion patches and grading at 512 px. With full training data, fine-tuned QWK reached 0.8322 versus 0.8310 for conventional supervision. With 1% of the data, the best variant reached 0.6837 versus 0.5336. The detector omitted MA. SSL included unlabeled validation images. | The low-label gain is promising. Omission of MA limits application to DR1. Their SSL protocol is not applied to our validation cohort. |
| [Zhou et al., RETFound](https://www.nature.com/articles/s41586-023-06555-x) describe pretraining on over 900,000 fundus images, 9.8% from Kaggle EyePACS. | Check image overlap even with SSL. These weights were not used as an independent baseline. |
| [Multi-Task Learning for DR Grading and Lesion Segmentation, AAAI 2020](https://cdn.aaai.org/ojs/7035/7035-13-10264-1-10-20200526.pdf) reports mild-DR ROC of 0.8994 on IDRiD and 0.5844 on SiDRP. The authors used a custom balanced grading subset derived partly from Kaggle. | Lesion supervision may improve features, but the large cohort effect limits transfer of these estimates. Local supervision datasets need verified IDs, MA annotations, and separate evaluation. |
| [Shen et al., GMIC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7828643/) uses saliency maps, high-resolution ROIs, and gated attention in mammography. [Lin et al., FPN](https://arxiv.org/pdf/1612.03144) combines semantic features with fine spatial grids for COCO detection. | These studies motivate field-of-view comparisons and retaining a detail branch. Neither domain provides an effect estimate for EyePACS. V2 already uses top-down fusion. |
| [Bertinetto et al., CVPR 2020](https://openaccess.thecvf.com/content_CVPR_2020/papers/Bertinetto_Making_Better_Mistakes_Leveraging_Class_Hierarchies_With_Deep_Networks_CVPR_2020_paper.pdf) factor probabilities over a hierarchy. [Zhao et al., DKD](https://arxiv.org/pdf/2203.08679) separate distillation terms for image classification. | This motivates separating group risk and conditional margins. The 01, 23, and 4 groups and KL on 23 are project-specific hypotheses. The experiment uses its own losses. |
| [Yang et al., Focal and Global KD](https://arxiv.org/pdf/2111.11837) separate object and background regions in detector distillation. [Krause et al., Ophthalmology](https://pubmed.ncbi.nlm.nih.gov/29548646/) found missed MA (36%), artifacts (20%), and misclassified hemorrhages (16%) among 193 grading disagreements. | Without local annotations, transferred features might reflect either lesions or artifacts. Hence the restricted logit objective. The disagreement figures do not estimate label noise in our dataset. |

## 4. Experimental implementation

The implemented `split` head uses both views on every image. In the earlier bundled [DR0/DR1 hierarchy](../../README.md#validation-only-lensnet-tiny-and-detail-hierarchy), the global argmax decides whether to call Detail. The respective implementations therefore have different compute paths and decision rules.

```mermaid
flowchart TD
    image["One fundus image"] --> global["Global V2 KD: 3 × 512 × 512<br/>G: 192 features"]
    image --> detail["Detail: 3 × 1024 × 1024 + FOV mask<br/>16 windows → L: 256 features"]
    global --> joined["Concatenate and standardize: 448 features"]
    detail --> joined
    joined -->|"retain G columns"| masses["448 → 64 → 3<br/>Group masses for 01, 23, and 4"]
    joined -->|"retain L columns"| early["448 → 64 → 1<br/>Conditional DR1 within 01"]
    joined -->|"retain G columns"| severe["448 → 64 → 1<br/>Conditional DR3 within 23"]
    masses --> compose["Combine group mass and conditional probabilities<br/>5 log-probabilities"]
    early --> compose
    severe --> compose
    compose --> grade["Argmax over DR0–DR4"]
```

[Model](../../src/classification/lens_v4.py) · [Data, provenance checks, and inference](../../src/classification/lens_v4_data.py) · [Trainer and bootstrap](../../src/classification/train_lens_v4.py) · [CLI](../../scripts/train_lens_v4.py).

The model uses two frozen project encoders. Global G is V2 KD at epoch 72 with 512 px inputs. Local L is Detail at epoch 15 with 16 overlapping 288 px windows on a 1024 px image and a field-of-view mask. The mask identifies valid image support, separate from lesion annotations. The model receives pre-decision feature vectors, bypassing the original classifiers. Inference requires neither Pico nor the external segmenter or its statistics.

Three small networks of size 448 → 64 → 3/1/1 use LayerNorm, GELU, and dropout 0.2, totaling 86,917 trainable parameters. Input masks zero the relevant columns after training-set standardization. All variants have the same tensor shapes and matched initialization within a seed. The number of active input features depends on the control.

| Variant | First head | Second | Third | Distribution and loss |
|---|---|---|---|---|
| flat_g | G | G | G | 5 logits, CE |
| flat_both | G+L | G+L | G+L | 5 logits, CE |
| factor_g | G | G | G | group + conditional 01 and 23, CE |
| factor_both | G+L | G+L | G+L | group + conditional 01 and 23, CE |
| split | G | L | G | group + conditional 01 and 23, CE |
| split_kd23 | G | L | G | split with auxiliary teacher target on 23 |

For flat variants, the first network produces logits for grades 0, 2, and 4, while the other two produce grades 1 and 3. For conditional variants, the first predicts group probability masses by softmax and the others predict log-odds. For masses A, B, and C and conditional probabilities q and r of the higher grade, the five-class distribution is

`[A(1−q), Aq, B(1−r), Br, C]`.

Compute in log space. All five classes compete via argmax for every image. CE is exactly group CE plus the conditional loss for the corresponding pair. Inference needs no labels, routing thresholds, or other classifier outputs. The DR1–DR2 boundary also depends on group probability masses, which limits the factorization.

**DR23 distillation.** The protocol calls for a one-time extraction of the z3−z2 difference on 3,337+535 training images from Pico epoch 7, run 20261204T182219Z-45c9f263, using 512 px crop_resize without CLAHE. For those examples only, replace half of conditional CE with teacher-to-student KL at temperature 2, scaled by T². Other grades and group loss are unchanged. Teacher scores are in-sample, so they may be overconfident. The KD cache excludes validation. The full cache was not computed during this study.

**Comparison protocol.** AdamW, LR 0.0003, weight decay 0.01, cosine schedule, batch size 256, 12 epochs, seeds 42, 43, and 44, and matched shuffling within each seed. The primary comparison uses the end of the fixed budget. A secondary report uses best validation macro F1. Repeated use of this split for model and hypothesis selection, including teacher choice, makes results exploratory. Frozen-vector controls evaluate readout and fusion. They leave the behavior of a shared backbone trained from scratch open.

## 5. Results and compute cost

Metrics are averaged across the three runs without averaging predictions. The study only ran short training runs of new heads on existing vectors.

| Epoch 12 | Macro F1 | F1 DR1 | F1 DR3 | AP01 | AP23 | AP DR1 vs. rest |
|---|---:|---:|---:|---:|---:|---:|
| flat_g | 0.6044 | 0.3264 | 0.4353 | 0.4468 | 0.4806 | 0.3023 |
| flat_both | **0.6121** | 0.3406 | 0.4495 | 0.4691 | 0.4714 | 0.3179 |
| factor_g | 0.6040 | 0.3393 | 0.4461 | 0.4436 | 0.4690 | 0.3054 |
| factor_both | 0.6104 | 0.3465 | **0.4613** | 0.4707 | 0.4601 | 0.3259 |
| split | 0.6109 | **0.3667** | 0.4461 | **0.5158** | 0.4690 | **0.3409** |

[Fixed-epoch results](../../runs/lens-v4-pilot/fixed.csv) · [Best-epoch results](../../runs/lens-v4-pilot/best.csv) · [Confusion matrices for seed 42](../../runs/lens-v4/series/20261212T205916Z-a0fa4330/fixed_42.json) · [43](../../runs/lens-v4/series/20261212T210116Z-391ee3a0/fixed_43.json) · [44](../../runs/lens-v4/series/20261212T210116Z-391ee3a0/fixed_44.json).

- Relative to factor_g, mean DR1→DR0 errors fell from 176 to 167.7 and DR0→DR1 errors from 66 to 54. AP01 improved by 0.0723 [0.0286, 0.1118], DR1 F1 by 0.0274 [−0.0107, 0.0642], and macro F1 by 0.0069 [−0.0010, 0.0147]. AP23 is identical by construction under matched initialization and updates. DR3 F1 also remained identical in these runs.
- Compared with flat_both, ΔAP01 was +0.0467 [0.0063, 0.0867] and Δmacro F1 was −0.0012 [−0.0174, 0.0149]. Compared with factor_both, ΔAP01 was +0.0452 [0.0043, 0.0827]. DR1 ranking improved consistently, with weaker evidence for a gain in final F1.
- After selection by maximum macro F1, flat_both and split reached 0.6159 and 0.6143. Both remained well below 0.70. Split AP23 trailed V2 KD 72 (0.5599) and V2 KD 40 (0.6057). These are also important controls for the teacher variant.
- The [paired 95% intervals](../../runs/lens-v4-pilot/paired_deltas.json) were computed by the [summary script](../../runs/lens-v4-pilot/summary.py) with 2,000 patient bootstrap draws. Each replicate uses the same patient multiplicities for all models and seeds. Metric differences are averaged. The intervals exclude uncertainty from training the backbones and hypothesis selection, and are unadjusted for multiple comparisons.

### Benchmark RTX 4070 Ti SUPER 16 GB

[Raw benchmark](../../runs/lens-v4/benchmark.json) · [Script](../../scripts/benchmark_lens_v4.py). PyTorch 2.11.0+cu128, real preprocessed validation tensors on GPU, BF16 encoders, FP32 head, 5 warmups and 30 repetitions. Timing excludes disk I/O, decoding, and CPU transfer. Median latency is per batch, and throughput uses the total elapsed time.

| Model | Parameters | Batch | Median ms | Images/s | Peak allocated MiB |
|---|---:|---:|---:|---:|---:|
| factor_g | 11 740 700 | 1 | 12.46 | 78.2 | 106 |
| factor_g | 11 740 700 | 4 | 12.22 | 316.5 | 201 |
| factor_g | 11 740 700 | 8 | 10.59 | 661.7 | 301 |
| split | 13 711 613 | 1 | 17.71 | 51.4 | 297 |
| split | 13 711 613 | 4 | 19.45 | 191.8 | 617 |
| split | 13 711 613 | 8 | 37.34 | 213.6 | 1044 |

At batch size 8, throughput falls by about 3.1×. The 16.8% parameter increase understates the compute cost of 16 windows. Comparing image and cached inference on eight images yielded zero decision mismatches and a maximum probability difference below 0.00008. An AdamW step for the split head with GPU-resident tensors at batch size 256 had median duration of 1.92 ms, excluding validation, reporting, and checkpointing.

Keep DR01 specialization as a research direction. The cost of two branches requires evidence of a five-class benefit. Before examining split_kd23 vs. split, the proposed thresholds were AP23 gain ≥0.03, DR3 F1 gain ≥0.02, macro F1 gain ≥0.005, and DR1 F1 drop ≤0.01, with a consistent direction across seeds. Also report differences from flat_both and the earlier V2 KD margin. Extend distillation to other grades only if improved ranking translates to better decisions. If ranking also fails to improve, frozen G may be insufficient for transfer. That does not establish that the teacher is weak.

## 6. Run instructions

Run from the repository root in the existing project environment. Variants without KD load two existing caches. The experiment does not load an external segmenter. The teacher variant requires the historical Pico checkpoint and crop_resize_512 PNG files.

### Teacher experiment

```powershell
Set-Location 'F:\ZPB\eyepacs-dr-classification'
$py = '.\.venv\Scripts\python.exe'
$entry = '.\scripts\train_lens_v4.py'
& $py $entry teacher
if ($LASTEXITCODE -ne 0) { throw 'Pico cache generation failed' }
& $py $entry series --variants flat_both split split_kd23 --seeds 42 43 44 --epochs 12 --batch-size 256
```

The first command writes only 3,872 margins and metadata to `runs/lens-v4/pico23_train.pt`; later calls verify the existing file. The second runs the two inexpensive matched arms and adds KD. The Series directory contains fixed and best readouts plus summary.csv. Use fixed for the primary evaluation. JSON keys versus_... report differences relative to variants listed earlier in the command.

### Reproducing the controls and benchmark

```powershell
& $py $entry series --seeds 42 43 44 --epochs 12 --batch-size 256
& $py .\scripts\benchmark_lens_v4.py --runs .\results\classification\fine_tuning\lens_v4_tiny\lens_v4_tiny_5class_factor_g\20261212T205929Z-8723f1b9 .\results\classification\fine_tuning\lens_v4_tiny\lens_v4_tiny_5class_split\20261212T210007Z-32bf8ab7 --output .\runs\lens-v4\benchmark-repeat.json
```

Without --runs, the benchmark initializes new heads and measures cost with the same encoders. To compare saved checkpoints, use `compare --runs` with run directories at the same seed and budget. --best selects by macro F1. Resume a single run with `resume --run` and the full path printed as Run directory. Resuming a run does not launch subsequent arms.

### Smoke run and tests

```powershell
& $py $entry teacher --sample-per-grade 8
& $py $entry series --variants split split_kd23 --sample-per-grade 8 --batch-size 16 --epochs 2
& $py -m pytest -q -p no:cacheprovider tests/classification/test_lens_v4.py tests/classification/test_training_progress.py tests/classification/test_f2_checkpoint_selection.py tests/classification/test_detail_multitask.py tests/classification/test_lesion_probe.py
```

The smoke run uses 40 images per split and 16 training margins. It writes to separate directories and is not compared with full validation. The checks passed 34 tests and 12 subtests, with one anyio plugin deprecation warning. They cover final partial batch progress, gradient routing, probability sums, CE factorization identity, patient disjointness, rejection of inconsistent caches, resume, and paired bootstrap. Windows temporarily locked history.csv during a rename. Shared file publication retries replacement a limited number of times. The interrupted factor_g run resumed from last_checkpoint.pt.

Results are saved under `results/classification/fine_tuning/lens_v4_tiny/<experiment>/<run_id>`. Checkpoints store head state, normalization, source IDs, and shard hashes without copying the frozen encoders. For image inference, call `load_image_model(run, device, last=True)` with the original project checkpoints, normalized CLAHE 512 and 1024 images, and a binary field-of-view mask. The global-only control requires only the first input tensor. Temporary audits and measurements are stored under runs, separate from source files.
