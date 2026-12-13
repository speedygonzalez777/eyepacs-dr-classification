# Experiment registry

[Index](README.md) · [Data and protocols](protocols.md) · [Comparisons](comparisons.md)

Each row covers a research question or a series of variants. Run IDs, per-epoch metrics, and full configurations remain in the source CSVs, JSON files, and reports. **Result recorded** includes negative outcomes. **Partial** indicates documented progress without confirmed completion. **Technical check** denotes a smoke run or benchmark. **Configured** indicates a preset without a confirmed result. Active statuses reflect the date of the last update. Paths under `runs/` and newer result directories may require local access. See [gaps and availability](#gaps-and-availability).

## Transfer learning, data, and training strategies

| Series and question | Configuration and evaluation | Status and result | Artifacts |
|---|---|---|---|
| ConvNeXt-Large input and regularization variants | Binary DR, ImageNet, full or partial fine-tuning, crop, CLAHE, and green Ben. Separate LR, weight decay, and dropout variant. | **Recorded / partial**. Historical full-model tests lack versioned membership. Partial scored lower under its own original 5,270-image test protocol. Crop Ben has a configuration entry without a separate run. | [Run CSV](../classification/classification_experiments.csv) · [Large results](../../results/classification/transfer_learning/convnext_large/) · [Preprocessing notebook](../../notebooks/preprocessing_tests.ipynb) |
| ConvNeXt-Base overfitting | CLAHE 512, AdamW, full fine-tuning baseline, plateau scheduler, gradual unfreezing, and their combination | **Recorded / partial / configured**. Scheduler test ROC-AUC 0.9171. Gradual unfreezing 0.9102 for the longer of two original 5,270-image runs. Some scheduler starts completed zero epochs and some presets have no run. | [CSV](../classification/classification_experiments.csv) · [Configurations, histories, and tests](../../results/classification/transfer_learning/convnext_base/) · [Protocol](../../README.md#convnext-base-overfitting-experiments) |
| EfficientNet-B3 unfreezing scope | Binary DR, CLAHE 512, partial vs. full, differential learning rates, dropout, AdamW, and AMP | **Partial and technical failure**. On original 5,270, full achieved 0.8910 ROC-AUC and partial 0.8260. A separate full start hit FP16 overflow during validation before saving a checkpoint. | [CSV](../classification/classification_experiments.csv) · [Results](../../results/classification/transfer_learning/efficientnet_b3/) · [Diagnostics](../../results/classification/diagnostics/efficientnet_b3/) |
| ConvNeXt-Tiny regularization and objectives | Binary regularized full vs. partial, BF16, dropout, and fixed train-eval sample. Five-class CE with selection by binary BCE, with or without CLAHE. | **Recorded / partial**. On original 5,270, binary full reached 0.9172 ROC-AUC vs. 0.8447 partial under different training trajectories. Five-class results are separate for original and clean. | [CSV](../classification/classification_experiments.csv) · [Tiny results](../../results/classification/transfer_learning/convnext_tiny/) · [Fixed train-eval sample](../../manifests/train_eval/convnext_tiny_seed42.csv) |
| Dataset cleaning and cohort selection | EyeQ, AutoMorph, and manual review. Historical train-only filters and three current manifests. | **Recorded / configured**. Tiny with the extended train-only filter scored 0.5785 test macro F1 on original 5,270. Two unfiltered runs scored 0.6009 and 0.6107. No run is archived for the EyeQ-only variant. | [Protocols and manifests](protocols.md#cohorts-and-provenance) · [CSV](../classification/classification_experiments.csv) · [EDA](../../notebooks/dataset_eda.ipynb) |
| ConvNeXt V2 Pico and Atto, EfficientNet V2 B3, MobileNetV3-Large, MobileViT-S | ImageNet, full fine-tuning, five-class CE, selection by validation binary BCE, BF16, 512 px with CLAHE or crop only, `clean_dataset` | **Results recorded**, alongside attempts with configuration or history only. Twelve comparable tests including ConvNeXt-Tiny, with metrics and run links. | [Test results](comparisons.md#clean_dataset-test--five-class-classifiers) · [Presets](../../README.md#imagenet-five-grade-experiments) |
| SwinV2-Tiny | ImageNet, binary classification, CLAHE, historical test | **Result recorded**. ROC-AUC 0.9056, AP 0.8569. Cohort membership could not be reconstructed. | [CSV](../classification/classification_experiments.csv) · [History and test](../../results/classification/transfer_learning/swin_v2_tiny/swin_v2_tiny_crop_clahe_resize/legacy/) |
| DINOv3 ViT-S/16 | Frozen LVD-1689M backbone, cached embeddings, trained binary head, CLAHE 512, no random augmentation | **Result recorded**. Historical test ROC-AUC 0.8096 and AP 0.6994. Cohort membership could not be reconstructed. | [History and test](../../results/classification/transfer_learning/dinov3_vits16/vits16_crop_clahe_resize/legacy/) · [Protocol](../../README.md#dinov3-linear-probe) |

## LensNet, audits, and hierarchies

The map shows dependencies supported by recorded experiments. Arrows mark weight transfer, feature reuse, or the follow-up motivated by a result, as labeled. The [roadmap](roadmap.md) tracks ongoing and planned work.

```mermaid
flowchart TD
    teacher["ConvNeXt-Tiny teacher<br/>Recorded ImageNet fine-tune"]
    v1["LensNet V1 CE and KD<br/>Recorded"]
    v2["V2 CE and V1 Capacity Matched<br/>Recorded controls and audit"]
    kd["V2 KD and V3-A KD<br/>Recorded"]
    dual["Dual-Tiny CE<br/>Recorded"]
    detail["Detail 768 → Detail 1024 fine-tuning<br/>Recorded"]
    v4["V4 frozen-feature controls<br/>Recorded"]
    img["V4 image training<br/>Partial split result"]
    ddr["DDR localization pretraining<br/>Recorded localization and transfer"]
    diag["Re-pooling and spatial probes<br/>Recorded"]
    teacher -->|"distill"| v1
    teacher -->|"distill"| kd
    v1 -->|"compare backbone and capacity"| v2
    v2 -->|"compare CE with KD"| kd
    dual -->|"reuse the local branch"| detail
    kd -->|"V2 KD global features"| v4
    detail -->|"local features"| v4
    v4 -->|"initialize image heads"| img
    detail -->|"initialize the encoder"| ddr
    ddr -->|"diagnose reduced EyePACS AP01"| diag
```

| Series and question | Configuration and evaluation | Status and result | Artifacts |
|---|---|---|---|
| V1 Nano, Tiny, Base, and ablations | Scratch, CLAHE 512, CE5, DW7/GAP, mixed/GAP, nested GAP and attention, ordinal BCE, balanced DR01 BCE, both auxiliary losses, and no CLAHE. BCE/F2 selection options. | **Histories available for Tiny CE, CE F2, and DR01 F2**. DR01 F2 peaked at 0.7348 validation F2 (epoch 56). Other presets are **configured** without confirmed measurements in the available inventory. | [Variants](../../README.md#lens-net-five-grade-experiments) · [Histories](../../results/classification/from_scratch/lens_tiny/) · [Threshold and error analysis](../classification/lens_tiny_f2_validation.md) |
| V1 Tiny KD and KD + ordinal | CE + KL from ConvNeXt-Tiny epoch 4, T=3, weights 0.5/0.5. Ordinal loss weight 0.1 in the second arm. Validation F2 selection. | **Results recorded**. The audited minimum-CE V1 KD checkpoint (epoch 72) achieved 0.565 validation macro F1. The archived KD + ordinal history spans 89 epochs. | [KD runs](../../results/classification/knowledge_distillation/lens_tiny/) · [Generations report](../classification/lensnet_generations/README.md) |
| V1 Capacity Matched vs. V2 Tiny CE | Matched widths, depths, and schedule, CE5, CLAHE 512. Top-down fusion, gating, attention, PCA48 probes, spectra, errors, and interventions. | **Result recorded**. V2 macro F1 0.563 vs. Capacity Matched 0.474 for a compound architectural change. The Capacity Matched resume is documented. | [Checkpoints, histories, and probes](../classification/lensnet_generations/README.md) |
| V2 Tiny KD and V3-A Tiny KD | Same KD protocol and ConvNeXt-Tiny teacher. V3-A adds gated full-channel filters. V2 KD vs. CE probes include matched epoch 60. | **Results recorded**. At epoch 60, V2 KD reached 0.593 macro F1 vs. 0.563 for CE. Historical maxima are 0.6021 for V3-A (epoch 47 of 59 logged) and 0.6055 for V2 KD (epoch 72 of 73). The report details compute cost. | [Audit](../classification/lensnet_v3a.md) · [Histories and configurations in Git](#gaps-and-availability) |
| Dual-Tiny CE and KD preset | Global 512 and local CLAHE 768, MIL over 9 windows, synchronized transforms, CE with local supervision, F2 selection | **CE result recorded**, 0.589 validation macro F1 at epoch 56. **KD configured** without a confirmed run. | [History](../../results/classification/from_scratch/lens_dual_tiny/lens_dual_tiny_5class_f2/dual-20261207T021419Z-baseline/) · [Audit](../classification/lensnet_generations/README.md) |
| Dual DR01 Specialist | Frozen global V1 KD, newly initialized Detail, weighted BCE on DR0–DR1, soft/conditional/strict modes on five classes | **Result recorded**. Peak conditional AUC01 0.8132 in the history. Global baseline around 0.8146. | [Configuration and history](../../results/classification/hierarchy/lens_dual_tiny_dr01/lens_dual_tiny_dr01_specialist/20261207T181159Z-1407aad5/) · [Selection and threshold rules](../../README.md#lens-dual-tiny-dr0dr1-specialist) |
| Standalone Detail 768 scratch, 768 fine-tune, and 1024 fine-tune | Weighted DR01 BCE. The 768 fine-tune inherits Dual's local branch. The 1024 run starts from the 768 checkpoint. Compares full training recipes. | **Results recorded**. Peak validation AUC01 values of 0.6278 / 0.8213 / 0.8456, respectively. See [comparison](comparisons.md#clean_dataset-validation--dr0dr1-specialists) for epochs and AP. | [Scratch 768](../../results/classification/from_scratch/lens_detail_dr01/) · [Fine-tune 768](../../results/classification/fine_tuning/lens_detail_dr01_finetune/) · [Fine-tune 1024](../../results/classification/fine_tuning/lens_detail_dr01_finetune_1024/) |
| 768/1024 hierarchies, thresholds, and Detail DR01 Multitask 1024 | Routing by V1 KD argmax and a DR01 specialist. The earlier Multitask uses DR01 and DR2–4 heads on the same embedding with nested patient-level calibration and a 5% false promotion limit during fitting. | **Results recorded on reused validation**. The 1024 hierarchy retained epoch 15 and threshold 0.5. Multitask nested OOF achieved 0.5900 macro F1 vs. 0.5824 for old nested OOF, with higher NLL (0.4992 vs. 0.4828). | [1024 decision](../../results/classification/hierarchy/lens_dual_tiny_dr01/hierarchy_1024/1796721614531/decision.json) · [Multitask metrics](../../runs/lens-detail-multitask-audit-20261208T192808Z-e5b4b689/hierarchy_metrics.csv) · [Protocol](../../README.md#multitask-detail-specialist-at-1024-px) |
| Lens-HEM hard examples and OOF | Error analysis, difficulty tails, and complementarity by class. Patient-level folds on the training set. | **Audit recorded, with 3-fold OOF histories and predictions**. No confirmed downstream benefit from weighting. Five-fold OOF is **planned** with fold lists prepared. | [HEM aggregates](../../runs/lens-hem-audit/mining_tail_summary.csv) · [3-fold OOF](../../results/classification/hierarchy/lens_hem/oof_3fold/legacy/) · [5-fold plan](../../runs/lens-hem-oof-5fold/plan.json) |
| V4 frozen features and KD23 | flat_g, flat_both, factor_g, factor_both, split, split_kd23. Matched epoch 12, 3 seeds, patient-level bootstrap. | **Results recorded**. Split improved AP01. KD23 improved AP23 and missed the F1 criteria. | [Controls, configurations, and cost](../classification/lensnet_v4_boundary.md) · [KD23 result](../classification/lensnet_v4_images.md#pico-teacher-evaluation) |
| V4 image training, flat_both and split | 512+1024 CLAHE, gradual unfreezing, CE and embedding drift penalties, state restoration | **Partial for split**. Analysis of epochs 1–11 records declining generalization. **Technical checks** confirmed for flat_both. The available reports do not establish a completed pair. | [Procedure and benchmark](../classification/lensnet_v4_images.md) · [Split trajectory](../classification/lens_detail_lesions.md#baseline) |

## Detail, localization, and multitask learning

| Series and question | Configuration and evaluation | Status and result | Artifacts |
|---|---|---|---|
| Frozen V2 probes with lesion maps | V2 KD baseline probe and features from an external SE-ResNeXt U-Net. RETLES overlap risk and cache throughput checks. | **Result recorded**. On validation, macro F1 went from 0.6141 to 0.6164, AP01 from 0.4406 to 0.4334, and AP23 from 0.4960 to 0.4741. The segmenter checkpoint's sample provenance is incomplete. | [Protocol and revisions](../classification/lens_v2_lesion_probe.md) · [Metrics](../../runs/fundus-lesions/lesion-probe-analysis/saved_metrics.csv) · [Grade-pair bootstrap](../../runs/fundus-lesions/lesion-probe-analysis/adjacent_bootstrap.csv) |
| DDR localization pretraining | Detail 1024, MA/HE/EX/SE, masked focal loss plus presence BCE. Selection on DDR, external IDRiD evaluation, and frozen transfer to EyePACS. | **Result recorded**, epoch 24. Localization macro AP 0.5400 on DDR and 0.5265 on IDRiD. EyePACS probe AP01 fell from 0.5180 to 0.2827. | [Protocol, history, checkpoint, and transfer](../classification/lens_detail_lesions.md) |
| Re-pooling and spatial MA probes | 20 epochs of new pooling on both frozen encoders. 256D/1232D comparisons, maps and local aggregation, Detail/V4 readouts. | **Results recorded**. Re-pooling and spatial readouts recovered some AP01 after DDR, with a gap remaining to the source encoder. Adding MA features to V4 had no convincing benefit. | [Re-pooling](../classification/lens_detail_repool.md) · [Spatial readout](../classification/lens_detail_spatial.md) |
| Detail Classification / MultiTask initialized from checkpoints | Both start from Detail epoch 15 and re-pooling head epoch 20. Eight epochs, CE5 plus pair CE. MultiTask adds DDR with 20% / 30% gradient caps. | **Protocol and smoke checks recorded**, with full paired completion unconfirmed. | [Protocol, weight provenance, and report format](../classification/lens_detail_joint.md) |
| **Detail Classification Scratch** | Random initialization, seed 42, CLAHE 1024, 21,250 `clean_dataset` training images, CE5 + 0.5 CE01 + 0.25 CE23, AdamW, 8 × 4, up to 80 epochs, validation AP01 selection | **In progress**. Pair `20261213T171708Z-3e88747e`. Run directory visible, history unavailable at inspection. No verified final result. | [Protocol](../classification/lens_detail_joint_scratch.md) · [Queue ID](../../runs/lens_detail_joint/queues_scratch/paired-seed42/pair.txt) · [Run directory](../../results/classification/fine_tuning/lens_detail/lens_detail_5class_classification_1024_scratch/20261213T171708Z-3e88747e/) |
| **Detail MultiTask Scratch** | Same classifier initialization, EyePACS exposure, and objective. Adds DDR, masked focal loss, separate BN statistics, and 65% / 90% gradient norm caps. | **Queued after Classification Scratch** in the same pair. No full run directory at inspection. Smoke and benchmark results are recorded. | [Queue order](../../scripts/run_detail_joint.ps1) · [Protocol and paired reporting](../classification/lens_detail_joint_scratch.md) |
| **Detail Classification Scratch DR0–DR1** / **Detail MultiTask Scratch DR0–DR1** | Two analogous arms using the DR0–DR1 EyePACS training subset. The second retains auxiliary DDR localization. | **Planned**, without assigned runs or results. | [Hypothesis, control, and criteria](roadmap.md) |

## Reconstruction, anomaly detection, and metric learning

This line of work has its own V1–V4 naming. The frozen pretrained-bank baseline evaluates ranking independently of the restoration encoder.

```mermaid
flowchart TD
    v1["V1 healthy AE<br/>Weak RGB residual ranking"]
    v2["V2 healthy inpainting<br/>Weak masked residual ranking"]
    bank["Frozen ImageNet patch features<br/>Healthy-reference kNN"]
    v3["V3 synthetic-corruption restoration<br/>Frozen feature discrepancy analysis"]
    v4["V4 metric learning<br/>Frozen V3, SupCon, and CE readouts"]
    v1 -->|"test masked reconstruction"| v2
    v2 -->|"compare a feature-only baseline"| bank
    v2 -->|"change the restoration objective"| v3
    v3 -->|"initialize the V4 encoder"| v4
```

| Series and question | Configuration and evaluation | Status and result | Artifacts |
|---|---|---|---|
| AE V1 global and local residuals | Healthy-only training, crop 256. Three-epoch pilot and a longer run with an epoch-8 checkpoint. Global L1, max patch residual, frozen feature kNN. | **Results recorded**. The longer run stopped after 9 epochs. Validation AUC 0.4807 globally, 0.4957 for the best local residual, and 0.5382 for kNN. The separate pilot test yielded AUC 0.4809. | [V1 log](autoencoders/autoencoder_research_log.md) · [Aggregates](eyepacs_research_results.csv) |
| AE V2 inpainting | 512 px, mask input, hidden pixel L1, epoch 29. FOV boundaries, frozen encoder features, 4/16 masks, stride alignment. | **Full baseline validation and diagnostics recorded**. Mean AUC 0.4703, patch max 0.4945. Mask placement experiments have their own evaluation scopes. | [Method](autoencoders/autoencoder_v2.md) · [Diagnostics](anomaly/frozen_v2_followup.md) |
| PatchCore-inspired healthy reference bank | WideResNet-50-2 random/coreset, ConvNeXt-Large stages 2+3. DINOv2 block 6 in a matched pilot. Quality assessed by stratification and by changing the bank. | **Results recorded**. Random WRN AUC 0.6358 on original validation. Coreset and ConvNeXt scored lower. DINOv2 and WRN were compared on the same 128 eyes. DINOv3 was unavailable to this line of work during the pilot. | [Method and pilot](anomaly/pretrained_patch_anomaly.md) · [Full validation and quality](anomaly/pretrained_patch_anomaly_full_validation.md) |
| Restoration V3 corruptions and capacity | Healthy RGB 512, Perlin and held-out corruption families. 500-step diagnostic, 2000×256 comparison, width/skips, full width-32 run without skips. RGB and feature discrepancy. | **Results recorded**. In the 500-step diagnostic, fitting the training eyes did not generalize to held-out eyes. In the full frozen V3 evaluation, original validation AUC was 0.5152 for RGB vs. 0.6614 for bottleneck cosine. | [Method](restoration/retinal_restoration.md) · [500-step diagnostic](restoration/retinal_restoration_diagnostic.md) · [Capacity and skips](restoration/retinal_restoration_healthy_comparison.md) |
| Metric learning V4, frozen A / SupCon C / CE D | V3 encoder, FOV pooling, 256D/768D, 40 views, patient-level protocol, photometric augmentation. Earlier triplet, CLAHE, and geometric variants. Inner development and locked original validation. | **Results recorded**. D6000 led the primary 256D readout with 0.3892 macro F1. Continuing to C10000 improved the 768D readout while 256D declined. | [Report](eyepacs_anomaly_research_summary.md) · [Aggregates](eyepacs_research_results.csv) · [Configuration](../../configs/retinal_metric_long.json) · [IDs and hashes](eyepacs_reproduction.md#archived-identities-and-fingerprints) |

## Gaps and availability

- The [classification CSV](../classification/classification_experiments.csv) covers the earlier series, including failures and starts with no completed epochs. Later five-class and LensNet runs have separate directories. The [research CSV](eyepacs_research_results.csv) contains representative aggregates for anomaly detection and metric learning. Seven historical classification tests lack archived cohort membership. AE V1 test results are available only for the pilot.
- The V2 KD and V3-A KD configurations and histories are marked as deleted in this working tree. Git commit `1c84b69` retains `config.json` and `history.csv` under `results/classification/knowledge_distillation/lens_v2_tiny/lens_v2_tiny_5class_kd/20261210T221431Z-3a6c6509/` and `results/classification/knowledge_distillation/lens_v3a_tiny/lens_v3a_tiny_5class_kd/20261211T121831Z-d9216402/`.
- Some files under `runs/`, checkpoints, classification histories, and raw predictions are local or access-restricted. The [audit manifest](../classification/lensnet_generations/checkpoint_manifest.csv), [migration map](../../results/classification/path_migrations.json), and [anomaly detection and metric learning archive guide](eyepacs_reproduction.md) preserve checkpoint identities, locations, and SHA-256 hashes. Some older exports lack a complete resume state. Comparable timing, MAC, or VRAM measurements are unavailable for some protocols.

## Adding an experiment

Record the date, preset name and run ID, question or hypothesis, control, and variable under study. Include the status and evidence for it, manifest and split, preprocessing and resolution, initialization, losses, optimizer, and budget. Link the configuration, history, selection criterion and epoch, report, and checkpoint location. Report the evaluation split, metric, threshold, compute measurement conditions, limitations, and decision. For negative outcomes, state what would justify revisiting the approach. Keep configuration details in the run artifact.
