# EyePACS research knowledge base

As of December 15, 2026. The project studies diabetic retinopathy grading, discrimination between DR0 and DR1, and alternative approaches to representation learning and lesion detection.

| Topic | Document |
|---|---|
| Research questions, methods, and outcomes | [Experiment registry](experiments.md) |
| How to interpret and compare results | [Data and evaluation protocols](protocols.md) |
| Model performance, parameter counts, and compute cost | [Model comparisons](comparisons.md) |
| What worked, what failed, and when to revisit an approach | [Findings and negative results](findings.md) |
| When and why the research direction changed | [Decision history](decisions.md) |
| Work in progress and next steps | [Roadmap](roadmap.md) |
| Publications, datasets, and pretrained weights | [References](references.md) |

## Project status

V2 Tiny trained from scratch achieved 0.79824 validation F2 for DR0–DR1 versus DR2–DR4. The verified V2 KD epoch-73 checkpoint reached 0.83882 under the same minimum specificity of 90%. Fixed V2 + V1 averaging had a small OOF gain with inconclusive paired uncertainty. The transfer comparison prioritizes partial fine-tuning with five-grade supervision and a frozen linear control. Epoch-73 test replay is prepared. [Scratch protocol](../classification/lensnet_dr2plus.md) · [Transfer analysis and evaluation](../classification/lensnet_dr2plus_transfer.md)

The LensNet V1 Tiny augmentation and oversampling factorial is configured. Its four arms share a fixed optimizer budget and the existing tuned F2 evaluation. The sampler and data pipeline have been verified. Training is pending. [Experiment protocol](../classification/lens_v1_augmentation_ablation.md)

The three FP32 ONNX deployments passed desktop CPU parity on the same 20 clean EyePACS test images, four per grade. The edge runner now measures inference-only and JPEG-to-decision latency separately, with resource diagnostics in independent workers. Raspberry Pi measurements are pending. [Edge export and benchmark](../classification/edge_onnx.md)

The [LensNet V1 F2 checkpoint audit](../classification/final_test_evaluation.md#lensnet-v1-checkpoints-selected-by-validation-f2) identifies the saved CE epoch-77 and KD epoch-64 models for the pending clean test comparison.

[Final classification test results](../classification/final_test_evaluation.md#loss-recovery-and-completeness) contain 50 completed clean-split evaluations. The offline audit restores the available checkpoint-epoch training and validation metrics and recovers test losses for five results from saved predictions. Forty-five evaluated checkpoints still need a test-only loss pass. [Consolidated CSV](../../results/classification/final_test_results.csv) · [Column audit](../classification/final_test_completeness.csv)

[Final V2 continuation](../classification/lensnet_multi_teacher.md) has a complete training cache and verified GPU smoke runs. The full KD and CE runs are pending. The four-model probability mean led validation log loss and Brier score. The controlled comparison will measure the value of those targets at fixed student cost.

[Five-grade ensembling](../classification/eyepacs_ensemble.md) improved the primary validation macro F1 from 0.61528 for V4 Split Frozen to 0.62957 for logistic stacking with ConvNeXt-Tiny. The pair won on all ten partitions of the same patients. Its paired 95% difference interval includes zero. Independent confirmation remains open. [Earlier V4 diagnostic](../classification/lensnet_v4_prediction_fusion.md)

- **Transfer learning** has recorded test results under several protocols. On the 4,608-image `clean_dataset` test split, ConvNeXt V2 Pico with CLAHE achieved 0.619 macro F1 and ConvNeXt-Tiny without CLAHE achieved 0.925 ROC-AUC for DR0 vs. DR1–4. These metrics measure different endpoints. [Transfer learning comparison](comparisons.md#clean_dataset-test--five-class-classifiers)
- **LensNet and hierarchies** have their most complete audits on the reused `clean_dataset` validation split. KD improved V2 in the matched epoch-60 comparison. V4 split improved DR0–DR1 ranking, with no demonstrated macro F1 advantage over flat_both. [LensNet audits](experiments.md#lensnet-audits-and-hierarchies)
- **Local representation learning** improved lesion localization on DDR, but the evaluated transfer weakened DR0–DR1 ranking on EyePACS. The five-grade Detail Scratch pair is complete. The selected MultiTask classifier and EyePACS encoder are preserved for standalone inference and transfer. [Status and protocol](experiments.md#detail-localization-and-multitask-learning) · [Preserved classifier and encoder](../classification/lens_detail_joint_scratch.md#preserved-five-grade-multitask-classifier-and-encoder)
- **Anomaly detection and metric learning** span reconstruction of DR0 eyes and supervised CE and SupCon readouts. RGB residuals performed poorly. V3 feature discrepancy improved ranking, and CE led the primary 256D readout on original validation. [V1–V4 research report](eyepacs_anomaly_research_summary.md)

## Where to document research

Maintain research questions, status, comparisons, findings, and decisions here. The project [README](../../README.md) covers the environment, data, and run instructions. Detailed classification reports, measurements, and implementation notes live in [docs/classification/](../classification/). Reconstruction and anomaly detection reports live in [autoencoders/](autoencoders/), [restoration/](restoration/), and [anomaly/](anomaly/). The CSV inventories record per-run metrics. The Markdown registry links to these records and explains how the experiments compare.

After a significant result, add or update the [registry](experiments.md) entry with the run ID and source links. Update any finding, decision, or roadmap item affected by the result. Record interrupted runs, unmet criteria, and the conditions that would justify revisiting an approach. [Repository guidance](../../AGENTS.md)
