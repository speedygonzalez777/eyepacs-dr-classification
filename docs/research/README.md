# EyePACS research knowledge base

As of December 13, 2026. The project studies diabetic retinopathy grading, discrimination between DR0 and DR1, and alternative approaches to representation learning and lesion detection.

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

- **Transfer learning** has recorded test results under several protocols. On the 4,608-image `clean_dataset` test split, ConvNeXt V2 Pico with CLAHE achieved 0.619 macro F1 and ConvNeXt-Tiny without CLAHE achieved 0.925 ROC-AUC for DR0 vs. DR1–4. These metrics measure different endpoints. [Transfer learning comparison](comparisons.md#clean_dataset-test--five-class-classifiers)
- **LensNet and hierarchies** have their most complete audits on the reused `clean_dataset` validation split. KD improved V2 in the matched epoch-60 comparison. V4 split improved DR0–DR1 ranking, with no demonstrated macro F1 advantage over flat_both. [LensNet audits](experiments.md#lensnet-audits-and-hierarchies)
- **Local representation learning** improved lesion localization on DDR, but the evaluated transfer weakened DR0–DR1 ranking on EyePACS. Detail Classification Scratch is running, with MultiTask Scratch queued next. The two DR0–DR1-only counterparts are planned. [Status and protocol](experiments.md#detail-localization-and-multitask-learning)
- **Anomaly detection and metric learning** span reconstruction of DR0 eyes and supervised CE and SupCon readouts. RGB residuals performed poorly. V3 feature discrepancy improved ranking, and CE led the primary 256D readout on original validation. [V1–V4 research report](eyepacs_anomaly_research_summary.md)

## Where to document research

Maintain research questions, status, comparisons, findings, and decisions here. The project [README](../../README.md) covers the environment, data, and run instructions. Detailed classification reports, measurements, and implementation notes live in [docs/classification/](../classification/). Reconstruction and anomaly detection reports live in [autoencoders/](autoencoders/), [restoration/](restoration/), and [anomaly/](anomaly/). The CSV inventories record per-run metrics. The Markdown registry links to these records and explains how the experiments compare.

After a significant result, add or update the [registry](experiments.md) entry with the run ID and source links. Update any finding, decision, or roadmap item affected by the result. Record interrupted runs, unmet criteria, and the conditions that would justify revisiting an approach. [Repository guidance](../../AGENTS.md)
