# EyePACS: full validation of frozen WideResNet and PatchCore features

Follow-up to the [pilot report](pretrained_patch_anomaly.md) and the [V1/V2 research summary](../eyepacs_anomaly_research_summary.md).
Full validation covered 5,268 eyes from 2,634 patients. Grade counts for 0–4 were 3,865 / 367 / 798 / 133 / 105, with 26.63% DR prevalence. Every variant used the original 250 healthy reference eyes, 8,000 candidate vectors, a 4,096-vector bank, 512 px images, and frozen ImageNet WideResNet50-2.

## Full validation results

Cells report ROC-AUC / AP. The exploratory endpoint excludes grade 1, leaving 4,901 eyes and 21.14% positives.

| Variant | Local 1-NN aggregation | 0 vs 1–4 | 0 vs 2–4 |
| --- | --- | ---: | ---: |
| WRN, V2 protocol, random bank | MAX | 0.6221 / 0.3689 | 0.6437 / 0.3257 |
| WRN, V2 protocol, random bank | Mean | 0.5727 / 0.3135 | 0.5805 / 0.2601 |
| WRN, V2 protocol, random bank | Top 5% | 0.6284 / 0.3694 | 0.6541 / 0.3279 |
| PatchCore, random bank | MAX | 0.6229 / 0.3778 | 0.6485 / 0.3373 |
| PatchCore, random bank | Mean | 0.5750 / 0.3212 | 0.5822 / 0.2686 |
| PatchCore, random bank | **Top 5%** | **0.6358 / 0.3863** | 0.6626 / 0.3479 |
| PatchCore, coreset | MAX | 0.6188 / 0.3719 | 0.6461 / 0.3291 |
| PatchCore, coreset | Mean | 0.5853 / 0.3263 | 0.5961 / 0.2742 |
| PatchCore, coreset | Top 5% | 0.6349 / 0.3854 | 0.6633 / 0.3460 |

The pilot selected MAX as the comparison aggregation. In full validation, random-bank top-5% aggregation achieved the strongest AUC and AP on the primary endpoint. This result was identified retrospectively. For this variant, 2,000 patient bootstrap samples gave 95% intervals of [0.6155, 0.6565] for AUC and [0.3545, 0.4181] for AP.
WRN/V2 (`results/pretrained_patch_anomaly/full_matched_random_20261125T015537_773727Z/metrics.json`, private archive) ·
Random PatchCore (`results/pretrained_patch_anomaly/full_patchcore_random_20261125T020112_684100Z/metrics.json`, private archive) ·
PatchCore coreset (`results/pretrained_patch_anomaly/full_patchcore_coreset_20261125T020646_659997Z/metrics.json`, private archive)

## Image quality audit

Using the same saved PatchCore top-5% scores, AUC/AP were 0.6621 / 0.4277 among the 4,626 eyes retained by the manifest and 0.4566 / 0.2418 among 642 rejected eyes. Healthy eyes in EyeQ Usable and Reject generally scored higher than those in Good. This is an observational association among image quality, anomaly scores, and subgroup composition. The planned comparison evaluates the original bank and a bank restricted to retained healthy references on the same original validation cohort.
Audit and commands (`results/quality_audit_20261128_4c28c9/REPORT.md`, private archive) ·
Metrics and intervals (`results/quality_audit_20261128_4c28c9/analysis/subgroup_metrics.csv`, private archive)
