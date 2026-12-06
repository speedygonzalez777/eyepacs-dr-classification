# Experiment history

| Version | Approach | What changed |
| --- | --- | --- |
| V1 | Reconstruction autoencoder | Tested reconstruction error as a disease signal. Original-validation ranking was near chance. |
| V2 | Inpainting | Masked regions and reconstruction residuals retained near-chance ranking on original validation. |
| V3 | Healthy retinal restoration | Learned compact features through restoration, then reused the encoder for grading. Patient exposure from the original split limits reuse of old weights on internal splits. |
| V4 | Custom metric-learning encoder | 768D pooled embedding, 256D projection and supervised objectives. D6000 reached 0.7784 any-DR AUC on original validation. |
| V5 | Dedicated DR0/DR1 specialist | Tested early grading and cascaded decisions on a separately defined endpoint. |
| V6 | Global CNN and resolution-matched MIL | High-resolution MIL had no established advantage over the low-resolution control. Fusion reached 0.6159 early AUC and 0.2071 DR1 F1 on original validation. |
| V7 | Explicit microaneurysm segmentation | Separated predicted lesion candidates from verified lesions and tested lesion-score feasibility. |
| V8 | Lesion-supervised hybrid and transfer learning | ImageNet ConvNeXt plus a fitting-only MLP reached 0.7669 early AUC on the matched 2,974-eye inner panel. Lesion fusion did not improve that screening procedure on its matched subset. |
| V9 | Multi-head student and knowledge distillation | Tested five-grade logit, early and feature distillation. No distillation arm cleared the development extension gates. The final global–local student reached 0.5206 any-DR AUC on 3,258 eligible eyes. |
| V10 | Lesion-aware local trunk and metric learning | The intermediate readout improved early AUC on the primary inner cohort. Local fusion lacked a reproducible early gain. The old reserve had 27 DR1 eyes. |
| V11 | Multi-scale global learning and genuine MA supervision | The selected custom encoder reached 0.7078 any-DR AUC on the new 4,400-eye reserve. MA supervision gave mixed grading changes and zero sensitivity at the locked low-FP operating point. The external ImageNet B0 control reached 0.8590. |
| V11.1 | Independent replay and matched-seed loss ablation | Original JPEG inference reproduced 0.8590 and 0.8616. The three-seed CE comparison used the observed V11 reserve. |

Historical results retain their original endpoints, eligibility and patient cohorts. The chart labels them individually. [History data](../results/historical_results.csv) · [History figure](../../presentation_assets/metric_learning/12_experiment_history/development_history.png)
