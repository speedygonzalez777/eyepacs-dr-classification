# Locked results

| Readout | Parameters | Any-DR AUC / AP / F1 | DR0/DR1 AUC / AP / F1 | Macro F1 / weighted F1 / QWK |
| --- | ---: | --- | --- | --- |
| A · B0 neural | 4,797,057 | 0.8590 / 0.7939 / 0.6996 | 0.6753 / 0.2522 / 0.3249 | 0.5103 / 0.7671 / 0.7037 |
| B · B0 descriptor probe | 4,015,234 | 0.8616 / 0.8097 / 0.7156 | 0.6607 / 0.2792 / 0.3154 | 0.4918 / 0.7718 / 0.6811 |

| Readout | GMAC per eye | GPU median ms | CPU median ms | JPEG + GPU median ms |
| --- | ---: | ---: | ---: | ---: |
| A | 2.007 | 4.628 | 21.67 | 62.31 |
| B | 2.006 | 4.629 | 21.55 | 58.67 |

The benchmark used eight fitting JPEGs, FP32 batch-one RTX 5070 timings and four CPU threads. Multiply-adds count convolution and linear layers. Two FLOPs are reported per MAC. B saves 781,823 parameters relative to A and improves any-DR ranking. A leads on early AUC, early F1 and QWK in this paired deployment comparison. The 21-NN descriptor and projection achieved any-DR AUC 0.8454 and 0.8496 and early AUC 0.6759 and 0.6858, respectively. Their matching early APs were 0.2850 and 0.2377. These original neighbor readouts have no binary F1 operating threshold.

Team comparisons use the team-reported 4,608-eye cleaned holdout and keep validation separate from held-out values. Both CLAHE conditions and all six architectures are in the comparison table. The historical verified V9 distillation results use the 3,258-eye eligible cohort and the 2,974-eye early panel. Common any-DR endpoints can be named across the reports. Their scores come from different patient populations. Team PR-AUC retains its original name and is recorded separately from AP. [Team and V9 comparison](../results/team_comparison.csv) · [Reproduced metrics](../results/reproduction_metrics.csv) · [Per-grade results](../results/per_grade.csv) · [Efficiency](../results/efficiency.csv)
