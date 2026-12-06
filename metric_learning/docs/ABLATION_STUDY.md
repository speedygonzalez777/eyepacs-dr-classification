# CE versus CE + SupCon

| Seed | Any-DR ROC-AUC CE → SupCon | DR0/DR1 ROC-AUC CE → SupCon | DR1 F1 CE → SupCon |
| --- | --- | --- | --- |
| 11042 | 0.8557 → 0.8590 | 0.6977 → 0.6753 | 0.2929 → 0.3249 |
| 11099 | 0.8563 → 0.8617 | 0.6867 → 0.7068 | 0.2785 → 0.3412 |
| 11137 | 0.8324 → 0.8467 | 0.6422 → 0.6506 | 0.2411 → 0.2665 |
| Mean ± SD, CE | 0.8481 ± 0.0137 | 0.6755 ± 0.0294 | 0.2708 ± 0.0267 |
| Mean ± SD, CE + SupCon | 0.8558 ± 0.0080 | 0.6775 ± 0.0281 | 0.3109 ± 0.0393 |

Any-DR AUC increased by **0.00766** [0.00180, 0.01388]. DR1 F1 increased by **0.04003** [0.01189, 0.06781]. For early AUC the interval was [−0.01435, 0.01777], and for five-grade macro F1 it was [−0.01926, 0.01216]. Early recall increased by 0.11657. Precision fell by 0.03159 and specificity by 0.04067. The operating point changed alongside the achieved F1.

Results are exploratory on the previously scored reserve. The 2,000 paired patient resamples are conditional on three fitted seed pairs. ImageNet initialization had the largest observed effect in V11. Within B0, it increased any-DR AUC by 0.3411 [0.3182, 0.3652] over the matched scratch run. [Full seed results](../results/locked_report_metrics.csv) · [Paired intervals](../results/locked_mean_paired_intervals.csv)
