# Methodology

The study used EyePACS grades 0–4. A patient could contribute both eyes to one role. The locked V11 allocation used 9,918 fitting eyes from 4,959 patients, 2,090 selection eyes from 1,045 patients, 2,090 calibration eyes from 1,045 patients, and 4,400 reserve eyes from 2,200 patients. The reserve grade counts were 3,139, 346, 704, 121 and 90. Its early endpoint uses the 3,485 DR0/DR1 eyes, including 346 positives.

Fitting supplies ImageNet fine-tuning, normalization of the learned representation, linear probes and kNN references. Selection tracks the learning curves and provides development metrics. Calibration sets positive-slope probability maps and thresholds that maximize binary F1. The published B0 checkpoint is fixed at 3,400 updates. V11.1 regenerated original predictions from the reserve JPEGs and kept new comparisons exploratory because the reserve was already observed.

Any-DR is the common score `1 − p(DR0)`. Referable DR uses `p(DR2)+p(DR3)+p(DR4)`. DR0 versus DR1 uses a separate score restricted to eyes with those reference grades. AUC is ranking performance and AP is average precision. The five-grade prediction is calibrated argmax. Macro F1 weights grades equally and weighted F1 uses grade support. QWK weights grade disagreements quadratically. Patient-bootstrap intervals draw whole patient groups jointly across arms.

[Cohort audit](LEGIT_CHECK.md) · [Evaluation implementation](../evaluation/metrics.py)
