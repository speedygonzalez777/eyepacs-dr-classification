# Research roadmap

As of December 13, 2026. [Index](README.md) · [Run status](experiments.md#detail-localization-and-multitask-learning) · [Negative results](findings.md)

Record proposed criteria before reviewing new results. The source report already specifies the training protocol for the active pair.

Arrows show execution order or evidence prerequisites. Planned work uses dashed outlines. Each label carries its status as of the date above.

```mermaid
flowchart TD
    cls["P0 · Classification Scratch<br/>Running"]
    multi["P0 · MultiTask Scratch<br/>Queued after Classification"]
    review["P0 · Paired report at matched exposure<br/>Pending both runs"]
    only["P1 · Both DR0–DR1-only Scratch variants<br/>Planned"]
    factorial["P1 · Compare the four arms<br/>Planned"]
    confirm["P1 · Replicate the decisive contrast and measure cost<br/>Planned"]
    cheaper["P2 · Lighter single-branch models and CLAHE<br/>Planned"]
    errors["P2 prerequisite · Check error sources"]
    hem["P2 · HEM and routing<br/>Planned"]
    holdout["P3 prerequisite · Establish independent evaluation"]
    anomaly["P3 · Anomaly and metric learning representations<br/>Planned"]

    cls --> multi
    cls --> review
    multi --> review
    review --> factorial
    only --> factorial
    factorial --> confirm
    factorial --> cheaper
    errors --> hem
    holdout --> anomaly

    classDef planned stroke-dasharray: 4 3
    class only,factorial,confirm,cheaper,hem,anomaly planned
```

| Priority and status | Research question | Control and success criteria |
|---|---|---|
| **P0. Detail Classification Scratch running, Detail MultiTask Scratch queued** | Does DDR localization help distinguish DR0 and DR1 when both tasks train a shared encoder from the start? | After pair `20261213T171708Z-3e88747e` completes, read `metrics.csv`, `comparison.json`, and `matched_epochs.csv`. Evaluate the epochs selected by validation AP01 and all common epochs at matched exposure. Compare with Classification and the original Detail (AP01 0.5190 binary, 0.5180 archived five-class readout). The proposed criterion follows the earlier DDR transfer rule: ΔAP01 ≥ 0.01 over control, lower bound of the paired 95% CI > 0, and a drop of at most 0.01 in DR1 F1, each recall measure, and AP23. Report macro F1 and cost. A single-seed result remains preliminary. [Scratch protocol](../classification/lens_detail_joint_scratch.md) · [DDR transfer rule](../classification/lens_detail_lesions.md#transfer) |
| **P1. Two DR0–DR1 Scratch variants, planned** | Does excluding DR2–DR4 from EyePACS training help the early grade boundary or change the effect of DDR? | Use a 2×2 design: five grades or DR0–DR1 only in EyePACS training, with or without DDR. Match the patient split, CLAHE 1024, initialization, augmentation profile, update budget, and common validation subset of 3,381 / 320 eyes. Document DR0/DR1 presentations and include a control with matched exposure to those grades. For the 01 variant, define the binary objective on the margin and omit losses requiring DR2–DR4. DDR remains exclusive to MultiTask. The proposed criterion is ΔAP01 ≥ 0.01 with paired CI lower bound > 0 on prespecified contrasts, with DR1 recall dropping by at most 0.01 at 90% and 95% specificity. Measure whether the DDR effect differs between training scopes. Evaluate five-class macro F1 only for systems that output all grades, such as those using a fixed global router. |
| **P1. Confirm gains and cost after P0/P1** | Does the gain persist across seeds and against a cheaper model under matched conditions? | Repeat only the decisive contrast at matched seeds. Freeze the selection criterion, operating point, and budget. Use comparable measurements of quality, time, and VRAM and a cohort with verified access history that was kept out of selection. Require a consistent AP01 effect and no attributable degradation beyond the P0/P1 tolerances in other key metrics. [Protocols](protocols.md#comparison-criteria) |
| **P2. Cheaper single-branch models and data, after the Detail comparison** | Can V2 fusion with narrower S3/S4 stages or a lighter block deliver similar quality at lower cost? When does CLAHE help? | Vary one factor per contrast. Use V2 KD and lightweight transfer baselines. Match batch size, inputs, and profiling stack. The proposed architecture criterion is a measured cost reduction with changes in macro F1 and AP01 no worse than −0.01. For CLAHE, freeze the roster and select the primary endpoint before comparison. [Ablations](../classification/lensnet_generations/README.md#follow-up-experiments-by-research-value) · [Transfer test](comparisons.md) |
| **P2. HEM and routing, after checking error sources** | Does weighting based on training OOF predictions help DR1, and does an auxiliary head detect advanced cases sent to the 01 branch? | Use patient-level training folds, track distinct error types, and retain a baseline without weighting or routing. The proposed criterion is a positive paired difference in AP01 or DR1 F1 with preserved QWK and controlled false promotions. [OOF plan](../../runs/lens-hem-oof-5fold/plan.json) · [Earlier hierarchy](../../README.md#multitask-detail-specialist-at-1024-px) |
| **P3. Anomaly and metric learning representations, after establishing independent evaluation** | Do restoration features or spatial readouts complement a supervised model on a new cohort? | Retain CE 256D, SupCon 768D, and V3 cosine as separate controls. Require improvement on a prespecified metric on a cohort held out from selection, with background and image quality controls. Reconstruction error alone is insufficient. [Results and limitations](eyepacs_anomaly_research_summary.md) |
