# EyePACS classification

The project-wide [research index](../research/README.md) links to results, decisions, and the roadmap. This section covers classification methods, reproduction, and audits.

| Area | Documentation |
|---|---|
| Run instructions, data, preset parameters, and resume | [Project README](../../README.md) |
| Transfer learning and evaluation history | [Historical CSV inventory](classification_experiments.csv) · [Artifact migration and verification](result_migration/README.md) |
| LensNet V1 through V3-A | [Architecture and tensor flow](lensnet_generations/README.md#tensor-flow-at-512-px) · [F2 thresholding and ImageNet baselines](lens_tiny_f2_validation.md) · [V3-A and V2 KD audit](lensnet_v3a.md) |
| Knowledge distillation and global–local models | [Five-grade KD](../../README.md#lens-tiny-knowledge-distillation) · [Dual-Tiny fusion](../../README.md#lens-dual-tiny) · [DR0/DR1 routing](../../README.md#validation-only-lensnet-tiny-and-detail-hierarchy) |
| LensNet V4 | [Adjacent grade boundaries and frozen features](lensnet_v4_boundary.md) · [Training on images](lensnet_v4_images.md) |
| Probes and localization | [V2 probe with a lesion segmenter](lens_v2_lesion_probe.md) · [Detail and DDR](lens_detail_lesions.md) · [Re-pooling](lens_detail_repool.md) · [Spatial readout](lens_detail_spatial.md) |
| Joint training on EyePACS and DDR | [Detail initialized from a checkpoint](lens_detail_joint.md) · [Detail Scratch](lens_detail_joint_scratch.md) |

## Training, validation, and saved-run evaluation

This sequence covers the supervised classification workflow. The preset defines the loss, selection metric, and any threshold fitting. The artifact and evaluation options vary by preset. [Evaluation protocols](../research/protocols.md#comparison-criteria) · [Saved-run evaluation](../../README.md#test-saved-classifiers)

```mermaid
sequenceDiagram
    participant Run as Trainer
    participant Model as Model and optimizer
    participant Val as Validation split
    participant Store as Run directory
    participant Eval as Saved-run evaluator
    Run->>Store: Record effective config and split identity
    loop Each training epoch
        Run->>Model: Forward and update<br/>on train batches
        Run->>Val: Score validation images<br/>without training augmentation
        Val-->>Run: Loss, metrics, and threshold<br/>if fitted on validation
        Run->>Store: Write history and eligible checkpoints
        Note over Run,Store: Selection and early stopping use validation
    end
    opt Explicit saved-run evaluation
        Store-->>Eval: Selected checkpoint,<br/>split, and preprocessing
        Eval->>Eval: Score requested split<br/>at the saved operating point
        Eval->>Store: Save validation or test results<br/>separately
    end
```
