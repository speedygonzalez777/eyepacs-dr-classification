# EyePACS classification

The project-wide [research index](../research/README.md) links to results, decisions, and the roadmap. This section covers classification methods, reproduction, and audits.

| Area | Documentation |
|---|---|
| Run instructions, data, preset parameters, and resume | [Project README](../../README.md) |
| Transfer learning and evaluation history | [Historical CSV inventory](classification_experiments.csv) · [Artifact migration and verification](result_migration/README.md) |
| LensNet V1 through V3-A | [Architecture and tensor flow](lensnet_generations/README.md#tensor-flow-at-512-px) · [F2 thresholding and ImageNet baselines](lens_tiny_f2_validation.md) · [V3-A and V2 KD audit](lensnet_v3a.md) |
| Knowledge distillation and global–local models | [Five-grade KD](../../README.md#lens-tiny-knowledge-distillation) · [Dual-Tiny fusion](../../README.md#lens-dual-tiny) · [DR0/DR1 routing](../../README.md#validation-only-lensnet-tiny-and-detail-hierarchy) |
| Final held-out classification evaluation | [Clean test protocol, audit and queue](final_test_evaluation.md) |
| LensNet DR2+ from scratch | [Architecture selection, configs and PowerShell commands](lensnet_dr2plus.md) |
| LensNet DR2+ from trained models | [Verified V2 KD baseline, fusion comparison, transfer experiments and locked test](lensnet_dr2plus_transfer.md) |
| Edge deployment | [FP32 ONNX export and Raspberry Pi 3 benchmark](edge_onnx.md) |
| LensNet V4 | [Adjacent grade boundaries and frozen features](lensnet_v4_boundary.md) · [Training on images](lensnet_v4_images.md) · [Prediction fusion and checkpoint comparison](lensnet_v4_prediction_fusion.md) |
| EyePACS ensembles | [Four classifiers, soft voting and patient-level stacking](eyepacs_ensemble.md) · [Interactive comparison](../../runs/lens-ensemble/20261215T141736Z-33e58a27/report.html) |
| Final V2 continuation | [Four frozen teachers, matched CE control and resumable queue](lensnet_multi_teacher.md) |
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

## Training console contract

The [repository contract](../../AGENTS.md#classification-training-console) contains the exact five-class, binary, and early-stopping blocks. [The shared reporter](../../src/classification/training_progress.py) owns every epoch label and numeric format. Each loop reports the current trainable parameter count after applying its freezing schedule. The in-place `Training:` bar reports running loss on stderr and advances once per physical batch. Completed epoch blocks go to stdout.

| Training path | Epoch summary |
| --- | --- |
| Transfer-learning baselines and DINOv3 linear probe | Binary |
| LensNet V2 Tiny, Detail 1024 and V1 Tiny DR2+ | Binary DR2+ |
| Five-grade baselines, Lens Nano/Tiny/Base, the capacity-matched LensNet V1, V2, V3-A, Dual-Tiny, and the routed DR0/DR1 specialist | Five-class, including KD and specialist presets |
| LensNet V4 frozen-feature and image-based heads, including boundary KD | Five-class |
| LensNet V2 frozen and lesion-feature probes, Detail re-pooling, Detail Joint and 5-class Scratch, and HEM OOF global branch | Five-class |
| Detail DR0/DR1, 768 and 1024 fine-tuning, Detail DR01 Scratch, Detail Multitask and HEM OOF detail branch | Binary DR0/DR1 |
| Linear and MLP severity probes | Binary DR2+ |
| Detail DDR lesion pretraining and the spatial MA probe | Localization losses |
| Autoencoder V1, inpainting V2, retinal restoration and its matched comparison | Reconstruction losses at the protocol's validation cadence |
| Retinal metric feasibility, long training and locked continuation | Update counters and training loss |

For five-class runs, validation grade metrics use all five grades, and the binary rows use DR-positive versus DR0 on the same roster. Detail DR0/DR1 rows use the two-grade cohort. The severity probes use DR2+ versus DR0/DR1. The standard decision threshold is 0.5. The tuned row uses the F2 operating point from the same validation probabilities, with the run's existing specificity constraint where defined. Trainers with a fixed-threshold evaluation policy fit a reporting point on validation using the shared F2 optimizer and the default 0.90 minimum specificity. The reported point leaves saved decision thresholds, selectors and early stopping under the existing protocol.

The standalone multitask binary block reports the training objective and the combined unweighted validation losses of its two heads. The binary metrics in that block describe the DR0/DR1 head. Lesion, hierarchy, grade-boundary, KD-component and other specialized results remain in the corresponding history and experiment artifacts. Reconstruction and localization objectives use the losses available at the original evaluation cadence. Periods without validation display the training loss.

Report each selected checkpoint after the successful write, using its monitor and destination. Best-checkpoint aliases can produce multiple lines when multiple files are written. Resume repair, fixed-budget snapshots and final-only exports remain available through their original artifacts. OOF emits the checkpoint line when the persisted state contains a new best inner-holdout model.

The previous console tests called the reporter directly, covered only two fixtures, and expected the old output, including KD components, patience messages, and the compact DR0/DR1 BCE rows. An arbitrary formatting API and optional headings let callers bypass the documented convention without failing those tests. The CPU console tests now capture trainer output and compare complete blocks. The source audit discovers epoch and update loops and checks their reporting calls against the set covered by tests. [Console tests](../../tests/classification/test_training_console.py) ? [Source audit](../../tests/classification/test_training_reporting_audit.py)
