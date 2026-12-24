# Classification training console

All classification training paths use `src/classification/training_progress.py`. The two blocks below are the exact console contract. Preserve their labels, order, casing, spaces, separators, line breaks, and numeric precision.

Five-class classification

```text
Epoch 59/80
Trainable parameters: 1,972,198
Train loss: 0.5639
Val loss: 0.4930
Binary val loss: 0.2949
ROC-AUC: 0.9110 | PR-AUC: 0.8660 | Balanced acc: 0.8401 | Precision: 0.8514 | Recall: 0.7269 | Specificity: 0.9533 | F1: 0.7842 | F2: 0.7488
5-class accuracy: 0.8392 | Macro F1: 0.5506
TN: 3223.0000 | FP: 158.0000 | FN: 340.0000 | TP: 905.0000
Tuned threshold: 0.27259460 | F2: 0.7830 | Recall: 0.7928 | Specificity: 0.9006
Saved best checkpoint (val_5class_macro_f1: 0.5506): <path>
```

Binary classification

```text
Epoch X/Y
Trainable parameters: X,XXX,XXX
Train loss: 0.XXXX
Val loss: 0.XXXX
ROC-AUC: 0.XXXX | PR-AUC: 0.XXXX | Balanced acc: 0.XXXX | Precision: 0.XXXX | Recall: 0.XXXX | Specificity: 0.XXXX | F1: 0.XXXX | F2: 0.XXXX
TN: XXXX.0000 | FP: XXXX.0000 | FN: XXXX.0000 | TP: XXXX.0000
Tuned threshold: 0.XXXXXXXX | F2: 0.XXXX | Recall: 0.XXXX | Specificity: 0.XXXX
Saved best checkpoint (<metric>: 0.XXXX): <path>
```

Early stopping

```text
Early stopping at epoch X. Best <metric>: 0.XXXX
```

- Separate consecutive epochs with one blank line. During training, use the shared in-place `Training:` bar with running loss, physical batch count, rate, and ETA. Advance it once per physical batch, including any final partial accumulation window.
- Compute the main binary row and confusion counts at the standard decision threshold. Compute every value on the tuned row at its displayed threshold, using the existing validation evaluator and the same cohort.
- Print the best checkpoint line after each successful best-checkpoint write. Leave the line out for epochs with no best write. Keep routine snapshots and resume repair outside the epoch output.
- Keep additional losses, specialist metrics, and diagnostics in history and experiment artifacts. Use the fixed reporting functions and supply metrics as values.
- For reconstruction and lesion localization, use the same heading and progress bar with the losses the protocol evaluates. Update-budget representation experiments use the shared update reporting and retain development diagnostics in their artifacts.
- Add a CPU console regression test and register each new epoch or update loop in the reporting audit. Compare complete epoch blocks and check the physical-batch progress separately.

## Research documentation

Write all project documentation, research reports, and experiment summaries in English only, including updates to existing documents.

Use Mermaid diagrams where they clarify architecture, data flow, or experiment dependencies. Keep each diagram near its source explanation, use implementation-verified tensor shapes and English labels, and mark planned work separately from implemented or completed work. Validate Mermaid syntax and GitHub Markdown compatibility when adding or changing a diagram.

After completing a significant experiment, obtaining a new finding, or changing research direction, update the [research knowledge base](docs/research/README.md) in the same work. Record completed, interrupted and negative results in the [experiment registry](docs/research/experiments.md). Include the run ID, dataset and split, preprocessing, evaluation protocol, checkpoint selection and links to the config, history and available artifacts. Mark interim results and unknown fields explicitly. Update the findings, decision log or roadmap when the evidence changes them. For a failed approach, record the criterion it missed and the conditions that would justify repeating it. Keep detailed implementation and reproduction instructions in their existing technical documentation.
