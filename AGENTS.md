# Classification training console

The console contract applies to all current and future classification training presets. Use the shared `src/classification/training_progress.py` reporter. The reference presets are `lens_tiny_5class_kd_f2` for five-class classification and `lens_detail_dr01_finetune_1024` for binary classification.

- Preserve the reference summary's metric names and order, numeric precision, line breaks, and separators. Emit conditional lines only when the corresponding metrics are produced by the preset. Keep additional diagnostics in the saved history.
- Preserve the shared `tqdm` bar with the running training loss, physical batch count, rate, and ETA. Advance it once per processed physical batch, including the final partial accumulation window.
- Report the epoch and total, metrics after each epoch, saved model checkpoints, and early stopping through the shared reporter. New model variants and workflows, including OOF, use the same format as their reference task.
- Cover both reference formats and physical batch progress in the console regression tests.

## Research documentation

Write all project documentation, research reports, and experiment summaries in English only, including updates to existing documents.

Use Mermaid diagrams where they clarify architecture, data flow, or experiment dependencies. Keep each diagram near its source explanation, use implementation-verified tensor shapes and English labels, and mark planned work separately from implemented or completed work. Validate Mermaid syntax and GitHub Markdown compatibility when adding or changing a diagram.

After completing a significant experiment, obtaining a new finding, or changing research direction, update the [research knowledge base](docs/research/README.md) in the same work. Record completed, interrupted and negative results in the [experiment registry](docs/research/experiments.md). Include the run ID, dataset and split, preprocessing, evaluation protocol, checkpoint selection and links to the config, history and available artifacts. Mark interim results and unknown fields explicitly. Update the findings, decision log or roadmap when the evidence changes them. For a failed approach, record the criterion it missed and the conditions that would justify repeating it. Keep detailed implementation and reproduction instructions in their existing technical documentation.
