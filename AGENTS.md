# Classification training console

The console contract applies to all current and future classification training presets. Use the shared `src/classification/training_progress.py` reporter. The reference presets are `lens_tiny_5class_kd_f2` for five-class classification and `lens_detail_dr01_finetune_1024` for binary classification.

- Preserve the reference summary's metric names and order, numeric precision, line breaks, and separators. Emit conditional lines only when the corresponding metrics are produced by the preset. Keep additional diagnostics in the saved history.
- Preserve the shared `tqdm` bar with the running training loss, physical batch count, rate, and ETA. Advance it once per processed physical batch, including the final partial accumulation window.
- Report the epoch and total, metrics after each epoch, saved model checkpoints, and early stopping through the shared reporter. New model variants and workflows, including OOF, use the same format as their reference task.
- Cover both reference formats and physical batch progress in the console regression tests.
