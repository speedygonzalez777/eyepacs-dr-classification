# Classification result migration

The migration moved **268 files from 30 directories**, including 88 checkpoints. All checkpoint SHA-256 hashes matched before and after the move. Each saved model state was loaded with `strict=True` and checked on synthetic input. The DINOv3 checkpoint contains only head parameters, so the saved head was evaluated on an input embedding. The selected multitask hierarchy was also checked with the original global KD checkpoint. [Path mapping](../../../results/classification/path_migrations.json) · [SHA-256](sha256.csv) · [Checkpoint and state verification](verification.json)

## Result layout

```text
results/classification/
  from_scratch/<model>/<experiment>/<run_id>/
  transfer_learning/<model>/<experiment>/<run_id>/
  knowledge_distillation/<model>/<experiment>/<run_id>/
  fine_tuning/<model>/<experiment>/<run_id>/
  hierarchy/<model>/<experiment>/<run_id>/
```

| Category | Criterion | Examples |
|---|---|---|
| `from_scratch` | Random initialization without a teacher or routing | Tiny CE, Dual-Tiny, V2, V1 Capacity Matched, standalone Detail |
| `transfer_learning` | Weights from outside the EyePACS task, regardless of backbone unfreezing scope | ImageNet initialization, frozen DINOv3 with a linear head |
| `knowledge_distillation` | The student training objective uses an active teacher | Tiny KD, Tiny KD with ordinal loss |
| `fine_tuning` | An EyePACS checkpoint initializes parameter training in a new experiment | Detail 768 and Detail 1024 |
| `hierarchy` | Training or assembly of a routing system with separate branches | DR01 Specialist, Multitask 1024, fusion and hierarchy bundles, Lens-HEM OOF |

For combined methods, order of precedence is hierarchy, KD, fine-tuning from an EyePACS checkpoint, external transfer, then random initialization. New runs record the category, initialization, and techniques in metadata. Migrated runs have separate metadata because their historical configuration may be compared byte for byte with checkpoint state. Seven flat ImageNet archives and the historical DINOv3 run were assigned `legacy` IDs within separate experiments. Diagnostics, local infrastructure trials, and the unexecuted 5-fold OOF plan retain their directories. [Classification of migrated runs](methods.json)

## Dependencies and resume

- Before migration, local Python and WSL processes, GPU entries in `nvidia-smi`, queue lock availability, and terminal queue status were checked. Python processes belonged to frozen-representation probes. The source directories had no active training writes or temporary checkpoints.
- Verified dependencies were Tiny KD → ConvNeXt teacher, DR01 Specialist → Tiny KD epoch 72, Detail 768 → Dual epoch 56, Detail 1024 → Detail 768, and Multitask → Detail 1024 and Tiny KD. References in loaders, hierarchy scripts, and reports were updated. Historical metadata preserves original provenance. `resolve_result_path` supports historical aliases in the CLI and dependent checkpoint loaders. Links from outside the repository should use the mapped paths.
- The Capacity Matched run under `from_scratch` contains epochs 1–71 and the final state. The original post-epoch-44 state, history, and checkpoints are under `segments/original`. The old artifact path identifies the snapshot. Using `--resume` through that path resolves to the complete run. The old `runs/resume` points directly to the complete run.
- Model, AdamW, and scheduler restoration was verified for states 44, 71, and 72. On isolated copies of V2 and Capacity Matched, `--resume` recognized early stopping and exited without another epoch. A regression test checked the trajectory and recovery from an interrupted write using synthetic data. Older runs that retained only best checkpoints and inference exports lack the full state required by `--resume`.
- Standard `--evaluate-validation --use-best-macro-f1` on copies of both runs reproduced the archived results on 4,626 images. V2 at epoch 60 reached macro F1 0.56296049 and QWK 0.77539594. Capacity Matched at epoch 59 reached 0.47373389 and 0.67682693, respectively. Outputs were written to temporary directories.
- Regression tests cover both console formats and the physical batch counter. Additional results, including hierarchy diagnostics, remain in CSV. Published states and weights retained matching SHA-256 hashes.

```powershell
python -B scripts/verify_classification_migration.py
python -B -m pytest tests/classification/test_result_paths.py tests/classification/test_training_progress.py tests/classification/test_lens_net_v2.py -q
```
