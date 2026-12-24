# Final EyePACS classification test evaluation

The [queue plan](final_test_queue.md) lists the checkpoint and run ID for each pending test and each reusable result.
The [consolidated CSV](../../results/classification/final_test_results.csv) is the
input for the later workbook update. The PowerShell entry point starts in the
repository root and uses its virtual environment. Pass the original JPEG directory
with the optional image-directory parameter when the standard local paths are absent.

```powershell
.\scripts\run_final_test_evaluation.ps1
```

Add the audit-only switch to publish the inventory without inference. The audit
writes a dated report under `runs/final-test-evaluation/` with its source
inventory, directory access errors and changes from the previous audit. Every successful or failed model evaluation
publishes the CSV atomically. Rerunning the command resumes the queue from the
verified fingerprint and retries failed rows. The model filter accepts a substring
of the record ID. Detailed errors are stored under the audit output directory.

## Cohort and independence

The original `clean_dataset` manifest remains the source of membership and labels.
Its SHA-256 is `eb1cff9611774ce6e66e8343d545b34fc2c17f93656bb10dad28b39aafb2e1ad`.
The loader checks image IDs, grades, binary labels, patient IDs and split membership
against the versioned original split. It applies the existing keep decisions.

| Partition | Eyes | Patients |
|---|---:|---:|
| Train | 21,250 | 11,469 |
| Validation | 4,626 | 2,489 |
| Test | 4,608 | 2,480 |

The patient sets are pairwise disjoint. The test class supports from DR0 to DR4 are
3,365 / 327 / 718 / 118 / 80. The DR0/DR1 specialists use the 3,692 DR0 and DR1 eyes
from the same manifest. Earlier models retain their original validation cohort for
calibration, after the audit checks its patient separation from the clean test.

The clean test was already scored and published for 12 ImageNet fine-tuning runs.
The research knowledge base uses those results to compare architectures and
preprocessing, so the final report cannot present this cohort as a fresh research
holdout. The clean test patients also appear in the older 5,270-eye reference test,
which is another source of prior exposure. Seven earlier tests lack reconstructible
membership. The examined LensNet generations, hierarchy, probability-fusion and
ensemble reports specify validation inputs for model or fusion selection. This
audit establishes the documented uses and cannot establish how every unlogged
decision was made. [Published comparisons](../research/comparisons.md) ·
[Research decisions](../research/decisions.md) · [Ensemble protocol](eyepacs_ensemble.md)

The current queue fills gaps in the workbook. Valid archived test results take
precedence over checkpoint selection. Their original cohorts, checkpoint epochs
and precision are kept in the CSV. Seven historical reports have aggregate test
metrics with unknown membership. Their dataset is recorded accordingly.

## Checkpoints and metrics

For untested five-grade classifiers, rank the saved compatible checkpoints by
validation Macro F1 and break ties in favor of the earlier epoch. The best
recorded history epoch remains a separate CSV column. Standalone DR0/DR1 Detail uses its original adjacent-grade selection.
The joint DR01 scratch experiment uses AP01. The conditional Specialist uses its
published DR01 ROC-AUC criterion. Native binary models use the historical saved
selector, including validation loss for the ConvNeXt-Tiny pair. The deployed
hierarchies preserve their archived routing and thresholds. Their continuous
probabilities follow the existing conditional-mass evaluation. Hard decisions
populate their confusion matrix.

The replay uses the saved normalization, input sizes and forward precision.
The 768 and 1024 px Detail caches contain development images. When a clean test
cache entry is missing, the repository's existing raw JPEG Detail transform
derives the CLAHE view and field-of-view mask in memory. ImageNet normalization
and the versioned model builders are shared with the archived runs.

Binary PR-AUC is average precision. The standard binary threshold is 0.5. The
additional threshold maximizes validation F2 with the run's saved specificity
constraint or the repository's 90 percent default. The DR1 operating points
use strict DR1-minus-DR0 margin cutoffs at validation specificity targets of
90 and 95 percent. The test reports the actual specificity at each cutoff.
Per-grade AP is one-versus-rest. AP01 and AP23 use the corresponding true-grade
subsets and their high-minus-low logits. Confusion rows are true grades and
columns are predictions. The binary fields on a DR0/DR1 row apply to that
adjacent-grade endpoint. The five-grade fields there are N/A.

The common cost protocol uses resident CUDA tensors, batch size one, 15 warmup
forwards and the existing hierarchy benchmark's median of 75 CUDA event
timings. Peak allocated and reserved memory use MiB. GMAC uses the registered
operator FLOP count divided by two billion. Unsupported operator costs are
outside this estimate. Routed measurements follow a fixed first validation
eye. Ensemble costs measure the joint graph when it fits, with the member MAC
sum available if joint timing is unavailable. The CSV records the device and
benchmark conditions.

## Ensembles and unavailable sources

Voting uses the existing equal rule or the archived simplex grid and tie order.
Logistic and MLP stacking retain the same log-probability inputs, standardization,
hyperparameter grids, prior correction and convergence retry. A final fit uses
all validation patients after the grouped inner procedure with the original
fold-zero seed. Tuned thresholds use the inner held-out scores. The fit and
threshold receipt is written before reading test predictions. Each base test
prediction cache binds the source checkpoint, test manifest, protocol and image
directory. The main V4 replay carries the fixed 50/50 rule. Validation-only
oracles, weight sweeps, conditional diagnostics and the hard-example mining
folds inform the audit but supply no final deployment rule.

The inventory checks live histories, both sides of the migration map, the recorded
checkpoint digests, the supplied Detail ZIP, the local checkpoint exports and
Git-index metadata. The ZIP contains configurations, histories and summaries.
Technical smoke runs and configuration-only presets are recorded as exclusions.
Rows with one or more archived epochs are included even when completion or early
stopping is undocumented.

An authorized audit outside the sandbox reconciled the initial access errors with
the local model inventory. The current workbook queue retains 31 historical test
results and has 50 pending result rows. Three ensemble rules are blocked by
missing test predictions for the protected ConvNeXt-Tiny member. Reuse an exact
stored prediction cache with the matching checkpoint, manifest and ordered eye
IDs for a protected member. The ensemble graph benchmark also respects this
protection. The weighted V2 KD, Detail and V4 Split Frozen vote and the fixed
equal V2 KD / Detail fusion use results from the queued model checkpoints.

Completion is checked using the recorded budget, a saved terminal state, a
published completion artifact, or replay of the archived patience rule.
Single-epoch trials, intermediate stages and runs that did not satisfy an
archived completion condition are excluded. The dated audit records these
scope decisions.

The CSV uses four evaluation statuses. An `existing` final row has the required
matching saved test metrics. An `evaluated` row has a successful new result.
A `failed` row records the error from an attempted replay. An `unavailable`
row either awaits GPU execution (`queue_state=ready`) or has a concrete blocker
(`queue_state=blocked`). Historical rows retain their original test provenance.

## Loss recovery and completeness

The CSV covers 84 rows, including 31 historical results, 50 completed final
evaluations and three blocked ensemble rules. The backfill binds standalone
training and validation values to the test checkpoint epoch, run ID and
architecture. The checkpoint metrics source identifies the history or deployment
receipt. The validation manifest and protocol identify its cohort and scoring
rule. Frozen hierarchies and probability ensembles use their deployed rule on
saved validation predictions. Their member training objectives do not apply to
the combined result.

`train_loss` records the logged training objective. The loss definition and
component columns retain KD, ordinal, weighted binary and multitask losses when
recorded. For joint EyePACS and DDR training, the logged EyePACS classification
objective and localization gradient term have separate columns. The
`val_loss_definition` column identifies the validation objective. Compare
`train_5class_ce`, `val_5class_ce` and `5class_ce` for unweighted five-grade
cross-entropy, or `train_binary_bce`, `val_binary_bce` and `binary_bce` for
unweighted BCE on the same binary endpoint. A five-grade model's binary BCE uses
the log odds of the summed DR1–DR4 probability against DR0. A standalone DR01
model's BCE uses its DR1 logit on the DR0/DR1 subset. The test `loss` column uses
five-grade CE or binary BCE according to the test endpoint.

The original five-grade evaluator computed CE and BCE and filtered both out
before publication. The binary path scored probabilities and omitted BCE. Both
paths now emit endpoint losses. Exact member logits and frozen fit receipts
recover these fields for three standalone models and two ensembles. Some older
records expose the same endpoint loss under an archived column, which supplies
the equivalent field in the consolidated CSV. [Consolidated CSV](../../results/classification/final_test_results.csv)

An empty cell means the value could not be established. `N/A` marks a metric
outside the row's protocol. Support-weighted recall equals accuracy when all
five grades are included. A TensorBoard epoch record interval is the elapsed
wall time between matching scalar records in a single event stream. It may
include validation and checkpoint overhead. The training progress and full-run
wall times are separate columns with their sources. The completeness table lists
counts and reasons for every column, for all rows and for the 50 final
evaluations. [Column audit](final_test_completeness.csv)

The remaining 45 evaluated classifiers require test-only forwards to recover
the missing losses. The backfill verifies the exact checkpoint hash and clean
test roster, uses the original input and forward precision, and writes values
into missing cells. The three blocked ensembles still require the protected
ConvNeXt-Tiny member's exact test predictions. [Checkpoint list](final_test_loss_pending.csv)

```powershell
.\.venv\Scripts\python.exe -B -m src.classification.final_test_backfill --infer-missing --images-dir 'F:\ZPB\dataset\original\train'
```

Invoke the same module without `--infer-missing` to repeat the offline archive
audit. Test-only mode runs the forward pass and endpoint loss on the published
test subset. Validation calibration, checkpoint selection and benchmarks stay
in the original evaluation workflow.

## LensNet V1 checkpoints selected by validation F2

The CE + F2 run `20261205T174012Z-8c8c7ede` logged epoch 53 and ended at epoch
80 of 120, before the archived patience condition. The available checkpoint is
the epoch-77 maximum of validation tuned F2. KD + F2
`20261206T162657Z-519f1bca` retains its primary F2 checkpoint at epoch 64 and
its minimum validation CE checkpoint at epoch 72. The consolidated CSV already
contains the epoch-72 test result. The checkpoint inventory records file hashes,
and the migration table links the former transfer-learning paths to the current
files. [Checkpoint inventory](lensnet_generations/checkpoint_manifest.csv) · [Migration hashes](result_migration/sha256.csv)

| Run | Epoch | Saved criterion | Train objective | Train CE | Val CE | Val binary BCE | Val macro F1 | Recall / F2 at 0.5 | Validation threshold | Tuned recall / F2 |
|---|---:|---|---:|---:|---:|---:|---:|---|---:|---|
| CE + F2 | 77 | Maximum tuned F2 | 0.364590 | 0.364590 | 0.570864 | 0.355686 | 0.561219 | 0.628916 / 0.669460 | 0.12351894 | 0.753414 / 0.749920 |
| KD + F2 | 64 | Maximum tuned F2 | 0.278076 | 0.412278 | 0.464922 | 0.285607 | 0.554640 | 0.700402 / 0.731421 | 0.20843846 | 0.800000 / 0.788723 |
| KD + F2 | 72 | Minimum validation CE | 0.264590 | 0.391208 | 0.463275 | 0.284492 | 0.565288 | 0.697189 / 0.727700 | 0.21112455 | 0.792771 / 0.784454 |

The selected pair uses the patient-disjoint `clean_dataset` split, five-grade
targets, CLAHE at 512 px and BF16. Both runs use seed 42, AdamW, initial LR
0.0003, physical batch 16 and effective batch 32. KD uses ConvNeXt-Tiny
`20261204T175843Z-2f30a63e` at epoch 4, temperature 3 and weight 0.5.
The tuned F2 selection requires validation specificity of at least 0.90.
The configurations and histories contain the full training settings and epoch
records. [CE configuration](../../results/classification/from_scratch/lens_tiny/lens_tiny_5class_f2/20261205T174012Z-8c8c7ede/config.json) · [CE history](../../results/classification/from_scratch/lens_tiny/lens_tiny_5class_f2/20261205T174012Z-8c8c7ede/history.csv) · [KD configuration](../../results/classification/knowledge_distillation/lens_tiny/lens_tiny_5class_kd_f2/20261206T162657Z-519f1bca/config.json) · [KD history](../../results/classification/knowledge_distillation/lens_tiny/lens_tiny_5class_kd_f2/20261206T162657Z-519f1bca/history.csv)

The archived diagnostics contain train and validation logits for epochs CE 77
and KD 64. The command records unweighted CE and BCE from the archived train
logits as training-set evaluation losses. The test cache has no entries for
these two checkpoint hashes. The command verifies both checkpoints and
evaluates their clean test set with the saved validation operating points. It
adds checkpoint-specific results and the common benchmark to the consolidated
CSV. Use `--audit-only` for preflight verification.

```powershell
.\.venv\Scripts\python.exe -B -m src.classification.final_test_lens_v1_f2 --images-dir 'F:\ZPB\dataset\original\train'
```

