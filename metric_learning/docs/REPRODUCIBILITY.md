# Reproducibility and private artifacts

## Verify or regenerate the release exports

Request `v11_1_b0_neural.pt` and `v11_1_b0_descriptor.pt` from the maintainer through an approved private channel. Store the files outside the checkout. Compare `Get-FileHash -Algorithm SHA256 <file>` with [artifacts.json](../configs/artifacts.json). `load_deployment` verifies the digest before loading tensors. The release branch stages only code and aggregate evidence for the public repository. No public checkpoint URL has been approved. The EyePACS source data have redistribution restrictions. [Source data terms](https://www.kaggle.com/competitions/diabetic-retinopathy-detection/rules)

With authorized access to the original 3,400-update checkpoint and decision lock, re-export the same tensors locally. The command pins both source hashes. A re-export in a different PyTorch build can change serialization bytes. Its emitted `artifacts.json` records the regenerated digest and the serving parity check compares outputs.

```powershell
python -m metric_learning.evaluation.export --checkpoint PRIVATE/step_03400.pt --lock PRIVATE/decision_lock.json --output PRIVATE/export
python -m metric_learning.tests.check_archive_parity --archive-code PRIVATE/v11-code --archive-run PRIVATE/v11-run --weights PRIVATE/export --images PRIVATE/JPEG
```

## Reproduce training and calibration with authorized data

Supply private `fit.csv`, `selection.csv`, and `calibration.csv` with columns `image,patient_id,level,split`. The JPG files use `<image>.jpeg`. Obtain the contractual data through its provider. Keep roles separated by patient. The designated final test is outside this workflow. The [training configuration](../configs/v11_1.json) records the fixed BF16 protocol. Use the existing ImageNet weight in the archive or download the official initialization and verify before fitting. [Torchvision B0 weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html)

```powershell
Invoke-WebRequest -Uri https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth -OutFile PRIVATE/efficientnet_b0_rwightman-7f5810bc.pth
Get-FileHash -Algorithm SHA256 PRIVATE/efficientnet_b0_rwightman-7f5810bc.pth
python -m metric_learning.training.train --objective supcon --seed 11042 --fit PRIVATE/fit.csv --selection PRIVATE/selection.csv --images PRIVATE/JPEG --imagenet PRIVATE/efficientnet_b0_rwightman-7f5810bc.pth --output PRIVATE/runs/supcon_11042
```

The official starting hash is `7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934`. For the matched ablation run `--objective ce` and `--objective supcon` for seeds **11042, 11099, 11137**, with separate output directories and the same roles and settings. Existing optimizer/RNG checkpoints can resume with identical arguments. The fixed terminal checkpoint is selected regardless of intermediate metrics. Calibrate each terminal checkpoint using the fitting cohort and separate calibration patients.

```powershell
python -m metric_learning.training.calibrate --checkpoint PRIVATE/runs/ce_11042/step_03400.pt --sha256 CHECKPOINT_SHA256 --fit PRIVATE/fit.csv --calibration PRIVATE/calibration.csv --images PRIVATE/JPEG --output PRIVATE/runs/ce_11042/deployment
python -m metric_learning.evaluation.evaluate --weights PRIVATE/runs/ce_11042/deployment/neural.pt --sha256 DEPLOYMENT_SHA256 --manifest PRIVATE/evaluation.csv --images PRIVATE/JPEG --scope observed-v11-reserve
```

The packaged reproduction runner adapts the archived training code to this repository. Historical checkpoints and their measurements are the authoritative results. For chart regeneration point the renderer at an authorized copy of the archived workspace. It verifies the aggregate receipts, checks ROC and AP against stored scores, and emits only figures and aggregate tables.

```powershell
python -m metric_learning.evaluation.build_assets --archive-workspace PRIVATE/ZPB
```

[Deployment and weights checksums](../configs/artifacts.json) · [Selection checkpoint provenance](../results/checkpoint_provenance.csv)
