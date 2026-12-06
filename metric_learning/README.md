# EyePACS metric learning · final research release

Two deployment readouts share one EfficientNet-B0 trained on fitting patients from an ImageNet initialization. A retains the 256D projection and neural classifier. B prunes the projection and uses a centered 1280D descriptor with fitting-only linear probes. Independent JPEG replay resolved any-DR AUC to **0.8590** for A and **0.8616** for B on the observed 4,400-eye V11 reserve. [Results](docs/RESULTS.md)

## Install

Use Python 3.11 from the repository root. The verified CUDA build uses the same Torch and Torchvision pair as the main repository. For CPU inference substitute `cpu` for `cu128` in the wheel index and omit the `+cu128` suffixes. The module dependency file pins the V11.1 scoring environment.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch==2.11.0+cu128 torchvision==0.26.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r metric_learning/requirements.txt
```

Use `.venv\Scripts\python` in place of `python` below when the environment is inactive.

## Obtain the verified weights

The two exported weight files are available in the maintainer's local workspace. Request access through an approved private channel. Use the filenames and SHA-256 values in [artifacts.json](configs/artifacts.json). Keep the original filenames for automatic verification or pass `--sha256` for a renamed file. The exports contain the exact classifier coefficients, centering values, probability calibrators and thresholds. The 256D extractor belongs to A. Both exports can return the raw 1280D descriptor. [Export and verification procedure](docs/REPRODUCIBILITY.md)

## Inference and embeddings

```powershell
python -m metric_learning.infer --weights PRIVATE/v11_1_b0_neural.pt ONE.jpeg
python -m metric_learning.infer --weights PRIVATE/v11_1_b0_descriptor.pt --batch-size 5 ONE.jpeg TWO.jpeg
python -m metric_learning.infer --weights PRIVATE/v11_1_b0_descriptor.pt --embeddings 1280 ONE.jpeg
python -m metric_learning.infer --weights PRIVATE/v11_1_b0_neural.pt --embeddings 256 ONE.jpeg
```

The optional `--device cuda` enables GPU inference. Keep local per-image outputs private. The `dr01` score is interpreted for the DR0-versus-DR1 endpoint. Any-DR uses `1 − p(DR0)` for all grades.

## Evaluate and reproduce

```powershell
python -m metric_learning.evaluation.evaluate --weights PRIVATE/v11_1_b0_neural.pt --manifest PRIVATE/evaluation.csv --images PRIVATE/JPEG --scope observed-v11-reserve
python -m unittest discover -s metric_learning/tests -v
```

The public release includes aggregate results and safeguards for private rosters. Instructions for training, calibration, the three-seed CE/SupCon ablation and figure regeneration are in [Reproducibility](docs/REPRODUCIBILITY.md). The [Polish slide package](../presentation_assets/metric_learning/ASSET_INDEX.md) includes PNG/SVG figures and speaker notes.
