# FP32 ONNX export and Raspberry Pi 3 benchmark

## Checkpoints

The preset [configs/edge_raspberry_pi_3.json](../../configs/edge_raspberry_pi_3.json) pins three rows of [final_test_results.csv](../../results/classification/final_test_results.csv). Export verifies the checkpoint SHA-256, epoch, experiment, run ID, split, native input contract, and parameter count before writing the model. The macro F1 values are archived results on the 4,608-eye `clean_dataset` test split. Local parity validation uses a five-eye subset and FP32 on CPU. The historical evaluation used CUDA BF16.

| Bundle name | Experiment and run | Epoch | Checkpoint | Test macro F1 |
|---|---|---:|---|---:|
| `lens-v1-tiny` | `lens_tiny_5class_kd_ordinal_f2/20261206T212119Z-b1ae2675` | 77 | `best_model.pt` | 0.5925831004 |
| `convnext-v2-pico` | `convnextv2_pico_5class/20261204T123633Z-7e00b500` | 7 | `best_model.pt` | 0.6188222742 |
| `lens-detail` | `lens_detail_5class_multitask_1024_scratch/20261213T171708Z-3e88747e` | 40 | `best_macro_f1_model.pt` | 0.6254928514 |

Each configuration and history is in the corresponding checkpoint directory. The complete configuration is also packaged as `training_config.json`. The Detail scratch run config reports its AP01 primary monitor. The selected file is the separately saved macro F1 checkpoint, whose own monitor is `val_5class_macro_f1`. Its checkpoint contains the grading encoder and classifier. The DDR localization head was used during training.

| Model | Checkpoint and configuration directory | Checkpoint SHA-256 |
|---|---|---|
| LensNet V1 | [KD ordinal F2 run](../../results/classification/knowledge_distillation/lens_tiny/lens_tiny_5class_kd_ordinal_f2/20261206T212119Z-b1ae2675/config.json) | `c9b31dffd9aff7d66e39ce055b63613b61cae7ed6e760872c22fa2afac9a82f9` |
| ConvNeXt V2 Pico | [CLAHE run](../../results/classification/transfer_learning/convnextv2_pico/convnextv2_pico_5class/20261204T123633Z-7e00b500/config.json) | `7fa6a55eaf71bb262dc5f4a4fefaff3bdcd83848df9bbbb8c24645ffb0af183f` |
| LensNet Detail | `checkpoints/lens_detail_5class_multitask_1024_scratch/20261213T171708Z-3e88747e/` | `79935fb601c2efddbd10719d96a74986ae6daa8c76abf3704c3d810e302e7f4a` |

## Input and output contract

- All graphs use ONNX opset 17, batch one and static NCHW inputs. The first input is `image`, with three FP32 RGB channels. LensNet V1 and Pico use 512 × 512. Detail uses 1024 × 1024 and requires a second input, `support`, of shape `[1,1,1024,1024]` and dtype Boolean.
- Native evaluation decodes RGB, crops the black border using grayscale greater than 10 and a 2% margin, applies CLAHE to the LAB lightness channel with clip limit 2 and an 8 × 8 grid, and resizes with OpenCV `INTER_AREA`. Detail derives support from nonzero cropped RGB before CLAHE, resizes the float mask with `INTER_AREA`, then tests greater than zero. All models scale pixels by 255 and apply the ImageNet RGB mean `(0.485, 0.456, 0.406)` and standard deviation `(0.229, 0.224, 0.225)`. Evaluation uses no training augmentation.
- `grade_logits` is an FP32 tensor of shape `[1,5]` in DR0–DR4 order. Use argmax for the grade. For any DR use the sum of softmax probabilities for DR1–DR4 and a greater-than-or-equal comparison. The DR0/DR1 operating points compare `logit[1] - logit[0]` strictly greater than the threshold on the DR0/DR1 endpoint. These operating points do not change the five-class argmax.

| Model | Standard any-DR threshold | Final-test tuned threshold | Checkpoint validation F2 threshold | DR0/DR1 margin at 90% / 95% validation specificity |
|---|---:|---:|---:|---|
| LensNet V1 | 0.5 | 0.18243113160133362 | 0.18230803310871124 | −2.2109375 / −1.3671875 |
| ConvNeXt V2 Pico | 0.5 | Unspecified | Unspecified | Unspecified |
| LensNet Detail | 0.5 | 0.30543968081474304 | 0.30543968081474304 | −1.626075029373169 / −0.6926841735839844 |


## Shared test cohort and desktop reference

The benchmark uses 20 original EyePACS JPEGs from the retained `clean_dataset` test split. Selection sorts image IDs lexicographically within each grade and takes the first four, then interleaves grades by within-grade rank. Each model and mode uses the same fixed IDs and order. The three warm-up calls use the first three images from this list, which are measured again with the other cohort members. Session load and warm-up are outside the 20 measured calls.

`bundle/cohort.json` records split provenance, grades and JPEG hashes. `bundle/raw/` contains the 20 original JPEGs. `bundle/prepared/` contains already normalized model tensors. V1 and Pico share the same 512 px files. Detail has its own 1024 px files with Boolean support. Each `reference.json` binds the cohort and ONNX hashes to the desktop ORT logits, predicted grades and archived threshold decisions. Bundle preparation verified that all 60 portable inputs matched native replay tensors exactly. Desktop ORT and native PyTorch agreed on all grades and threshold decisions.

| Model | Desktop ORT vs. PyTorch comparisons | Maximum absolute logit difference |
|---|---:|---:|
| LensNet V1 | 20 | 2.15 × 10⁻⁶ |
| ConvNeXt V2 Pico | 20 | 1.14 × 10⁻⁵ |
| LensNet Detail | 20 | 6.20 × 10⁻⁶ |

The inference-only benchmark requires agreement with the desktop ORT reference on grade, all archived threshold decisions, and logits at `atol=1e-4`, `rtol=1e-4`. End-to-end uses the same decision checks and reports logit tolerance separately because native image decoding and OpenCV arithmetic can vary across builds. The grade and archived threshold decisions are compared for every measured eye. Ground-truth grades are recorded for context. This balanced subset tests numerical and deployment parity.

All 18 timed configurations and all 18 separate diagnostic configurations completed on Windows x64 with ORT 1.32.0. All 360 timed predictions agreed with the desktop reference on grades and decision thresholds. The largest timed logit difference was `1.43e-6`. A separate one-second deadline test on Pico at four threads returned timeout status and confirmed that the worker exit was collected. The nine edge tests passed.

| Model | Median total at four threads, inference-only / end-to-end | Peak RSS across diagnostic thread settings, inference-only / end-to-end |
|---|---:|---:|
| LensNet V1 | 47.47 / 198.36 ms | 118.90 / 287.52 MiB |
| ConvNeXt V2 Pico | 103.28 / 259.27 ms | 169.02 / 299.45 MiB |
| LensNet Detail | 167.15 / 422.77 ms | 298.32 / 314.56 MiB |

These are desktop measurements. JPEG preprocessing meaningfully increased the working set, including for the 512 px models.

## Raspberry Pi 3 Model B v1.2

The target is ARM64 with four Cortex-A53 cores, NEON, 1 GB nominal RAM, Python 3.13.5, ONNX Runtime 1.32.0 and NumPy 2.5.5. The graphs use standard opset 17 operators, validated on Windows x64 with the ORT CPU provider. Detail extracts 16 overlapping 288 px patches and evaluates all patches before masked MIL pooling. Its early `[16,48,144,144]` activation uses 60.75 MiB. ONNX operator support is expected on a full ARM64 CPU build. ARM64 numerical parity, timings and memory require measurements on the Pi. [Raspberry Pi 3 Model B](https://www.raspberrypi.com/products/raspberry-pi-3-model-b/) · [ONNX Runtime CPU kernels](https://onnxruntime.ai/docs/reference/operators/OperatorKernels.html)

| Model | Parameters | ONNX (MiB) | GMAC / eye | Largest activation (MiB) |
|---|---:|---:|---:|---:|
| LensNet V1 | 4,874,625 | 18.66 | 3.737 | 9.00 |
| ConvNeXt V2 Pico | 8,555,845 | 32.71 | 7.139 | 16.00 |
| LensNet Detail | 1,972,198 | 7.59 | 7.823 | 60.75 |

All commands default to ORT Extended, batch one, one worker per model and intra-op thread setting, and the CPU arena and memory pattern disabled. OpenCV preprocessing uses one thread in every configuration. The previous desktop Detail arena trial exceeded 550 MiB. Run diagnostics before timing to check RAM, swap and thermal behavior under the chosen settings. CPU frequency limiting and swap can alter the measurements on Pi. The diagnostic watchdog can terminate a worker for resource pressure. The timing pass relies only on the process deadline.

## Prepare and transfer the bundle

The prepared [local bundle](../../runs/edge/raspberry-pi-3/bundle/) contains the existing ONNX graphs, model metadata, the real cohort, prepared tensors, reference predictions and the standalone runner. `SHA256SUMS` covers the bundle inputs and scripts. Keep the bundle local to the development machine and the intended Pi. The `runs/` directory is ignored by Git.

To build another bundle using the existing exports, use the desktop virtual environment and the same original JPEG directory. Choose a new output directory. The builder reads the checkpoint files for desktop reference verification and copies the original ONNX bytes. It also accepts a different directory of existing model exports through `--source-models`.

```powershell
Set-Location F:\ZPB\eyepacs-dr-classification
.\.venv\Scripts\python.exe -B -m src.edge.prepare_benchmark --images-dir F:/ZPB/dataset/original/train --output runs/edge/raspberry-pi-3/rebuilt-bundle
```

Upload the prepared bundle from PowerShell. Use a new destination directory so it is independent of any previous package on the Pi.

```powershell
Set-Location F:\ZPB\eyepacs-dr-classification
scp -r '.\runs\edge\raspberry-pi-3\bundle' pi@192.168.8.133:eyepacs/pi3-real-benchmark
```

On the Pi, use the existing virtual environment. The inference-only mode requires the supplied ORT and NumPy. Install the headless OpenCV wheel for end-to-end. `--no-deps` keeps the supplied NumPy version. [ARM64 OpenCV wheel](https://pypi.org/project/opencv-python-headless/4.13.0.92/#files)

```bash
cd ~/eyepacs
.venv/bin/python -m pip install --only-binary=:all: --no-deps opencv-python-headless==4.13.0.92
.venv/bin/python -c 'import cv2, numpy, onnxruntime; print(cv2.__version__, numpy.__version__, onnxruntime.__version__); print(onnxruntime.get_available_providers())'
(cd pi3-real-benchmark && sha256sum --quiet -c SHA256SUMS)
```

If the OpenCV import reports missing `libxcb.so.1`, run `sudo apt install libxcb1`. If `vcgencmd` is missing, run `sudo apt install raspi-utils-core`. [OpenCV ARM64 XCB dependency](https://github.com/opencv/opencv/issues/28438) · [Raspberry Pi OS telemetry](https://www.raspberrypi.com/documentation/computers/os.html#vcgencmd)

## Run diagnostics and timings separately

These four commands each run all three models at 1, 2 and 4 ORT threads, with three warm-up calls. Run them sequentially. To run one model, add `--models lens-v1-tiny`, `--models convnext-v2-pico` or `--models lens-detail`. Choose a fresh `--output` directory on repeat runs. A Pi can take substantially longer than the desktop. `--timeout-seconds` defaults to 900 per worker.

```bash
cd ~/eyepacs
.venv/bin/python -B pi3-real-benchmark/benchmark.py --phase diagnostics --mode inference-only --output results/pi3-real/diagnostics-inference-only
.venv/bin/python -B pi3-real-benchmark/benchmark.py --phase diagnostics --mode end-to-end --output results/pi3-real/diagnostics-end-to-end
.venv/bin/python -B pi3-real-benchmark/benchmark.py --phase timing --mode inference-only --output results/pi3-real/timing-inference-only
.venv/bin/python -B pi3-real-benchmark/benchmark.py --phase timing --mode end-to-end --output results/pi3-real/timing-end-to-end
```

| Mode | Measured preprocessing | Measured inference and postprocessing | Total per eye |
|---|---|---|---|
| Inference-only | 0 ms on Pi. Prepared tensor loading is reported separately as `input_load_ms`. | ORT execution, then grade and archived decision calculation. | Inference + postprocessing after the prepared tensor is ready. |
| End-to-end | JPEG read and decode, crop, CLAHE, resize, mask preparation where applicable, and normalization. | Same ORT execution and decision calculation. | JPEG read through the final decisions. |

Timing workers keep the 20 rows in memory and publish their results after the last eye. The parent only waits on the worker with a deadline. Resource sampling, phase snapshots, throttling queries and resource guard checks take place in the separate diagnostic run. Desktop-reference comparisons and CSV/JSON generation are outside the measured time. The timed modes share the same exact order and batch size. Filesystem caches can affect the reported JPEG and prepared-input I/O times.

Diagnostics record worker RSS and OS high-water mark, memory snapshots, system and worker swap, page-in and page-out counters, CPU utilization, frequency, temperature and firmware throttling where available. Worker CPU utilization is expressed as a percentage of one logical core. Diagnostic guards default to a 550 MiB RSS limit, 128 MiB available RAM reserve and 32 MiB swap growth or worker swap limit. `--max-temperature-c` can set a diagnostic thermal limit. A missing telemetry source is represented by null values or absent per-core frequencies. On Windows the diagnostics use working set and available physical memory. Pi-specific counters were unavailable on the desktop.

A timed-out or interrupted worker is killed as a process group on Linux and reaped through a bounded OS wait. Windows terminates and waits on the worker process. The result records the return code and whether exit was collected. If a kernel-blocked task cannot exit during the cleanup grace period, the suite records a cleanup failure and stops. A reported parity failure or worker error stops the suite by default. `--continue-on-error` continues after a failed configuration with confirmed cleanup and preserves the nonzero exit status.

## Retrieve and read reports

```powershell
Set-Location F:\ZPB\eyepacs-dr-classification
scp -r pi@192.168.8.133:eyepacs/results/pi3-real '.\runs\edge\raspberry-pi-3\pi-results'
```

- `benchmark.csv` and `benchmark.json` contain per-configuration stage latency distributions, throughput, model load, runtime versions and parity counts. P95 and P99 describe the 20 sampled eyes.
- `images.csv` and `images.json` contain the stable image ID, ground-truth grade, stage times, worker and desktop logits, decisions and agreement results.
- `diagnostics.csv` and `diagnostics.json` contain per-configuration resource diagnostics. The per-worker `sampled-resources.json` files retain the resource samples and phase names.
- Local Windows verification is under `runs/edge/raspberry-pi-3/real-desktop/`. The Linux firmware counters and installed Pi software remain to be verified on the device.

```powershell
.\.venv\Scripts\python.exe -B -m pytest tests/edge
```
