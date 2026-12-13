# Do lesion maps improve EyePACS classification?

Both variants train the same MLP head from scratch on the frozen epoch-72 LensNet V2 KD embedding. The control receives 192 LensNet features and 76 zeros. The second receives the same 192 features plus 76 segmentation features. Head settings, initialization, batch order, CE, optimizer, and validation macro F1 selection are shared. Standardization is fit on training images. The `clean_dataset` split contains 21,250 training and 4,626 validation images. This comparison tests the value added by the segmenter.

## Segmenter and data provenance

- The [official toolkit at a pinned revision](https://github.com/ClementPla/fundus-lesions-toolkit/tree/c1cc42416285ee486ad04c298d6d418c57e7e147) builds a U-Net with SE-ResNeXt50 32×4d in `torchseg`. It loads Safetensors weights strictly without downloading additional encoder weights. The project environment only needs `torchseg==0.0.1a4` added. Crop and resize follow [fundus-data-toolkit](https://github.com/ClementPla/fundus-data-toolkit/blob/a04db3cd28f0a95b950128cc3d0bbd781e8cace2/src/fundus_data_toolkit/functional.py).
- The [main revision](https://huggingface.co/ClementP/fundus-lesions-segmentation-unet_seresnext50_32x4d/tree/a2cfcb594e483d8baa17f24e1152009641cb9847) lists DDR, FGADR, IDRiD, MESSIDOR, and RETLES. The public [RETLES listing](https://github.com/WeiQijie/retinal-lesions/blob/master/od_fovea_autoloc.txt) has 1,593 unique IDs. Image-name matching against retained manifest rows found 661 direct matches in training and 133 in validation. Patient-level matching yielded 1,214 and 248 images, respectively. These counts describe the source datasets. The checkpoint's exact training samples are unpublished, so the number of images actually seen is unknown. The main revision is used only for a technical trial.
- The card for the default [afb2708d revision on DDR_FGADR_IDRID_MESSIDOR](https://huggingface.co/ClementP/fundus-lesions-segmentation-unet_seresnext50_32x4d/blob/afb2708d5ffa1b0c859711a51a9c1f89ad74bd13/README.md) lists DDR, FGADR, and MESSIDOR as training sources. The branch name also lists IDRiD, and `config.json` lists all five datasets in `test_dataset_id`. Neither the card nor the branch name lists RETLES as a training source. Without a checkpoint training manifest, duplicates and the potential influence of upstream validation remain uncertain. The comparison uses the repeatedly explored project validation split.

## Preprocessing and features

The segmenter uses original EyePACS RGB. Crop at 5% of maximum channel intensity, resize bicubically with aspect ratio preserved, and zero-pad to 1024×1024. Divide by 255 and normalize with ImageNet statistics. Channel-wise softmax yields BG, CTW (cotton-wool spots), EX (exudates), HE (hemorrhages), and MA (microaneurysms). Save maps on the 1024×1024 grid with aligned RGB and the field-of-view mask. LensNet uses the project's CLAHE 512 cache.

For each of four lesion channels, cache the mean, maximum, and mean of the top 0.1% of probabilities, plus means for the four geometric quadrants of the field of view. At thresholds 0.20 and 0.50, record log1p of the 8-connected component count and the fraction of pixels above threshold globally and per quadrant. Intensity measures model response, components approximate lesion counts, and quadrants are relative to the image. The model has no IRMA or venous beading channels.

Write 128-image cache shards atomically and reuse valid shards on subsequent calls. The cache key includes the manifest, image order, labels, schema and library versions, and checkpoint SHA-256 hashes. The head checkpoint also records shard hashes and standardization statistics. Use a new cache directory if source files change without being renamed. Default features take about 30 MiB. Use `--save-maps` on a sample to retain compressed maps and RGB. Uncompressed maps for the full dataset would exceed 300 GiB.

## PowerShell run instructions

```powershell
Set-Location F:\ZPB\eyepacs-dr-classification
$env:EYEPACS_DATASET_ROOT = 'F:\ZPB\dataset\original'
$py = '.\.venv\Scripts\python.exe'
$entry = 'scripts/train_lens_lesion_probe.py'
$cache = 'runs/fundus-lesions/clean-dataset-external'
$baseline = 'lens_v2_tiny_5class_kd_frozen_probe'
$fusion = 'lens_v2_tiny_5class_kd_frozen_lesion_probe'

& $py $entry cache --cache $cache --batch-size 4
& $py $entry train --cache $cache --experiment $baseline
& $py $entry train --cache $cache --experiment $fusion
```

The local `.venv` has `torchseg==0.0.1a4` installed. In another environment with the project dependencies, add it with `& $py -m pip install torchseg==0.0.1a4`. Weights are stored under `runs/fundus-lesions`. If no local copy is available, the pipeline downloads the pinned Hugging Face revision and verifies its checksum.

The commands below choose the latest saved run directory for each variant. With multiple seeds, provide the paths for a specific pair.

```powershell
$out = 'results/classification/fine_tuning/lens_v2_tiny'
$a = (Get-ChildItem "$out/$baseline" -Directory | Sort-Object Name | Select-Object -Last 1).FullName
$b = (Get-ChildItem "$out/$fusion" -Directory | Sort-Object Name | Select-Object -Last 1).FullName
& $py $entry compare --baseline $a --fusion $b
# Resume an interrupted run
& $py $entry resume --run $b
# Optional map sample
& $py $entry cache --cache runs/fundus-lesions/preview-run --sample-per-grade 2 --save-maps
```

The comparison reports differences in macro F1, DR1 F1, and DR3 F1 with 95% paired patient bootstrap intervals. `history.csv` records confusion matrices in `val_grade_*_pred_*`, classwise AP, macro AP, and QWK. Intervals describe variation on the current cohort for the selected checkpoints. Additional paired seeds, such as 43 and 44, would quantify training variability.

## Technical checks

On an RTX 4070 Ti SUPER, batch size 2, with an FP32 segmenter and BF16 LensNet, caching 40 images without maps took 14.61 s, including 4.22 s for both models and transfers. Peak allocation was 1,286 MiB and reservation 2,316 MiB. A repeated call processed zero images. Path checks confirmed complete original and CLAHE 512 inputs in both splits.

[Overlays for all five grades](../../runs/fundus-lesions/preview.png) show preserved alignment between images and maps. DR3 image `352_left` has an HE response in several regions. MA response is faint on the dark DR1 image `36_left`, and a small HE response also appears on a DR0 image. These checks cover geometry and response range without reference masks.

Both heads ran two epochs on 10 training and 10 validation images, with checkpointing and comparison. This sample serves solely as a technical check.

## Cache batch size benchmark

Each trial used the same 80 images, 8 per class in each of two splits. After warmup, batch sizes were tested in increasing and decreasing order, writing a fresh feature cache each time. Timing includes loading and preprocessing, both models, feature calculation, and shard writes. The benchmark omitted full map writes. [Raw measurements](../../runs/fundus-lesions/batch-benchmark-20261212/benchmark.json)

| Batch | Time 1 [s] | Time 2 [s] | Mean [s] | Images/s | Allocated [GiB] | Reserved [GiB] |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 25.80 | 24.23 | 25.01 | 3.20 | 1.26 | 2.26 |
| **4** | **24.10** | **23.37** | **23.74** | **3.37** | **2.33** | **4.05** |
| 8 | 26.22 | 24.84 | 25.53 | 3.13 | 4.47 | 7.95 |
| 16 | 43.01 | 39.31 | 41.16 | 1.94 | 8.75 | 15.60 |

Batch size 4 led both series. The highest idle VRAM usage before its trial was 1,643 MiB. Estimated headroom was about 10.34 GiB, based on PyTorch reservations and the idle measurement.

## Automated output checks

The audit checked 80 FP32 maps from revision `afb2708d` at batch size 4. Each had shape 5 × 1024 × 1024, finite probabilities in [0, 1], and a nonempty field of view. Maximum softmax sum error relative to 1 was 2.38 × 10⁻⁷. Background won argmax on 99.585% of field-of-view pixels. The median for each lesion channel was below 10⁻¹², and each channel also reached 1.0 at some pixels.

| Channel | Empty at threshold 0.20 | Empty at threshold 0.50 |
|---|---:|---:|
| CTW | 59/80 | 60/80 |
| EX | 27/80 | 28/80 |
| HE | 30/80 | 32/80 |
| MA | 23/80 | 23/80 |
| All lesion channels empty | 7/80 | 7/80 |

For DR1, the MA map was empty in 4 of 16 images at both thresholds. For DR3, the HE map was empty in 2 of 16. These frequencies describe segmenter outputs without reference masks and do not estimate lesion detection sensitivity. [Histograms and results by grade](../../runs/fundus-lesions/batch-benchmark-20261212/audit-b4.json)

All 6,080 feature values were compared with an independent implementation using SciPy 8-connected component labeling, explicit quadrant coordinates, and a sorted top-0.1% mean. The largest difference was 1.87 × 10⁻⁷. Embeddings and segmentation features were bitwise identical on repeats at the same batch size. Changing from batch size 2 to 4 changed, among other values, the CTW component count from 8 to 9 for one image at threshold 0.20. Resume with the same batch size and use a new cache directory when it changes. [Cache comparison](../../runs/fundus-lesions/batch-benchmark-20261212/cache_consistency.json)

