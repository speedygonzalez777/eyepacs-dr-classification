# LensNet Detail – lesion localization before classification

This experiment uses real DDR masks for auxiliary supervision. It tests whether local recognition of MA, HE, EX, and SE makes Detail representations more useful for whole-image grading. The classifier retains its tensor shapes and parameter count. Inference requires only the classifier, without lesion masks.

## Baseline

The [image_split run, seed 42](../../results/classification/fine_tuning/lens_v4_tiny/lens_v4_tiny_5class_image_split/20261212T223919Z-57cbc77d/history.csv) has 11 committed epochs. `last_checkpoint.pt` records epoch 11 with no early-stopping signal, and epoch 12 has no completed validation. CE and F2 selected epoch 1. Macro F1 and the best post-unfreezing model selected epoch 10.

| Epoch | CE train | CE val | Macro F1 | AP 01 | F1 DR1 | AP 23 | F1 DR3 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.3068 | 0.5061 | 0.6112 | 0.5160 | 0.3626 | 0.4594 | 0.4393 |
| 10 | 0.2873 | 0.5307 | 0.6118 | 0.5141 | 0.3665 | 0.4765 | 0.4567 |
| 11 | 0.2836 | 0.5361 | 0.6012 | 0.5134 | 0.3552 | 0.4683 | 0.4128 |

AP01 peaked at 0.5181 in epoch 2. From epoch 1 to 11, ROC-AUC01 rose from 0.8382 to 0.8391, recall at 90% specificity stayed at 0.6344, and recall at 95% fell from 0.5531 to 0.5469. The local DR1 F1 peak in epoch 7 (0.3754) coincided with 69 DR0→DR1 errors, compared with 52 in epoch 1. Between epochs 10 and 11, DR3→DR2 errors rose from 47 to 62. Falling training CE and rising validation CE are consistent with overfitting or higher confidence in errors. This trajectory does not isolate a particular layer or regularization effect.

An [earlier model comparison](lensnet_v4_boundary.md) suggests specialization. A ridge probe achieved AP01 of 0.4511 on Detail, 0.4415 on ConvNeXt V2 Pico, 0.4201 on V2 KD, and 0.3672 on MobileViT S. Pico led in AP23 at 0.6156. An ROI pilot with a frozen readout on 160 images produced a negligible gain. [Adding segmentation statistics](lens_v2_lesion_probe.md) changed macro F1 from 0.6141 to 0.6164 without a conclusive difference. These results motivate changing the supervision for the local encoder. Whether pixel-level supervision alone is sufficient remains open.

## Data and overlap screening

Sources were downloaded to `../dataset/lesions`. CLAHE images, masks, and fields of view are stored under `runs/lens_detail_lesions` (about 7.9 GiB). `manifest.json` records dimensions, per-channel mask status and area, component centers, hashes, distance to EyePACS, and quarantine flags. `audit.json` summarizes screening. The lesion columns below count **images with a positive mask** after exclusions.

| Source and use | Before | After | MA | HE | EX | SE |
|---|---:|---:|---:|---:|---:|---:|
| DDR train, gradients | 383 | 382 | 314 | 293 | 245 | 111 |
| DDR val, selection | 149 | 146 | 129 | 111 | 70 | 84 |
| IDRiD A training, post-selection evaluation | 54 | 54 | 54 | 53 | 54 | 26 |

- [DDR, Li et al., 2019](https://doi.org/10.1016/j.ins.2019.06.011) provides separate JPG images and four TIFF masks per image, with values 0/255. The [mirror](https://huggingface.co/datasets/kasanii/DDR-dataset) is pinned at `40a964254869c3aafe6567a7b9763c1e2d5d86d7`. Git/LFS object hashes were verified for 2,660 files. The [DDR authors](https://github.com/nkicsl/DDR-dataset#license) specify CC BY-NC-SA 4.0, while the mirror card lists CC BY 4.0. Follow the authors' terms for further use. For `007-6113-300.jpg`, libjpeg reports 36 extra bytes before the end-of-image marker. Pillow and OpenCV returned identical 1467 × 1472 RGB arrays and all masks matched the image dimensions. The image remains in validation.
- [IDRiD, Porwal et al.](https://www.mdpi.com/2306-5729/3/3/25). The [archive mirror](https://huggingface.co/datasets/MahsaTorki/IDRiD_Dataset) is pinned at `7c955d60f474265ecd3730df309826089c4444f2`, with SHA-256 recorded in the script. Only the official training subset of archive A was used, excluding optic disc annotations. Decoded TIFF masks contain values 0/76, so a threshold of 127 would erase annotations. One HE and 28 SE files are missing. IDRiD is used only to assess cross-domain localization after selection on DDR. The smoke check covers one IDRiD image.
- [TJDR](https://github.com/NekoPii/TJDR) contains [561 images with Labelme annotations](https://arxiv.org/abs/2312.15389). The public `train/image` and `train/annotation` folders and the `TJDR_train_001.png` pair (3912 × 3912, RGB and indexed palette) were verified. This run uses the two selected sources with independent masks. A third annotation style and color-based guesses about palette indices were excluded.
- [FGADR](https://csyizhou.github.io/FGADR/) requires a signed form and contact with the authors. [MAPLES-DR](https://github.com/LIV4D/MAPLES-DR) supplies a loader and masks, while [MESSIDOR images](https://liv4d.github.io/MAPLES-DR/en/welcome/messidor.html) must be obtained separately. RETLES was excluded based on 133 previously identified EyePACS validation filenames. The [MultiStyle configuration](https://github.com/ClementPla/MultiStyle_FundusLesionSegmentation/blob/main/configs/data_config.yaml) describes similar sources, with a different DDR layout, and includes RETLES. The experiment reuses the repository CLAHE, crop, normalization, source model, and embedding cache. It uses no segmenter predictions.

The comparison uses 21,250 training and 4,626 validation EyePACS images, with no overlapping patient IDs between those splits. Test images are excluded. SHA-256 of decoded RGB identifies exact decoded duplicates. A second filter compares the central, locally background-subtracted green channel after cropping, including its horizontal flip. It uses a 256-bit DCT hash and Hamming distance ≤40. A simpler low-frequency hash produced many matches due to the shared retinal outline. Screening excluded two potential matches to EyePACS and two within DDR validation. The threshold is heuristic. The sources lack common patient IDs, so fellow eyes or repeat examinations cannot be ruled out. The original DDR split was retained.

MA (microaneurysms), HE (hemorrhages), EX (hard exudates), and SE (cotton-wool spots) are independent channels. A missing file or an empty mask excludes the entire image channel from both losses and AP. For an annotated mask, unmarked retinal pixels are treated as background, which can introduce false negatives. AP is conditional on images annotated for that lesion and does not measure specificity on healthy eyes. An [expert agreement study](https://pmc.ncbi.nlm.nih.gov/articles/PMC13462781/) on 51 MAPLES-DR images found substantial differences in lesion detection and delineation.

## Protocol

This recorded experiment trains on DDR first and evaluates the resulting encoder separately on EyePACS. The auxiliary heads are discarded at export.

```mermaid
flowchart TD
    start["Initialize from Detail 1024, epoch 15"] --> fit["Train on annotated DDR patches<br/>Masked spatial focal loss + 0.15 patch-presence BCE"]
    fit --> select["Select checkpoint on DDR validation<br/>MA-weighted localization AP"]
    select --> external["Measure cross-domain localization on IDRiD"]
    select --> export["Export Detail encoder weights"]
    export --> probe["Freeze encoder and reuse original DetailPooling<br/>Fit linear readouts on EyePACS train"]
    probe --> val["Compare with the original encoder<br/>Same EyePACS validation eyes"]
```

[Atada et al.](https://pubmed.ncbi.nlm.nih.gov/42760570/) compared training on 256 × 256 patches and whole IDRiD/DDR images. Pixel-level MA Dice rose from 0 to 0.769 on their split. [MTUnet](https://cdn.aaai.org/ojs/7035/7035-13-10264-1-10-20200526.pdf) combines localization and DR grade supervision and shows differences across IDRiD and SiDRP. Class-1 ROC in Tables 3–4 is 89.94% and 58.44%, respectively. Those endpoints differ from EyePACS DR0–DR1 AP. [Focal loss](https://openaccess.thecvf.com/content_ICCV_2017/papers/Lin_Focal_Loss_for_ICCV_2017_paper.pdf) reduces the dominance of easy background examples. Weights and sampling ratios below are experiment-specific choices.

1. Initialize from original Detail 1024, epoch 15, `best_pr_auc_model.pt` in `20261208T013049Z-1acb62e1`. Verify SHA-256 and the manifest. Train every encoder stage and the projection. Freeze BatchNorm running statistics during lesion oversampling and train its affine parameters. The objective uses no embedding anchor, distillation, or EyePACS grading gradient.
2. Apply CLAHE after cropping the black border and use Detail normalization. Sample a 288 × 288 patch with equal probability at native scale or after resizing to 1024 px as in the classifier. At the second scale, project annotation pixels by center coordinates and merge collisions with bitwise OR. Of 5,783 training DDR MA components, nearest-neighbor resizing erased 23 completely. OR projection preserved a trace of each, although components may merge. The projection preserves masks but cannot restore contrast in resized RGB.
3. Sample lesion type, image, then connected component with window jitter. Target MA with 30% probability and HE, EX, and SE with 12% each. Sample the other 34% from random areas of the field of view, including lesion-free areas. Apply random rotations by multiples of 90° and flips jointly to RGB, annotations, and field of view. Apply gamma, contrast, brightness, and channel balance to RGB only. Geometric augmentation requires no interpolation.
4. Use temporary lateral projections from five stages at strides 2–32, 32 channels, GroupNorm, summation at quarter resolution, and a 3 × 3 head. The output is four independent logits per 4 × 4 cell. A cell is positive if it contains at least one positive pixel. Use masked focal loss with γ=2, dividing each class contribution by the greater of its positive cell count and 0.5% of supervised cells. An additional 0.15 × patch-presence BCE supplies gradients to the original 256D projection. Dropout is 0.1 and 0.2. Both auxiliary heads are discarded.
5. Seed 42, AdamW in BF16, encoder LR 0.00003 and head LR 0.0005, weight decay 0.02 only on tensors with more than one dimension, and gradient norm ≤1. Warm up for 2 epochs and use cosine decay to 10%. Train at most 24 epochs of 12,288 patches with batch size 96, 128 updates per epoch, 4 data workers, and no accumulation.
6. Validate each 1024 px image on 16 windows with 16 px of context per side. Compute loss on full patches and AP only on each 256 × 256 center, so each cell contributes once. Compute AP over distinct BF16 score values with ties grouped. Select using `0.5 × AP_MA + (AP_HE + AP_EX + AP_SE) / 6` on DDR validation and save every new maximum. Stop after 5 epochs without an improvement greater than 0.001 over the last qualifying improvement.

## Transfer

After checkpoint selection, compare the exact same `clean_dataset` images and split. Both representations use epoch-15 `DetailPooling` without updates. Reuse the verified cache for the original encoder. Fresh BF16 outputs on 8 training and 8 validation images matched it bit for bit. Run the new encoder once. Fixed pooling may underestimate transfer if representation geometry changed. The experiment measures usefulness in the existing Detail branch.

The probes follow `runs/lens-v4-pilot/complement.py`. Fit standardization on training and use logistic regression with C=0.01 and no class balancing. Fit two binary probes on the relevant grade pairs. DR1 and DR3 F1 come from a third, five-class argmax probe. Estimate recall thresholds on validation with the required specificity and a strict inequality. These thresholds describe the ROC curve and are not calibrated for deployment.

| Reference | AP 01 | AUC 01 | R@90 | R@95 | F1 DR1 | AP 23 | AUC 23 | F1 DR3 | Macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Detail only, epoch 15 | 0.5180 | 0.8382 | 0.6344 | 0.5656 | 0.3121 | 0.5206 | 0.8483 | 0.3452 | 0.5245 |

`transfer.json` reports both arms, confusion matrices, differences, and 95% intervals from 2,000 paired validation patient draws. Refit recall thresholds in every draw. The intervals condition on fixed models and exclude earlier model selection on the same validation split and training variance. `transfer_predictions.csv` contains decisions and margins.

The proposed decision rule uses transferred ΔAP01 as the primary endpoint. Integrate the encoder if AP01 improves by ≥0.01 with a lower confidence bound above zero and DR1 F1, both recall metrics, and AP23 each drop by at most 0.01. The practical thresholds were set before full training. A positive point estimate with an interval spanning zero is inconclusive. Keep original Detail if only localization improves. Strong DDR localization with weak IDRiD results could reflect domain or annotation differences. This comparison cannot isolate one cause.

## Run instructions

After preparing the data, run the command below from the repository root. `--compare` also evaluates transfer to EyePACS after export.

```powershell
.\.venv\Scripts\python.exe -u .\scripts\train_detail_lesions.py train --compare
```

The result directory `results/classification/pretraining/lens_detail/lens_detail_lesions_ddr/<run_id>/` contains `config.json`, `history.csv`, `last_checkpoint.pt`, `best_localization_ap_model.pt`, `external.json`, and `detail_encoder.pt`. To resume, use `resume --run <directory> --compare` instead of `train --compare`. For comparison only, use `compare --run <directory>`. Resume verifies the configuration, manifest, and array hashes and restores the optimizer, RNG state, and patience counter. Epoch and index determine the schedule, patch sampling, and augmentation. In the target model, `local_encoder.load_state_dict(payload["encoder_state_dict"], strict=True)` loads only the encoder. Revalidate the classifier with the new representation.

The local data is already prepared. On a new machine with the same EyePACS cache and checkpoints, reproduce in this order.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py scripts/fetch_detail_lesions.py ddr
& $py scripts/fetch_detail_lesions.py idrid
& $py scripts/train_detail_lesions.py prepare
& $py scripts/train_detail_lesions.py audit
& $py -m unittest discover -s tests/classification -p test_detail_lesions.py
& $py scripts/train_detail_lesions.py smoke
& $py scripts/benchmark_detail_lesions.py
```

## Benchmark on RTX 4070 Ti SUPER 16 GB

The benchmark includes DDR data, real augmentation and transfer, forward passes, both losses, backward passes, clipping, and AdamW. It measures 20 updates after 6 warmup steps, excluding worker startup, validation, and writing. Memory figures are PyTorch allocator peaks. The benchmark cap was 13.76 GiB with 14.76 GiB free at startup. WDDM shared-memory counters were not profiled separately.

| Batch | Patches/s | Allocated GiB | Reserved GiB |
|---:|---:|---:|---:|
| 32 | 941 | 1.65 | 1.83 |
| 64 | 1035 | 3.13 | 3.59 |
| **96** | **1056** | **4.63** | **5.09** |
| 128 | 1035 | 6.12 | 6.73 |
| 160 | 1014 | 7.59 | 8.29 |
| 192 | 1007 | 9.09 | 9.87 |
| 224 | 1047 | 10.58 | 11.50 |
| 256 | 1039 | 12.10 | 13.09 |

A 40-step repeat at batch size 96 yielded 1,054 patches/s and 5.08 GiB reserved. Differences from 224 were small. Batch size 96 was chosen for comparable throughput, memory headroom, and 128 steps per epoch. Raw results are in `runs/lens_detail_lesions/benchmark.json` and `benchmark_confirm.json`. The smoke test ran two shortened epochs of 197 patches, resumed after the first, checked gradients, ran validation and export, and fit both probes using 15 training and 15 validation images. These are technical checks rather than performance measurements.
