# Data and evaluation protocols

[Index](README.md) · [Registry](experiments.md) · [Comparisons](comparisons.md)

## Cohorts and provenance

The manifest selects which images belong to each split. The preprocessing preset separately determines the tensors the model receives. The filtered rosters preserve patient and split assignments.

```mermaid
flowchart TD
    raw["Original EyePACS JPEGs and DR grades"] --> split["Group both eyes by patient<br/>Assign train, validation, and test"]
    split --> original["original manifest"]
    original --> auto["eyeq_automorph manifest<br/>EyeQ labels or AutoMorph predictions<br/>Keep Good and Usable"]
    original --> clean["clean_dataset manifest<br/>Quality filtering and manual review"]
    original --> select["Resolve the configured roster and split"]
    auto --> select
    clean --> select
    select --> fresh["From JPEG: crop fundus, apply selected transform, resize"]
    select --> cached["From cache: decode the matching preprocessed image"]
    fresh --> prepared["Prepared view<br/>Typically 512 px global, 768 or 1024 px Detail"]
    cached --> prepared
    prepared --> train["Train: configured augmentation, then normalization"]
    prepared --> evaluate["Validation or test: deterministic normalization"]
    clean --> legacy["Separate optional export: clean_768 JPEGs<br/>Retain the manifest split column"]
```

| Version | Train / val / test (images) | Scope |
|---|---:|---|
| [original](../../manifests/original/split.csv) | 24,588 / 5,268 / 5,270 | Versioned patient-level split. The anomaly detection and metric learning work repeatedly explored original validation. |
| [eyeq_automorph](../../manifests/eyeq_automorph/split.csv) | 20,761 / 4,497 / 4,494 | Retains Good and Usable images in all splits. [Quality score provenance](../../metadata/automorph/provenance.json) |
| [clean_dataset](../../manifests/clean_dataset/manifest.csv) | 21,250 / 4,626 / 4,608 | Uses EyeQ, a quality model, and manual review. Validation comprises 2,489 patients and 3,381 / 320 / 730 / 118 / 77 images for DR0–DR4. |
| Historical train-only filters | 22,937 or 20,761 / 5,268 / 5,270 | EyeQ-only and extended variants. Exact manifests are available in Git object `cee754f9ea0ae0196d3a30f04b92f09a0138aee8`. [Manifest identification](../../README.md#dataset-selection-for-named-transfer-learning-experiments) |
| Inner development for metric learning | 3,690 evaluation eyes | Used to select the stopping point and readout. Patient-level separation from supervised updates still allows DR0 eyes to have appeared in restoration pretraining. [Protocol](eyepacs_anomaly_research_summary.md) |
| Historical classification tests | Some cohort memberships are unknown | The CSV marks these rows `historical_membership_not_archived`. The versioned `versioned_eyePACS_5270` test is a separate group. [Result provenance](../classification/classification_experiments.csv) |
| DDR and IDRiD | DDR 382 train / 146 val, IDRiD A train 54 for external evaluation | Counts follow overlap screening. DDR validation supports model selection. IDRiD assesses localization transfer. Missing and empty masks disable the corresponding channel, so localization AP applies to annotated images. [Provenance and masks](../classification/lens_detail_lesions.md#data-and-overlap-screening) |

## Inputs and augmentation

- Single-view classifiers typically use cropped 512 px inputs. Record the full preprocessing identifier, such as `crop_resize`, `crop_ben_resize`, `crop_clahe_resize`, or `crop_greenben_resize`. Multiple manifests can share the same 512 px PNGs. The historical `clean_768` export contains the prepared images, while `clean_dataset` identifies the image roster. [Input preparation](../../README.md#preprocessing-variants) · [512 px cache](../../README.md#reuse-prepared-512-pixel-images)
- Detail uses a separate native CLAHE view at 768 or 1024 px with a field-of-view mask and 9 or 16 windows of 288 px, respectively. Dual and V4 pair it with the global 512 px view. The field-of-view mask identifies valid image pixels. Lesion annotations are separate inputs. [Detail and Dual](../../README.md#lens-dual-tiny) · [V4 image training](../classification/lensnet_v4_images.md)
- Typical training augmentation includes flips, small rotations, zoom, and photometric changes. With two views, synchronize the spatial transforms with the mask. Detail 1024 supports a photometric profile and a legacy mode. DINOv3 uses the deterministic processor associated with its weights. The locked V4 metric learning protocol used photometric augmentation only. Reconstruction used 256 or 512 px inputs with dedicated masking and corruption protocols. [Augmentation](../../README.md#augmentations) · [Detail 1024](../../README.md#standalone-detail-dr0dr1) · [Metric learning](eyepacs_anomaly_research_summary.md#v4--locked-supervised-readouts)

## Comparison criteria

1. Record the manifest or hash, split, sample count, unit (image, eye, or patient), data permitted for fitting, and test access status. Equal cohort sizes do not establish equal membership. Evaluation after epoch selection, patient-level out-of-fold (OOF) threshold selection on validation, full OOF training, and test evaluation are distinct protocols. OOF evaluation of a hierarchy on validation still reflects any earlier checkpoint selection on that cohort.
2. For grading, report macro F1, QWK, and five-class argmax errors. For DR0 vs. DR1–4 with five logits, the usual score is the sum of the softmax probabilities for DR1–4. AP01 and AP23 use only the corresponding ground-truth grade pairs and the appropriate logit difference or equivalent binary score. Macro AP averages one-vs-rest AP. AP denotes average precision where PR-AUC is defined that way. Lesion localization, image-level detection, and synthetic localization have separate endpoints.
3. Record the epoch, selection criterion (e.g. validation BCE, macro F1, F2, or AP01), threshold, and the split used to fit it. Retrospective F2 at specificity ≥90% describes an operating point on that validation split. For a future test, freeze the selected threshold and report achieved specificity. For comparisons of KD, augmentation, or resolution, report the matched budget and other factors that varied.
4. Report patient-resampled confidence intervals for paired differences where available and the number of training seeds. Intervals for saved checkpoints quantify cohort sampling variability, with training and prior selection fixed. Record inference precision, such as BF16 or FP32, when it affects reproducibility.
5. Report input resolution, the inference or training path, device, numeric precision, physical batch size, measurement scope, and units. Distinguish total parameters, trainable parameters, MACs, and allocated and reserved VRAM.
