# EyePACS missing-test queue

The audit found **50 pending result rows**, **31 reusable test results**, and **3 selected ensemble rules awaiting individual test predictions**. The pending rows contain 48 checkpoint evaluations and two combinations that reuse those checkpoint predictions. The [CSV](../../results/classification/final_test_results.csv) records the source path and checkpoint hash for each row.

## Pending test results

| Family | Experiment | Run ID | Saved epoch | Best history epoch |
|---|---|---|---:|---:|
| Ensemble and probability fusion | `five_grade_ensemble_GDF_weighted` | `20261215T141736Z-33e58a27` | N/A | N/A |
| Ensemble and probability fusion | `v4_probability_fusion_GD_soft` | `20261215T121920Z-a3453eb9` | N/A | N/A |
| LensNet Dual and DR01 hierarchies | `lens_detail_dr01_multitask_1024_hierarchy` | `20261208T192808Z-e5b4b689` | 10 | N/A |
| LensNet Dual and DR01 hierarchies | `lens_dual_tiny_5class_f2` | `dual-20261207T021419Z-baseline` | 56 | 56 |
| LensNet Dual and DR01 hierarchies | `lens_dual_tiny_dr01_fusion` | `1796683761013` | 17 | N/A |
| LensNet Dual and DR01 hierarchies | `lens_dual_tiny_dr01_hierarchy` | `1796686258383` | 17 | N/A |
| LensNet Dual and DR01 hierarchies | `lens_dual_tiny_dr01_hierarchy_1024` | `1796721614531` | 15 | N/A |
| LensNet Dual and DR01 hierarchies | `lens_dual_tiny_dr01_specialist` | `20261207T181159Z-1407aad5` | 6 | 6 |
| LensNet V1 | `lens_tiny_5class` | `20261205T133403Z-c9b2e9f4` | 54 | 47 |
| LensNet V1 | `lens_tiny_5class_dr01_f2` | `20261206T011402Z-9fe42c69` | 56 | 66 |
| LensNet V1 | `lens_tiny_5class_kd_f2` | `20261206T162657Z-519f1bca` | 72 | 65 |
| LensNet V1 | `lens_tiny_5class_kd_ordinal_f2` | `20261206T212119Z-b1ae2675` | 77 | 66 |
| LensNet V1 | `lens_v1_capacity_matched_5class` | `20261209T203341Z-e072ec24` | 59 | 59 |
| LensNet V2 and frozen readouts | `lens_v2_tiny_5class` | `20261209T154709Z-57fbf6d5` | 60 | 60 |
| LensNet V2 and frozen readouts | `lens_v2_tiny_5class_kd` | `20261210T221431Z-3a6c6509` | 72 | 72 |
| LensNet V2 and frozen readouts | `lens_v2_tiny_5class_kd_frozen_lesion_probe` | `20261212T200538Z-c1218216` | 23 | 23 |
| LensNet V2 and frozen readouts | `lens_v2_tiny_5class_kd_frozen_probe` | `20261212T200145Z-a323abc0` | 10 | 10 |
| LensNet V3-A | `lens_v3a_tiny_5class_kd` | `20261211T121831Z-d9216402` | 47 | 47 |
| LensNet V4 | `lens_v4_tiny_5class_factor_both` | `20261212T210000Z-4ac9a8f6` | 9 | 9 |
| LensNet V4 | `lens_v4_tiny_5class_factor_both` | `20261212T210135Z-f5803230` | 9 | 9 |
| LensNet V4 | `lens_v4_tiny_5class_factor_both` | `20261212T210210Z-756c4968` | 2 | 2 |
| LensNet V4 | `lens_v4_tiny_5class_factor_g` | `20261212T205929Z-8723f1b9` | 5 | 5 |
| LensNet V4 | `lens_v4_tiny_5class_factor_g` | `20261212T210128Z-a8667ba2` | 5 | 5 |
| LensNet V4 | `lens_v4_tiny_5class_factor_g` | `20261212T210203Z-393523d5` | 3 | 3 |
| LensNet V4 | `lens_v4_tiny_5class_flat_both` | `20261212T211556Z-3d664c3a` | 6 | 6 |
| LensNet V4 | `lens_v4_tiny_5class_flat_both` | `20261212T211618Z-b4f33672` | 5 | 5 |
| LensNet V4 | `lens_v4_tiny_5class_flat_both` | `20261212T211641Z-77d3669a` | 12 | 12 |
| LensNet V4 | `lens_v4_tiny_5class_flat_g` | `20261212T205916Z-6e442bc7` | 7 | 7 |
| LensNet V4 | `lens_v4_tiny_5class_flat_g` | `20261212T210116Z-3e295945` | 5 | 5 |
| LensNet V4 | `lens_v4_tiny_5class_flat_g` | `20261212T210150Z-8a74cd9f` | 4 | 4 |
| LensNet V4 | `lens_v4_tiny_5class_image_split_full` | `20261214T231517Z-67c2ea69` | 10 | 10 |
| LensNet V4 | `lens_v4_tiny_5class_split` | `20261212T211602Z-de2114cc` | 5 | 5 |
| LensNet V4 | `lens_v4_tiny_5class_split` | `20261212T211625Z-87da7405` | 5 | 5 |
| LensNet V4 | `lens_v4_tiny_5class_split` | `20261212T211646Z-f9d79741` | 11 | 11 |
| LensNet V4 | `lens_v4_tiny_5class_split_kd23` | `20261212T211610Z-241ce372` | 5 | 5 |
| LensNet V4 | `lens_v4_tiny_5class_split_kd23` | `20261212T211632Z-629b46d4` | 7 | 7 |
| LensNet V4 | `lens_v4_tiny_5class_split_kd23` | `20261212T211652Z-374b9604` | 9 | 9 |
| Multi-Teacher study | `lens_v2_tiny_5class_ce_control` | `v2-ce-seed42` | 10 | N/A |
| Multi-Teacher study | `lens_v2_tiny_5class_multi_teacher_kd` | `v2-kd-seed42` | 8 | N/A |
| Other completed classifiers | `mobilenetv3_large_5class` | `20261204T152545Z-3fcf99c5` | 22 | 22 |
| Standalone Detail | `lens_detail_5class_classification_1024_scratch` | `20261213T171708Z-3e88747e` | 59 | 59 |
| Standalone Detail | `lens_detail_5class_multitask_1024_scratch` | `20261213T171708Z-3e88747e` | 40 | 40 |
| Standalone Detail | `lens_detail_5class_repool_detail` | `20261213T011633Z-511d2c40` | 10 | 10 |
| Standalone Detail | `lens_detail_5class_repool_pretrained` | `20261213T011633Z-511d2c40` | 16 | 16 |
| Standalone Detail | `lens_detail_dr01` | `20261207T190548Z-59ce958a` | 47 | 47 |
| Standalone Detail | `lens_detail_dr01_classification_1024_scratch` | `20261214T084636Z-046d61d5` | 14 | 14 |
| Standalone Detail | `lens_detail_dr01_finetune` | `20261207T215446Z-3aca4c49` | 10 | 10 |
| Standalone Detail | `lens_detail_dr01_finetune_1024` | `20261208T013049Z-1acb62e1` | 9 | 9 |
| Standalone Detail | `lens_detail_dr01_multitask_1024` | `20261208T192808Z-e5b4b689` | 3 | 3 |
| Standalone Detail | `lens_detail_dr01_multitask_1024_scratch` | `20261214T084636Z-046d61d5` | 34 | 34 |

## Previously tested runs

Each row preserves the archived test cohort. The workbook confirmation covers all 12 clean-dataset rows.

| Architecture | Experiment | Run ID | Test cohort | Tested epoch |
|---|---|---|---|---:|
| convnext_base | `base_scheduler` | `20261121T175100Z-447bc43c` | original | 4 |
| convnext_base | `base_unfreeze` | `20261121T220159Z-23144674` | original | 8 |
| convnext_base | `base_unfreeze` | `20261122T012313Z-72ecab87` | original | 7 |
| convnext_base | `convnext_base_crop_clahe_resize` | `convnext_base_crop_clahe_resize` | historical_unknown | 4 |
| convnext_large | `convnext_large_crop_clahe_resize_lr5e-5_wd0.01_dropout0.3` | `convnext_large_crop_clahe_resize_lr5e-5_wd0.01_dropout0.3` | historical_unknown | 4 |
| convnext_large | `convnext_large_partial_crop_clahe_resize` | `convnext_large_partial_crop_clahe_resize` | original | 17 |
| convnext_tiny | `convnext_tiny_5class` | `20261123T214443Z-2f17b32d` | original | 6 |
| convnext_tiny | `convnext_tiny_5class` | `20261204T175843Z-2f30a63e` | clean_dataset | 4 |
| convnext_tiny | `convnext_tiny_5class_no_clahe` | `20261124T140520Z-790fbc8e` | original | 6 |
| convnext_tiny | `convnext_tiny_5class_no_clahe` | `20261124T162617Z-fa10ae41` | original | 8 |
| convnext_tiny | `convnext_tiny_5class_no_clahe` | `20261204T231704Z-c045394c` | clean_dataset | 4 |
| convnext_tiny | `convnext_tiny_5class_no_clahe_cleaned_full` | `20261124T215455Z-7a8f3503` | historical_versioned | 4 |
| convnext_tiny | `convnext_tiny_partial` | `20261123T182033Z-b469968a` | original | 6 |
| convnext_tiny | `convnext_tiny_regularized` | `20261123T081734Z-349d2677` | original | 5 |
| convnextv2_atto | `convnextv2_atto_5class` | `20261204T131533Z-47eb9225` | clean_dataset | 8 |
| convnextv2_atto | `convnextv2_atto_5class` | `20261204T185839Z-8a371b90` | clean_dataset | 11 |
| convnextv2_pico | `convnextv2_pico_5class` | `20261204T123633Z-7e00b500` | clean_dataset | 7 |
| convnextv2_pico | `convnextv2_pico_5class` | `20261204T182219Z-45c9f263` | clean_dataset | 7 |
| convnext_large | `crop_clahe_resize` | `crop_clahe_resize` | historical_unknown | 11 |
| convnext_large | `crop_greenben_resize` | `crop_greenben_resize` | historical_unknown | 4 |
| convnext_large | `crop_resize` | `crop_resize` | historical_unknown | 7 |
| efficientnet_b3 | `efficientnet_b3_full` | `20261122T234158Z-471a5386` | original | 17 |
| efficientnet_b3 | `efficientnet_b3_partial` | `20261122T134800Z-3b513c51` | original | 17 |
| efficientnetv2_b3 | `efficientnetv2_b3_5class` | `20261204T015729Z-4002948d` | clean_dataset | 11 |
| efficientnetv2_b3 | `efficientnetv2_b3_5class` | `20261204T223307Z-c1fe9291` | clean_dataset | 9 |
| mobilenetv3_large | `mobilenetv3_large_5class` | `20261204T135906Z-42121e54` | clean_dataset | 22 |
| mobilenetv3_large | `mobilenetv3_large_5class` | `20261204T210829Z-d7502c30` | clean_dataset | 22 |
| mobilevit_s | `mobilevit_s_5class` | `20261204T163919Z-202b082d` | clean_dataset | 16 |
| mobilevit_s | `mobilevit_s_5class` | `20261204T194417Z-fb50deff` | clean_dataset | 13 |
| swin_v2_tiny | `swin_v2_tiny_crop_clahe_resize` | `swin_v2_tiny_crop_clahe_resize` | historical_unknown | 22 |
| dinov3_vits16_linear_probe | `vits16_crop_clahe_resize` | `vits16_crop_clahe_resize` | historical_unknown | 98 |

## Selected ensembles awaiting test predictions

These rules require ConvNeXt-Tiny run `20261204T175843Z-2f30a63e`. Its saved result contains aggregate measures, and the archived ensemble probabilities cover validation. An exact clean-test prediction cache for the protected checkpoint supplies the required remaining input.

| Ensemble | Run ID |
|---|---|
| `five_grade_ensemble_FC_lr` | `20261215T141736Z-33e58a27` |
| `five_grade_ensemble_FC_prior` | `20261215T141736Z-33e58a27` |
| `five_grade_ensemble_GDFC_soft` | `20261215T141736Z-33e58a27` |

## Incomplete training histories

V1 Tiny CE F2 run `20261205T174012Z-8c8c7ede` ended at epoch 80 of 120 before its patience condition. The V4 Image Split runs `20261212T214016Z-784bdbc0` and `20261212T223919Z-57cbc77d` ended at epochs 9 and 11. The completed V4 Image Split Full run is in the queue. One-epoch Pico trials, smoke runs and the intermediate Detail head stage are outside this run list.
