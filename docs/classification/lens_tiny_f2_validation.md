# Walidacja LENS-Tiny po pierwszym treningu

Punkt pracy z maksymalnym F2 przy swoistości co najmniej 90% zmniejszył liczbę pominiętych przypadków w walidacji z 523 do 401 względem progu 0,5. W tej samej walidacji ConvNeXtV2-Pico i ConvNeXt-Tiny z CLAHE miały po 230 pominiętych przypadków przy własnych optymalnych progach F2 i tym samym ograniczeniu.

## Przebieg 60 epok

Trening rozpoczął się od losowych wag i używał nieważonej CE, fizycznego batcha 8, akumulacji do 32 i natywnego CUDA BF16. Zapisany checkpoint pochodzi z epoki 54. Jego binary BCE wynosi 0,36358, a stan AdamW zawiera 35 910 aktualizacji. Historia zawiera 60 epok, a wartości CE treningu, binary BCE i LR w TensorBoard są zgodne z historią. F2 poniżej obliczono z zapisanych TP, FP i FN dla progu 0,5. [Konfiguracja](../../results/classification/transfer_learning/lens_tiny/lens_tiny_5class/20261205T133403Z-c9b2e9f4/config.json) · [Historia](../../results/classification/transfer_learning/lens_tiny/lens_tiny_5class/20261205T133403Z-c9b2e9f4/history.csv)

| Epoka | LR | CE train | CE val | Binary BCE | ROC-AUC | PR-AUC | Recall | Swoistość | F1 | F2 | Accuracy 5 klas | Macro F1 | QWK |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6.000e-5 | 0,8804 | 0,8453 | 0,5642 | 0,6299 | 0,3844 | 0,0016 | 0,9994 | 0,0032 | 0,0020 | 0,7309 | 0,1689 | 0,0000 |
| 5 | 3.000e-4 | 0,8478 | 0,8349 | 0,5589 | 0,6626 | 0,4395 | 0,0450 | 0,9926 | 0,0845 | 0,0553 | 0,7330 | 0,1791 | 0,0318 |
| 10 | 2.961e-4 | 0,7460 | 0,7301 | 0,4868 | 0,7533 | 0,6048 | 0,2924 | 0,9725 | 0,4277 | 0,3347 | 0,7527 | 0,2779 | 0,3731 |
| 20 | 2.545e-4 | 0,6616 | 0,6526 | 0,4375 | 0,7980 | 0,6933 | 0,3952 | 0,9716 | 0,5368 | 0,4418 | 0,7793 | 0,4147 | 0,5817 |
| 30 | 1.798e-4 | 0,5773 | 0,6140 | 0,4106 | 0,8286 | 0,7451 | 0,5590 | 0,9358 | 0,6450 | 0,5905 | 0,7985 | 0,4699 | 0,6754 |
| 40 | 9.558e-5 | 0,5279 | 0,5669 | 0,3706 | 0,8536 | 0,7840 | 0,5815 | 0,9524 | 0,6798 | 0,6172 | 0,8165 | 0,4801 | 0,7087 |
| 45 | 5.840e-5 | 0,5047 | 0,5669 | 0,3707 | 0,8500 | 0,7800 | 0,5663 | 0,9589 | 0,6750 | 0,6053 | 0,8169 | 0,4613 | 0,7007 |
| 50 | 2.865e-5 | 0,4899 | 0,5580 | 0,3647 | 0,8577 | 0,7935 | 0,5960 | 0,9577 | 0,6967 | 0,6326 | 0,8188 | 0,4841 | 0,7169 |
| 54 | 1.183e-5 | 0,4813 | 0,5618 | 0,3636 | 0,8590 | 0,7945 | 0,5799 | 0,9630 | 0,6902 | 0,6195 | 0,8173 | 0,4731 | 0,7184 |
| 60 | 2.446e-7 | 0,4782 | 0,5582 | 0,3644 | 0,8593 | 0,7953 | 0,6056 | 0,9550 | 0,7011 | 0,6405 | 0,8178 | 0,4873 | 0,7189 |

Minimum pięcioklasowej CE i maksimum pięcioklasowej accuracy wypadły w epoce 50 (0,5580 i 0,8188). Maksimum macro F1 wyniosło 0,4886 w epoce 47, QWK 0,7201 w 48, ROC-AUC 0,8607 w 56, a PR-AUC 0,7953 w 60. Przy 0,5 najwyższy recall to 0,6273 w epoce 36, F1 0,7011 w 60 i F2 0,6461 w 55. Maksima pochodzą z różnych checkpointów.

Średnia CE treningu spadła z 0,5065 w epokach 41–50 do 0,4807 w epokach 51–60. Średnia CE walidacji spadła z 0,5660 do 0,5618, binary BCE z 0,3713 do 0,3669, a ROC-AUC wzrósł z 0,8545 do 0,8586. Rosnąca luka CE jest zgodna z narastającym dopasowaniem do treningu, podczas gdy średnie wyniki walidacji nadal poprawiały się powoli. LR spadł do 1,18×10⁻⁵ w epoce 54 i 2,45×10⁻⁷ w 60. Historia wskazuje na malejące korzyści wraz ze zbieżnością i wygaszaniem LR. Ich osobnego wpływu nie da się ustalić na podstawie jednego przebiegu.

## Pomyłki pięcioklasowe i binarne

Macierz argmax z epoki 54 ma wiersze odpowiadające klasie rzeczywistej i kolumny odpowiadające predykcji.

| Prawdziwy stopień | DR0 | DR1 | DR2 | DR3 | DR4 | Recall dokładnego stopnia |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DR0 | 3291 | 6 | 83 | 0 | 1 | 97,34% |
| DR1 | 274 | 9 | 36 | 0 | 1 | 2,81% |
| DR2 | 265 | 12 | 420 | 19 | 14 | 57,53% |
| DR3 | 7 | 0 | 68 | 32 | 11 | 27,12% |
| DR4 | 6 | 0 | 29 | 13 | 29 | 37,66% |

Model przypisał DR0 do 274 z 320 obrazów DR1 i 265 z 730 obrazów DR2. DR3 i DR4 częściej mylił z DR2. Przy binarnym 0,5 pominął odpowiednio 261, 252, 5 i 5 obrazów DR1–DR4. DR1 i DR2 stanowią 513 z 523 binarnych FN (98,1%). Przy progu optymalnym dla F2 i swoistości ≥90% liczby FN w tych klasach wynoszą 213, 181, 5 i 2.

## Porównanie checkpointów na tej samej walidacji

Walidacja `clean_dataset` obejmuje 4 626 obrazów, w tym 3 381 DR0 i 1 245 DR1–DR4. Modele odtworzono w BF16 przy zapisanym preprocessingu i batchu walidacyjnym. Checkpointy porównawcze wybrano z przebiegów z tym samym manifestem według zapisanego minimum walidacyjnego BCE. Dla podstawowego porównania zachowano CLAHE. ConvNeXt-Tiny z crop + resize stanowi dodatkowy punkt odniesienia. ROC-AUC w powtórzonej inferencji różnił się od zapisanej wartości o mniej niż 0,00007 dla każdego checkpointu. Wszystkie progi i wyniki pochodzą z walidacji.

- LENS-Tiny, epoka 54. [Konfiguracja](../../results/classification/transfer_learning/lens_tiny/lens_tiny_5class/20261205T133403Z-c9b2e9f4/config.json) · [Historia](../../results/classification/transfer_learning/lens_tiny/lens_tiny_5class/20261205T133403Z-c9b2e9f4/history.csv)
- ConvNeXtV2-Pico, epoka 7. [Konfiguracja](../../results/classification/transfer_learning/convnextv2_pico/convnextv2_pico_5class/20261204T123633Z-7e00b500/config.json) · [Historia](../../results/classification/transfer_learning/convnextv2_pico/convnextv2_pico_5class/20261204T123633Z-7e00b500/history.csv)
- ConvNeXt-Tiny, epoka 4. [Konfiguracja](../../results/classification/transfer_learning/convnext_tiny/convnext_tiny_5class/20261204T175843Z-2f30a63e/config.json) · [Historia](../../results/classification/transfer_learning/convnext_tiny/convnext_tiny_5class/20261204T175843Z-2f30a63e/history.csv)
- ConvNeXt-Tiny bez CLAHE, epoka 4. [Konfiguracja](../../results/classification/transfer_learning/convnext_tiny/convnext_tiny_5class_no_clahe/20261204T231704Z-c045394c/config.json) · [Historia](../../results/classification/transfer_learning/convnext_tiny/convnext_tiny_5class_no_clahe/20261204T231704Z-c045394c/history.csv)

PR-AUC oznacza average precision. W analizie DR0/DR1 porównano ten sam binarny score `P(DR)` po zawężeniu do prawdziwych DR0 i DR1 oraz wyspecjalizowany ranking różnicą logitów `z1 − z0`. Dwa ostatnie pola używają progów kalibrowanych dla różnicy logitów. Recall DR1 w tabelach progów poniżej dotyczy `P(DR)`.

| Model | Epoka | ROC-AUC | PR-AUC | DR0/1 AUC (score DR) | DR0/1 AP (score DR) | DR0/1 AUC (z1 − z0) | DR0/1 AP (z1 − z0) | DR1 przy Sp ≥90% (z1 − z0) | DR1 przy Sp ≥95% (z1 − z0) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LENS-Tiny | 54 | 0,8591 | 0,7945 | 0,6912 | 0,2126 | 0,6950 | 0,2357 | 33,75% | 23,44% |
| ConvNeXtV2-Pico | 7 | 0,9161 | 0,8777 | 0,7987 | 0,4098 | 0,8097 | 0,4719 | 56,25% | 48,13% |
| ConvNeXt-Tiny | 4 | 0,9229 | 0,8809 | 0,8225 | 0,4239 | 0,8245 | 0,4733 | 60,00% | 46,56% |
| ConvNeXt-Tiny bez CLAHE | 4 | 0,9261 | 0,8851 | 0,8281 | 0,4420 | 0,8331 | 0,4893 | 57,50% | 50,31% |

Podane progi stosują warunek `P(DR) >= próg`. Kandydaci obejmują całe grupy obserwacji o identycznym score. Przy remisie celu wybór preferuje wyższą swoistość, potem recall, a następnie wyższy próg. W tabelach rozbicia per stopień wyniki podzbioru DR0/DR1 używają tego samego progu i wykluczają DR2–DR4 z mianowników.

### LENS-Tiny

| Kryterium | Próg | Precision | Recall | Swoistość | F1 | F2 | Balanced accuracy | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Próg 0,5 | `0.5` | 0,8524 | 0,5799 | 0,9630 | 0,6902 | 0,6195 | 0,7715 | 3256 | 125 | 523 | 722 |
| Maks. F1 | `0.2694471776485443` | 0,7159 | 0,6779 | 0,9009 | 0,6964 | 0,6852 | 0,7894 | 3046 | 335 | 401 | 844 |
| Maks. F2 | `0.12215831875801086` | 0,5159 | 0,8225 | 0,7158 | 0,6341 | 0,7351 | 0,7691 | 2420 | 961 | 221 | 1024 |
| Maks. F2, Sp ≥90% | `0.2694471776485443` | 0,7159 | 0,6779 | 0,9009 | 0,6964 | 0,6852 | 0,7894 | 3046 | 335 | 401 | 844 |
| Maks. recall, Sp ≥90% | `0.2694471776485443` | 0,7159 | 0,6779 | 0,9009 | 0,6964 | 0,6852 | 0,7894 | 3046 | 335 | 401 | 844 |
| Maks. recall, Sp ≥95% | `0.4167686700820923` | 0,8178 | 0,6056 | 0,9503 | 0,6959 | 0,6388 | 0,7780 | 3213 | 168 | 491 | 754 |

| Kryterium | DR1 recall (FN) | DR2 recall (FN) | DR3 recall (FN) | DR4 recall (FN) | DR0/1 precision | DR0/1 F1 | DR0/1 F2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Próg 0,5 | 18,44% (261) | 65,48% (252) | 95,76% (5) | 93,51% (5) | 0,3207 | 0,2341 | 0,2015 |
| Maks. F1 | 33,44% (213) | 75,21% (181) | 95,76% (5) | 97,40% (2) | 0,2421 | 0,2808 | 0,3107 |
| Maks. F2 | 58,75% (132) | 88,22% (86) | 97,46% (3) | 100,00% (0) | 0,1636 | 0,2560 | 0,3870 |
| Maks. F2, Sp ≥90% | 33,44% (213) | 75,21% (181) | 95,76% (5) | 97,40% (2) | 0,2421 | 0,2808 | 0,3107 |
| Maks. recall, Sp ≥90% | 33,44% (213) | 75,21% (181) | 95,76% (5) | 97,40% (2) | 0,2421 | 0,2808 | 0,3107 |
| Maks. recall, Sp ≥95% | 22,50% (248) | 67,95% (234) | 95,76% (5) | 94,81% (4) | 0,3000 | 0,2571 | 0,2368 |

### ConvNeXtV2-Pico

| Kryterium | Próg | Precision | Recall | Swoistość | F1 | F2 | Balanced accuracy | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Próg 0,5 | `0.5` | 0,8633 | 0,7558 | 0,9559 | 0,8060 | 0,7751 | 0,8559 | 3232 | 149 | 304 | 941 |
| Maks. F1 | `0.4845276176929474` | 0,8621 | 0,7582 | 0,9553 | 0,8068 | 0,7770 | 0,8568 | 3230 | 151 | 301 | 944 |
| Maks. F2 | `0.2105090618133545` | 0,7348 | 0,8233 | 0,8906 | 0,7765 | 0,8039 | 0,8569 | 3011 | 370 | 220 | 1025 |
| Maks. F2, Sp ≥90% | `0.2298717498779297` | 0,7502 | 0,8153 | 0,9000 | 0,7814 | 0,8014 | 0,8576 | 3043 | 338 | 230 | 1015 |
| Maks. recall, Sp ≥90% | `0.2298717498779297` | 0,7502 | 0,8153 | 0,9000 | 0,7814 | 0,8014 | 0,8576 | 3043 | 338 | 230 | 1015 |
| Maks. recall, Sp ≥95% | `0.4567214846611023` | 0,8487 | 0,7614 | 0,9500 | 0,8027 | 0,7774 | 0,8557 | 3212 | 169 | 297 | 948 |

| Kryterium | DR1 recall (FN) | DR2 recall (FN) | DR3 recall (FN) | DR4 recall (FN) | DR0/1 precision | DR0/1 F1 | DR0/1 F2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Próg 0,5 | 43,44% (181) | 83,42% (121) | 98,31% (2) | 100,00% (0) | 0,4826 | 0,4572 | 0,4432 |
| Maks. F1 | 44,06% (179) | 83,56% (120) | 98,31% (2) | 100,00% (0) | 0,4829 | 0,4608 | 0,4485 |
| Maks. F2 | 57,50% (136) | 88,77% (82) | 98,31% (2) | 100,00% (0) | 0,3321 | 0,4211 | 0,5016 |
| Maks. F2, Sp ≥90% | 55,31% (143) | 88,36% (85) | 98,31% (2) | 100,00% (0) | 0,3437 | 0,4240 | 0,4930 |
| Maks. recall, Sp ≥90% | 55,31% (143) | 88,36% (85) | 98,31% (2) | 100,00% (0) | 0,3437 | 0,4240 | 0,4930 |
| Maks. recall, Sp ≥95% | 44,38% (178) | 83,97% (117) | 98,31% (2) | 100,00% (0) | 0,4566 | 0,4501 | 0,4463 |

### ConvNeXt-Tiny

| Kryterium | Próg | Precision | Recall | Swoistość | F1 | F2 | Balanced accuracy | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Próg 0,5 | `0.5` | 0,8782 | 0,7357 | 0,9624 | 0,8007 | 0,7604 | 0,8491 | 3254 | 127 | 329 | 916 |
| Maks. F1 | `0.5218931436538696` | 0,8872 | 0,7325 | 0,9657 | 0,8025 | 0,7590 | 0,8491 | 3265 | 116 | 333 | 912 |
| Maks. F2 | `0.16425243020057678` | 0,6713 | 0,8498 | 0,8468 | 0,7501 | 0,8069 | 0,8483 | 2863 | 518 | 187 | 1058 |
| Maks. F2, Sp ≥90% | `0.24273815751075745` | 0,7519 | 0,8153 | 0,9009 | 0,7823 | 0,8017 | 0,8581 | 3046 | 335 | 230 | 1015 |
| Maks. recall, Sp ≥90% | `0.24273815751075745` | 0,7519 | 0,8153 | 0,9009 | 0,7823 | 0,8017 | 0,8581 | 3046 | 335 | 230 | 1015 |
| Maks. recall, Sp ≥95% | `0.42872726917266846` | 0,8479 | 0,7566 | 0,9500 | 0,7997 | 0,7733 | 0,8533 | 3212 | 169 | 303 | 942 |

| Kryterium | DR1 recall (FN) | DR2 recall (FN) | DR3 recall (FN) | DR4 recall (FN) | DR0/1 precision | DR0/1 F1 | DR0/1 F2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Próg 0,5 | 42,81% (183) | 80,14% (145) | 99,15% (1) | 100,00% (0) | 0,5189 | 0,4692 | 0,4437 |
| Maks. F1 | 42,50% (184) | 79,86% (147) | 98,31% (2) | 100,00% (0) | 0,5397 | 0,4755 | 0,4439 |
| Maks. F2 | 65,00% (112) | 89,86% (74) | 99,15% (1) | 100,00% (0) | 0,2865 | 0,3977 | 0,5184 |
| Maks. F2, Sp ≥90% | 57,50% (136) | 87,26% (93) | 99,15% (1) | 100,00% (0) | 0,3545 | 0,4386 | 0,5114 |
| Maks. recall, Sp ≥90% | 57,50% (136) | 87,26% (93) | 99,15% (1) | 100,00% (0) | 0,3545 | 0,4386 | 0,5114 |
| Maks. recall, Sp ≥95% | 46,56% (171) | 82,05% (131) | 99,15% (1) | 100,00% (0) | 0,4686 | 0,4671 | 0,4662 |

### ConvNeXt-Tiny bez CLAHE

| Kryterium | Próg | Precision | Recall | Swoistość | F1 | F2 | Balanced accuracy | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Próg 0,5 | `0.5` | 0,8972 | 0,7357 | 0,9689 | 0,8085 | 0,7632 | 0,8523 | 3276 | 105 | 329 | 916 |
| Maks. F1 | `0.4423161745071411` | 0,8805 | 0,7518 | 0,9624 | 0,8111 | 0,7744 | 0,8571 | 3254 | 127 | 309 | 936 |
| Maks. F2 | `0.15784171223640442` | 0,6644 | 0,8538 | 0,8412 | 0,7473 | 0,8078 | 0,8475 | 2844 | 537 | 182 | 1063 |
| Maks. F2, Sp ≥90% | `0.2357427030801773` | 0,7522 | 0,8193 | 0,9006 | 0,7843 | 0,8049 | 0,8599 | 3045 | 336 | 225 | 1020 |
| Maks. recall, Sp ≥90% | `0.2357427030801773` | 0,7522 | 0,8193 | 0,9006 | 0,7843 | 0,8049 | 0,8599 | 3045 | 336 | 225 | 1020 |
| Maks. recall, Sp ≥95% | `0.39295411109924316` | 0,8518 | 0,7663 | 0,9509 | 0,8068 | 0,7820 | 0,8586 | 3215 | 166 | 291 | 954 |

| Kryterium | DR1 recall (FN) | DR2 recall (FN) | DR3 recall (FN) | DR4 recall (FN) | DR0/1 precision | DR0/1 F1 | DR0/1 F2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Próg 0,5 | 43,44% (181) | 80,00% (146) | 98,31% (2) | 100,00% (0) | 0,5697 | 0,4929 | 0,4560 |
| Maks. F1 | 46,25% (172) | 81,51% (135) | 98,31% (2) | 100,00% (0) | 0,5382 | 0,4975 | 0,4759 |
| Maks. F2 | 64,06% (115) | 90,82% (67) | 100,00% (0) | 100,00% (0) | 0,2763 | 0,3861 | 0,5069 |
| Maks. F2, Sp ≥90% | 57,81% (135) | 87,67% (90) | 100,00% (0) | 100,00% (0) | 0,3551 | 0,4400 | 0,5136 |
| Maks. recall, Sp ≥90% | 57,81% (135) | 87,67% (90) | 100,00% (0) | 100,00% (0) | 0,3551 | 0,4400 | 0,5136 |
| Maks. recall, Sp ≥95% | 47,81% (167) | 83,29% (122) | 98,31% (2) | 100,00% (0) | 0,4796 | 0,4789 | 0,4784 |
