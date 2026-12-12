# LensNet V3-A i audyt V2 KD

## Wybór checkpointów V2 KD

W runie `20261210T221431Z-3a6c6509` oba pliki `best_macro_f1_model.pt` i `best_model.pt` wskazują epokę **72**, która osiągnęła surowe maksimum **0,6054860440**. Referencja patience pochodzi z epoki 61, z wynikiem 0,6049354393. Przyrost o 0,0005506047 wystarczył do zapisu checkpointu, a licznik nadal działał według `min_delta=0,001`. Trening zakończył się w epoce 73 po 12 epokach bez poprawy o wymagany próg. Najlepszy CE pochodzi z epoki 73, najlepsze binarne F2 z epoki 52. Metadane checkpointów i odpowiednie wiersze historii są zgodne. [Epoki, wartości metryk i SHA-256](../../runs/lensnet-v3a/v2-kd-audit/selection.json)

## Walidacja i reprezentacje

Inferencję wykonano w CUDA BF16 na 4626 obrazach walidacyjnych `clean_dataset` od 2489 pacjentów. W kolejności DR0–DR4 kohorta liczy 3381 / 320 / 730 / 118 / 77. Etykieta przewidywana pochodzi z `argmax`. Macro AP i AUC to średnie one-vs-rest. Ponowne pakowanie batchy w BF16 daje drobne różnice względem historii. V2 CE ma zachowane checkpointy selekcji z epok 39, 51 i 60. Bezpośrednie porównanie w tej samej epoce wykorzystuje **KD 60 i CE 60**.

| Model / wybór | Epoka | Macro F1 | QWK | Macro AP | Macro AUC |
|---|---:|---:|---:|---:|---:|
| V2 KD, migawka | 20 | 0,479 | 0,733 | 0,554 | 0,889 |
| V2 KD, migawka | 40 | 0,549 | 0,790 | 0,640 | 0,914 |
| V2 KD, migawka | 60 | 0,593 | 0,805 | 0,648 | 0,921 |
| **V2 KD, najlepszy Macro F1** | **72** | **0,606** | 0,807 | 0,644 | 0,919 |
| V2 KD, najlepszy CE | 73 | 0,605 | 0,819 | 0,644 | 0,922 |
| V2 KD, najlepsze binarne F2 | 52 | 0,575 | 0,798 | 0,639 | 0,920 |
| V2 CE, najlepszy Macro F1 | 60 | 0,563 | 0,775 | 0,574 | 0,899 |
| V2 CE, najlepszy CE | 39 | 0,537 | 0,757 | 0,590 | 0,897 |
| V2 CE, najlepsze binarne F2 | 51 | 0,538 | 0,772 | 0,585 | 0,896 |
| Tiny V1 KD, najlepszy CE | 72 | 0,565 | 0,797 | 0,630 | 0,917 |
| Tiny V1 KD, najlepsze binarne F2 | 64 | 0,557 | 0,789 | 0,629 | 0,912 |
| Oryginalny Dual-Tiny, najlepszy Macro F1 | 56 | 0,589 | 0,800 | 0,611 | 0,916 |

### Klasy i macierze pomyłek

Komórki zawierają precision / recall / F1 / AP. Do głównego porównania Tiny V1 KD wybrano epokę 72, silniejszą w Macro F1 i QWK spośród jego zapisanych checkpointów. [Metryki klasowe wszystkich ocenionych punktów](../../runs/lensnet-v3a/v2-kd-audit/classes.csv)

| Klasa | V2 KD 72 | V2 CE 60 | Tiny V1 KD 72 | Dual-Tiny 56 |
|---|---|---|---|---|
| DR0 | 0,901 / 0,969 / 0,933 / 0,958 | 0,890 / 0,969 / 0,927 / 0,946 | 0,892 / 0,977 / 0,933 / 0,956 | 0,902 / 0,964 / 0,932 / 0,956 |
| DR1 | 0,503 / 0,241 / 0,326 / 0,327 | 0,458 / 0,222 / 0,299 / 0,266 | 0,550 / 0,191 / 0,283 / 0,329 | 0,517 / 0,244 / 0,331 / 0,338 |
| DR2 | 0,699 / 0,670 / 0,684 / 0,719 | 0,686 / 0,601 / 0,641 / 0,657 | 0,714 / 0,637 / 0,673 / 0,734 | 0,671 / 0,662 / 0,666 / 0,676 |
| DR3 | 0,517 / 0,381 / 0,439 / 0,496 | 0,461 / 0,347 / 0,396 / 0,399 | 0,475 / 0,322 / 0,384 / 0,482 | 0,529 / 0,390 / 0,449 / 0,471 |
| DR4 | 0,820 / 0,532 / 0,646 / 0,718 | 0,623 / 0,494 / 0,551 / 0,604 | 0,537 / 0,571 / 0,553 / 0,651 | 0,667 / 0,494 / 0,567 / 0,612 |

Wiersze poniżej to klasy rzeczywiste, kolumny w każdym wektorze to predykcje DR0–DR4. [Macierze dla wszystkich checkpointów](../../runs/lensnet-v3a/v2-kd-audit/confusion.json)

| Rzeczywista | V2 KD 72 | V2 CE 60 | Tiny V1 KD 72 | Dual-Tiny 56 |
|---|---|---|---|---|
| DR0 | 3275 / 37 / 69 / 0 / 0 | 3275 / 27 / 78 / 0 / 1 | 3303 / 18 / 56 / 0 / 4 | 3258 / 30 / 93 / 0 / 0 |
| DR1 | 193 / 77 / 49 / 0 / 1 | 211 / 71 / 37 / 0 / 1 | 208 / 61 / 50 / 0 / 1 | 189 / 78 / 53 / 0 / 0 |
| DR2 | 166 / 37 / 489 / 32 / 6 | 187 / 54 / 439 / 34 / 16 | 189 / 29 / 465 / 30 / 17 | 163 / 43 / 483 / 27 / 14 |
| DR3 | 2 / 1 / 68 / 45 / 2 | 4 / 2 / 66 / 41 / 5 | 1 / 1 / 62 / 38 / 16 | 1 / 0 / 66 / 46 / 5 |
| DR4 | 0 / 1 / 25 / 10 / 41 | 4 / 1 / 20 / 14 / 38 | 1 / 2 / 18 / 12 / 44 | 0 / 0 / 25 / 14 / 38 |

V2 KD zyskuje wobec V2 CE najwięcej w F1 klasy DR4 (+0,095). Dual-Tiny nadal ma nieco wyższe F1 w DR1 i DR3. W V2 KD 193 z 320 przypadków DR1 przechodzi do DR0, a 68 ze 118 przypadków DR3 do DR2. AUC marginesu DR0–DR1 rośnie względem V2 CE z 0,778 do 0,823, tuż poniżej 0,830 Dual-Tiny. Dla DR2–DR3 rośnie z 0,822 do 0,852, blisko Dual-Tiny (0,850) i poniżej Tiny V1 KD (0,863). [Sąsiednie pary stopni](../../runs/lensnet-v3a/v2-kd-audit/adjacent.csv)

### Sondy liniowe

Dla wszystkich modeli użyto tej samej losowej próby treningowej bez augmentacji, z seedem 42 i maksymalnie 600 obrazami na klasę (łącznie 2701). Pacjenci treningowi i walidacyjni byli rozłączni. Zamrożone cechy mierzono po GAP na S1–S4, po fuzji oraz tuż przed końcową warstwą liniową. Standaryzację, PCA48, ponowną standaryzację i zbalansowaną regresję logistyczną (`C=0,1`) dopasowano na treningu. W Dual-Tiny etapy i fuzja pochodzą z toru globalnego, a embedding końcowy łączy 192 cechy toru globalnego i 128 cech głowicy korekcyjnej. Oba wektory razem wystarczają do odtworzenia końcowych logitów Dual-Tiny.

| Model / epoka | S1 | S2 | S3 | S4 | S3 + S4 | Fuzja | Embedding |
|---|---:|---:|---:|---:|---:|---:|---:|
| V2 KD 20 | 0,326 | 0,401 | 0,454 | 0,442 | 0,463 | 0,511 | 0,510 |
| V2 KD 40 | 0,348 | 0,434 | 0,487 | 0,497 | 0,497 | 0,567 | 0,568 |
| V2 KD 60 | 0,351 | 0,428 | 0,489 | 0,467 | 0,479 | 0,559 | 0,582 |
| V2 KD 72 | 0,349 | 0,425 | 0,491 | 0,483 | 0,490 | 0,553 | 0,584 |
| V2 KD 73 | 0,355 | 0,435 | 0,498 | 0,484 | 0,496 | 0,555 | 0,577 |
| V2 KD 52 | 0,347 | 0,427 | 0,488 | 0,484 | 0,492 | 0,576 | 0,578 |
| V2 CE 60 | 0,338 | 0,398 | 0,457 | 0,447 | 0,452 | 0,521 | 0,546 |
| Tiny V1 KD 72 | 0,318 | 0,439 | 0,535 | 0,542 | 0,555 | 0,562 | 0,569 |
| Tiny V1 KD 64 | 0,327 | 0,435 | 0,526 | 0,541 | 0,552 | 0,556 | 0,567 |
| Dual-Tiny 56 | 0,261 | 0,331 | 0,352 | 0,346 | 0,353 | 0,366 | 0,553 |

W tabeli podano walidacyjne Macro AP sond. Przy porównaniu w epoce 60 poprawa V2 po KD zaczyna się przed fuzją. Wzrost w S1–S4 wynosi odpowiednio +0,013 / +0,031 / +0,032 / +0,020, w fuzji +0,038, a w embeddingu +0,036. Dla DR1 AP sondy S3 rośnie z 0,103 do 0,120, AP S4 wynosi około 0,090 w obu modelach, a fuzja i embedding zyskują odpowiednio +0,052 i +0,038. Dla DR3 S2 zyskuje +0,097, S3 +0,023 i S4 +0,013, a końcowy embedding pozostaje około 0,382. KD poprawił separację w backbone'u w tym przebiegu, lecz zysk DR1 największy jest za fuzją. Tiny V1 KD wyraźnie wygrywa z V2 KD w S3 i S4, podczas gdy V2 KD 72 ma wyższe Macro AP końcowego embeddingu. Odczyty opisują separację liniową dla konkretnego seedu i protokołu sondy. [Sondy i metryki klasowe sond](../../runs/lensnet-v3a/v2-kd-audit/probes.csv) · [AP każdej klasy](../../runs/lensnet-v3a/v2-kd-audit/probe_classes.csv)

Sparowany bootstrap 400 losowań pacjentów w epoce 60 daje 95% przedziały różnicy Macro AP KD–CE 0,009–0,050 dla S2, 0,007–0,055 dla S3, 0,012–0,063 dla fuzji oraz 0,008–0,060 dla embeddingu. W S1 i S4 przedziały obejmują zero. Sonda końca pełnego Dual-Tiny osiąga 0,553 Macro AP wobec 0,366 dla jego fuzji globalnej. Przyrost obejmuje tor lokalny i głowicę korekcyjną. [Przedziały bootstrap](../../runs/lensnet-v3a/v2-kd-audit/paired_bootstrap_epoch_60.csv)

Walidacyjne Macro AP KD osiąga 0,648 w epoce 60, a Macro F1 rośnie dalej do epoki 72 przy Macro AP 0,644. Wzrost Macro F1 pod koniec pokazuje zmianę jakości decyzji `argmax`, a najlepsze rankingi prawdopodobieństw obserwujemy wcześniej. CE wybrany w epoce 73 ma najwyższe QWK z ocenionych punktów (0,819).

## Architektura i rzeczywisty koszt

Każdy z 17 bloków przekazuje wspólne wejście `B×C×H×W` do pełnoszerokich filtrów depthwise `3×3`, `5×5` i `5×5, d=2`. Padding 1/2/4 zachowuje rozmiary. Trzeci filtr ma efektywne pole 9×9 i 25 uczonych współczynników na kanał. Trzy projekcje `1×1 C→1`, po jednej na gałąź, tworzą logits `B×3×H×W`. Zerowe wagi i bias ustawiają początkowo udział 1/3 dla każdej skali w każdej pozycji. Softmax po gałęziach i suma ważona korzystają z FP32 w przebiegu AMP BF16. Wynik przyjmuje dtype gałęzi przed przejściem do BN, ekspansji `1×1`, BN, GELU, projekcji `1×1`, BN, SE tam, gdzie był w V2, stochastic depth i dodania połączenia rezydualnego.

V3-A dziedziczy stem z resztą, downsampling, szerokości 64/128/288/512, głębokości 2/3/8/4, ekspansje 2/2/3/3 oraz SE na końcach S2–S4. Fuzja top-down nadal projektuje etapy do 96 kanałów, łączy GAP z attention pooling i podaje wektor 192 do pięcioklasowej głowicy.

| Moduł | Parametry V2 | Parametry V3-A | GMAC V2 | GMAC V3-A |
|---|---:|---:|---:|---:|
| S1, 128×128 | 35 968 | 41 734 | 0,573 | 0,673 |
| S2, 64×64 | 210 448 | 227 737 | 0,832 | 0,908 |
| S3, 32×32 | 4 064 580 | 4 168 284 | 4,117 | 4,230 |
| S4, 16×16 | 6 412 864 | 6 505 036 | 1,620 | 1,645 |
| Stem, downsampling, fuzja i klasyfikator | 930 888 | 930 888 | 1,098 | 1,098 |
| **Cała sieć** | **11 654 748** | **11 873 679** | **8,240** | **8,554** |

Blok z kanałami `C` ma dodatkowo `45C+3` parametrów. Koszt filtrów depthwise rośnie z 17 do 59 współczynników na kanał. Bramki dodają `3C+3` parametrów i `3CHW` MAC. Łącznie V3-A dodaje 218 931 parametrów (+1,88%) i 0,315 GMAC (+3,82%). Pomiar zlicza konwolucje, warstwy liniowe, iloczyn attention pooling i sumę ważoną długości trzy. Sam koszt konwolucji, warstw liniowych i attention pooling wynosi 8,534 GMAC dla V3-A. Softmax, operacje elementowe poza sumą skal, interpolacja, BN i ruch pamięci mają odzwierciedlenie w pomiarze czasu.

## Benchmark i testy

Pomiar na RTX 4070 Ti SUPER, PyTorch 2.11.0+cu128, z wyłączonym `cudnn.benchmark`, przy tym samym cache CLAHE 512, seedzie 42, AdamW, BF16 i nauczycielu KD z epoki 4. Przepustowość treningu to mediana trzech przebiegów po 384 obrazach, z pominięciem pierwszych 64. Pomiar inferencji obejmuje wyłącznie forward studenta na tensorach CUDA 512×512 i podaje medianę 40 iteracji po 10 rozgrzewkowych. [Pomiary i profil operatorów](../../runs/lensnet-v3a/benchmark.json)

| Pomiar | V2 KD | V3-A KD |
|---|---:|---:|
| Fizyczny batch / akumulacja | 16 / 2 | 16 / 2 |
| Trening, obrazy/s | 125,7 | 65,7 |
| Szczyt alokacji / rezerwacji treningu, MiB | 4220 / 4472 | 5636 / 5858 |
| Inferencja, batch 1, ms/batch | 14,78 | 20,92 |
| Inferencja, batch 16, ms/batch | 22,33 | 44,71 |

Batch 16 zmieścił się w pamięci, a wszystkie parametry otrzymały skończone i niezerowe gradienty w benchmarku. Przepustowość spadła o około 48%. GMAC opisują arytmetykę, a czas obejmuje wykonanie trzech pełnoszerokich filtrów, operacje bramkowania i transfery danych.

Smoke CUDA BF16 objął dwie epoki na 37 obrazach treningowych i 25 walidacyjnych. Przerwanie nastąpiło po atomowym zapisie pełnego stanu epoki 1, przed publikacją migawki. Standardowe `--resume` odtworzyło publikację migawki i dokończyło epokę 2. Potwierdzono sześć batchy fizycznych, cztery aktualizacje AdamW, stan schedulera, zachowanie zamrożonego nauczyciela, kontrolę funkcji straty oraz ścisłe ładowanie obu migawek i wszystkich czterech checkpointów selekcji. [Wynik smoke testu](../../runs/lensnet-v3a/smoke-16/smoke_verification.json)

Regresje związane z LensNet, KD, ewaluacją, konsolą i zapisem wyników przeszły w liczbie 52 testów (33 subtesty). Pełny katalog `tests/classification` zakończył się wynikiem 117 zdanych i 3 błędów w `retinal_metric`. Ścieżki tych testów wskazują na brakujące lokalnie archiwalne artefakty `results/retinal_restoration`, `results/retinal_metric_v3` oraz `results/retinal_metric_long`.

## Uruchomienie i diagnostyka

```powershell
$env:EYEPACS_DATASET_ROOT = 'F:/ZPB/dataset/original'
python scripts/train_transfer_learning.py --experiment lens_v3a_tiny_5class_kd
```

Preset używa `clean_dataset`, cache crop → CLAHE → resize 512 i augmentacji V2 KD. Student startuje z losowych wag. Zamrożony ConvNeXt-Tiny CLAHE z epoki 4 jest przypięty przez SHA-256. Funkcja straty to `0,5 × CE + 0,5 × T² × KL` przy `T=3`. AdamW ma LR 0,0003 i weight decay 0,0001, warmup trwa 10 epok, a reszta harmonogramu używa cosine decay w horyzoncie 120 epok. Obowiązuje early stopping z patience 12 i `min_delta=0,001`. Wspólny reporter zachowuje metryki i sposób prezentacji presetu `lens_tiny_5class_kd_f2`.

Run trafia do `results/classification/knowledge_distillation/lens_v3a_tiny/lens_v3a_tiny_5class_kd/<run_id>/`. `last_checkpoint.pt` jest atomowym pełnym zapisem epoki. Zapisy selektorów to `best_model.pt`, `best_macro_f1_model.pt`, `best_val_ce_model.pt` i `best_tuned_f2_model.pt`. Migawki `epoch_20.pt`, `epoch_40.pt` i `epoch_60.pt` powstają po ukończeniu odpowiednich epok. Wznowienie korzysta z `python scripts/train_transfer_learning.py --resume <run_dir>`.

```powershell
python scripts/diagnose_lens_v3a.py --checkpoint <run_dir>/best_macro_f1_model.pt --output <run_dir>/scale_diagnostics.json --per-grade 32 --gradients
```

Diagnostyka agreguje online histogramy wag, średnie udziały, zmienność przestrzenną i między obrazami, entropię, częstość największej wagi i udział pozycji z wagą poniżej 0,01. Dodatkowo raportuje RMS aktywacji i opcjonalnie RMS gradientów wyjść gałęzi, jąder depthwise i bramek. Statystyki wag mają przekroje per blok, etap i klasa DR0–DR4. Opcja `--uniform` zastępuje mapy wag przez 1/3 na tym samym checkpoincie, także przez API `set_uniform_scales()`. Mapy aktywacji nie są zapisywane, a trening nie uruchamia diagnostyki.

Na migawce smoke z epoki 2 odczyt adaptacyjny wykazał niewielką zmienność przestrzenną i 204 skończone, niezerowe statystyki RMS gradientów. W trybie jednostajnym każda gałąź miała średni udział 1/3, zerową zmienność oraz entropię znormalizowaną 1. [Diagnostyka adaptacyjna](../../runs/lensnet-v3a/scale-adaptive-smoke.json) · [Diagnostyka jednostajna](../../runs/lensnet-v3a/scale-uniform-smoke.json)

## Odtworzenie pomiarów

```powershell
python scripts/benchmark_lens_v2.py --experiment lens_v2_tiny_5class_kd --experiment lens_v3a_tiny_5class_kd --batch-size 16 --inference --repeats 3 --output runs/lensnet-v3a/benchmark.json
python scripts/smoke_lens_v2_kd.py --experiment lens_v3a_tiny_5class_kd --output runs/lensnet-v3a/smoke-recheck
python scripts/compare_lens_v2_kd.py --v2-kd-run results/classification/knowledge_distillation/lens_v2_tiny/lens_v2_tiny_5class_kd/20261210T221431Z-3a6c6509 --output runs/lensnet-v3a/v2-kd-audit --bootstrap
```
