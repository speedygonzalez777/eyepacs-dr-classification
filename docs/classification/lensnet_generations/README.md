# Audyt LensNet V2 i V1 Capacity Matched

**W V2 warto zachować fuzję top-down, wyuczone bramki i attention pooling.** V2 poprawił Macro F1 z 0,474 do 0,563 i QWK z 0,677 do 0,775 względem Capacity Matched, przy niemal identycznej liczbie parametrów. Przyrost względem Tiny CE F2 wyniósł około 0,002 Macro F1 i 0,019 QWK. Dual miał wyższe Macro F1 i QWK przy 6,91 mln parametrów, a Tiny KD zachował większą separację klas w S3 i S4 przy 4,87 mln. Największa rezerwa V2 jest w jakości cech, szczególnie dla DR1–DR3. Zwiększenie szerokości fuzji ma słabsze uzasadnienie niż kontrolowany eksperyment zmieniający nadzór nad backbone’em.

## Protokół i checkpointy

Wszystkie porównania korzystają z tych samych 21 250 obrazów treningowych od 11 469 pacjentów i 4626 obrazów walidacyjnych od 2489 pacjentów z `clean_dataset`. Liczności DR0→DR4 to odpowiednio **15 477 / 1535 / 3337 / 535 / 366** w treningu i **3381 / 320 / 730 / 118 / 77** w walidacji. Zbiory pacjentów są rozłączne. Wykorzystano wyłącznie obrazy treningowe i walidacyjne. Każdy wiersz poniżej opisuje jeden checkpoint zweryfikowany przez SHA-256. AUC i AP są średnimi z pięciu wyników one-vs-rest. Macro F1 i QWK korzystają z `argmax`. Niezależny odtworzony forward CUDA BF16, z innym pakowaniem batchy, daje sporadyczne różnice w predykcjach przy bliskich logitach. CSV zawiera zarówno odtworzone wyniki, jak i metryki archiwalne tego samego checkpointu. [Identyfikatory i sumy kontrolne](checkpoint_manifest.csv) · [Komplet metryk](checkpoints.csv)

| Model | Epoka i selektor | Parametry | Macro F1 | QWK | Macro AUC | Macro AP | CE |
|---|---|---:|---:|---:|---:|---:|---:|
| Tiny V1 CE | 54, binary BCE | 4 874 625 | .472 | .718 | .871 | .544 | .562 |
| Tiny V1 CE F2 | 77, binarne F2 | 4 874 625 | .561 | .756 | .889 | .584 | .571 |
| Tiny V1 KD | 64, binarne F2 | 4 874 625 | .557 | .789 | .912 | .629 | .465 |
| Tiny V1 KD | 72, CE | 4 874 625 | .565 | .797 | .917 | .630 | .463 |
| Dual-Tiny | 48, CE | 6 905 196 | .557 | .787 | .916 | .610 | .469 |
| Dual-Tiny | 56, Macro F1 | 6 905 196 | .589 | .800 | .916 | .611 | .470 |
| Dual-Tiny | 59, binarne F2 | 6 905 196 | .565 | .790 | .913 | .603 | .481 |
| V2 | 39, CE | 11 654 748 | .537 | .757 | .897 | .590 | .503 |
| V2 | 51, binarne F2 | 11 654 748 | .538 | .772 | .896 | .585 | .514 |
| V2 | 60, Macro F1 | 11 654 748 | .563 | .775 | .899 | .574 | .526 |
| Capacity Matched | 42, oryginalny Macro F1 | 11 748 329 | .459 | .646 | .844 | .503 | .619 |
| Capacity Matched | 47, CE | 11 748 329 | .453 | .655 | .850 | .515 | .608 |
| Capacity Matched | 59, Macro F1 | 11 748 329 | .472 | .676 | .844 | .515 | .622 |
| Capacity Matched | 62, binarne F2 | 11 748 329 | .472 | .665 | .841 | .506 | .649 |

Na wspólnym wejściu 512 px koszt zliczonych konwolucji, warstw liniowych i attention BMM wynosi **3,74 / 8,02 / 8,24 GMAC** dla Tiny, Capacity Matched i V2. Pomiar pomija m.in. BN, interpolację i narzut pamięci. S3 i S4 stanowią 90% parametrów V2 oraz ok. 70% jego zliczonych MAC. Sama fuzja ma ok. 100 tys. parametrów i 0,218 GMAC. [Koszt według modułów](architecture_cost.csv)

Sparowany bootstrap 400 losowań pacjentów daje dla V2 60 minus Capacity 59 przedziały 95% `[0,051, 0,129]` w Macro F1, `[0,075, 0,121]` w QWK i `[0,032, 0,090]` w Macro AP. Względem Tiny CE F2 przedziały w Macro F1 i AP obejmują zero, a QWK jest wyższe o 0,001–0,038. Względem Dual 56 oraz Tiny KD 72 przedziały wskazują niższe Macro AP i QWK V2. Przedziały opisują zmienność na tej kohorcie dla wybranych checkpointów. Nie obejmują zróżnicowania między seedami ani selekcji checkpointów na tej samej walidacji. [Przedziały dla modeli i sond](paired_patient_bootstrap.csv)

## Konfiguracja i ciągłość treningu

Wszystkie pięcioklasowe studia startowały z losowo inicjalizowanym modelem studenta, z AdamW, jednym aktywnym LR (3 × 10⁻⁴), weight decay (10⁻⁴), dropoutem 0,2, drop path 0,05, efektywnym batchem 32 i BF16. Seedy modelu i loadera to 42. Każdy używał cache crop → CLAHE → resize i normalizacji ImageNet. Augmentacja single-view wyłącznie w treningu stosowała odbicie poziome p=0,5, obrót ±15°, zoom 1,00–1,05 z p=0,3 oraz zmianę jasności i kontrastu (α 0,9–1,1, β ±10). Dual synchronizował te zakresy między obrazami 512 i 768 oraz maską wsparcia, z jednym wspólnym przekształceniem afinicznym. Jego gałąź lokalna kodowała okna 288 px i łączyła je przez MIL. Straty porządkowa i pomocnicza DR01 w tym zestawie mają wagę 0.

| Konfiguracja | Funkcja straty | Batch fizyczny / akumulacja | Warmup / horyzont / patience | Selekcja i szczegóły loadera |
|---|---|---|---|---|
| Tiny CE | Nieważona CE | 8 / 4 | 5 / 60 / 8 | Binary BCE, min delta 0. Persistent workers i cuDNN benchmark aktywne |
| Tiny CE F2 | Nieważona CE | 16 / 2 | 5 / 120 / 12 | Binarne F2 przy spec. ≥90%, min delta .001. Persistent workers i cuDNN benchmark aktywne |
| Tiny KD F2 | 0,5 CE + 0,5 KL × T², T=3 | 16 / 2 | 5 / 120 / 12 | Jak Tiny CE F2, dodatkowy checkpoint CE. Zamrożony nauczyciel ConvNeXt-Tiny z epoki 4 |
| Dual | Globalna CE + 0,2 klasyfikacji lokalnej z wagami [1, 3, 2,154, 3, 3] | 8 / 4 | 5 / 120 / 12 | Checkpoint główny F2, dodatkowo CE i Macro F1. Stop według F2 i Macro F1. Persistent workers aktywne, benchmark wyłączony |
| V2 oraz Capacity Matched | Nieważona CE | 16 / 2 | 10 / 120 / 12 | Stop według Macro F1, min delta .001. Dodatkowe checkpointy CE i binarnego F2. Benchmark i persistent workers wyłączone, generator treningu zależny od epoki |

Scheduler w każdej wersji po liniowym warmupie schodził cosinusem do zera w zadanym horyzoncie. Wspólne pola `lens_kernel_sizes` i `lens_expansion_ratio` w konfiguracji generacyjnej są wartościami odziedziczonymi. Efektywne architektury mają wspólne szerokości [64, 128, 288, 512], głębokości [2, 3, 8, 4] i ekspansje [2, 2, 3, 3]. Capacity Matched korzysta z gałęzi 3/7 i doklejania GAP wszystkich etapów oraz dwóch map uwagi S1 i S2. V2 używa gałęzi 3/5/5 z dylatacją 1/1/2, reszty w stemie, SE na końcach S2–S4 oraz fuzji top-down ze wspólną szerokością 96. Duet V2–Capacity Matched kontroluje zapisane ustawienia treningowe. Jednocześnie zmienia kilka elementów architektury, a odmienna liczba tensorów wpływa na kolejność losowania inicjalizacji. Jedyną różnicą wykonania obok architektury jest przerwa i wznowienie Capacity Matched. [Różnice zapisanych konfiguracji](configuration_diff.json)

Capacity Matched ma **nieprzerwaną numerację 1–71**. Pierwsze 44 rekordy CSV oraz konfiguracja źródłowa są identyczne bajtowo z oryginałem. Osobne logi TensorBoard pokrywają 1–44 i 45–71. AdamW przeszedł z 29 260 do 47 215 kroków, po 665 na epokę. LR z ostatniego stanu epoki 44 wynosił 0,00023466648 i dokładnie odpowiada pierwszej wznowionej epoce 45. Stan zawierał wagi, optymalizator, scheduler, RNG CPU/CUDA i stan patience. Pierwotna wersja formatu nie zapisywała RNG loaderów. Trening tego presetu seeduje generator od numeru epoki, a walidacja działa bez augmentacji. Po ep. 59 następnych 12 epok nie poprawiło referencji patience, więc stan z ep. 71 jest końcowy. V2 analogicznie zatrzymał się na 72 po najlepszej epoce 60. Walidacyjne pogorszenie w ep. 45 przy dalszym spadku treningowej CE mieści się w zmienności krzywej. Zapisany stan potwierdza ciągłość, a identyczność z hipotetycznym przebiegiem bez przerwy pozostaje niezmierzona. [Historia wszystkich przebiegów](learning_history.csv) · [Weryfikacja wznowienia](../result_migration/verification.json)

![Krzywe strat, metryk i learning rate. Punkty oznaczają ocenione checkpointy, pionowa linia granicę wznowienia Capacity Matched.](learning.svg)

## Sondy i reprezentacje

Zamrożono modele w trybie `eval` i zapisano embeddingi w lokalnym cache z SHA-256 checkpointu, SHA-256 manifestu i uporządkowanymi identyfikatorami. Każda sonda to regresja logistyczna (C=0,1) z ważeniem zbalansowanym. StandardScaler, PCA oraz ponowne skalowanie składowych dopasowano na treningu. Główny przekrój ma 48 wymiarów, część wejść stemu porównano też w 24 wymiarach. Kluczowe kombinacje sprawdzono kontrolnie w 96 i w wymiarze natywnym. Mapy badano przez GAP i siatkę średnich 2 × 2. `s34_high` łączy GAP S3 i S4 z siatkami S1 i S2. Oprócz pięciu klas są sondy warunkowe DR0/DR1, DR2–DR4 oraz cztery pary sąsiednie w embeddingu, fuzji i S3+S4. W przeciwieństwie do metryk walidacji wyniki `train_fit` mierzą dopasowanie na tych samych obrazach, na których trenowano sondę. [Sondy i wymiary](probes.csv) · [Sondy klasowe i warunkowe](probe_classes.csv) · [Widma](spectra.csv)

| Reprezentacja, Macro AP w PCA48 | Tiny CE F2 77 | Tiny KD 64 | Capacity 59 | V2 39 | V2 51 | V2 60 |
|---|---:|---:|---:|---:|---:|---:|
| Stem przed drugim downsamplingiem, siatka | .229 | .229 | .231 | .235 | .235 | .239 |
| Stem po drugim downsamplingu, siatka | .237 | .239 | .232 | .241 | .239 | .240 |
| GAP S1 | .307 | .334 | .279 | .333 | .334 | .348 |
| GAP S2 | .417 | .451 | .356 | .403 | .400 | .401 |
| GAP S3 | .515 | .545 | .441 | .473 | .459 | .474 |
| GAP S4 | .529 | .554 | .444 | .460 | .450 | .456 |
| GAP S3 + S4 | .526 | .567 | .439 | .484 | .459 | .458 |
| GAP czterech etapów | .534 | .572 | .448 | .486 | .468 | .459 |
| GAP S3 + S4 oraz siatki S1, S2 | .533 | .575 | .446 | .487 | .463 | .458 |
| Fuzja modelu | .539 | .574 | .461 | .539 | .535 | .531 |
| Fuzja V2 + GAP S3, S4 | — | — | — | .535 | .532 | .521 |
| Embedding przed ostatnią warstwą liniową | .546 | .580 | .488 | .560 | .550 | .549 |

**S3/S4 i rozdzielczość.** V2 przewyższa Capacity Matched w S1–S4 na dopasowanych wymiarach, ale Tiny CE F2 oraz KD mają lepsze GAP S3 i S4. Przewaga V2 nad Tiny powstaje głównie w ścieżce fuzji i głowicy. Stem przechodzi 256→128 px, a S1–S4 mają odpowiednio 128², 64², 32² i 16². Diagnostyka siatek nie pokazuje wyraźnej utraty na drugim downsamplingu. Doklejenie wysokorozdzielczych siatek S1/S2 do S3/S4 nie pomogło V2 z ep. 60. Pomiary uzasadniają zachowanie obecnego stride jako kontroli. Dual dowodzi przydatności całego dodatkowego toru z detalem 768, z jego odrębnym poolingiem i nadzorem. Wpływ samej rozdzielczości pozostaje nierozdzielony.

**Projekcje i fuzja.** W ep. 60 Macro AP dla S3 przed i po projekcji wynosi 0,474→0,473, dla S4 0,456→0,453. Oba sparowane przedziały AP obejmują zero, choć QWK sondy S3 spada po projekcji o 0,001–0,015. Ranga entropijna po standaryzacji spada odpowiednio z 9,84 do 4,31 i z 13,53 do 4,86, więc projekcja usuwa część zmienności. Etapy top-down mierzone samym GAP dają 0,448→0,466→0,470, przy czym najwcześniejszy poziom mieszania obniża Macro AP w ep. 60, a kolejne ją odzyskują. GAP końca fuzji daje 0,470, sama uwaga 0,500, ich konkatenacja 0,531, a końcowy embedding 0,549. Bezpośrednie S3+S4 daje 0,458, zaś dołożenie tych cech do istniejącej fuzji 0,521. W PCA96 dołożenie S3/S4 daje mały wzrost AP 0,522→0,532 przy zbliżonych F1 i QWK. W surowym wymiarze przewaga AP maleje do 0,004, a F1 spada. Dodatkowe cechy nie przyniosły spójnej korzyści w kontrolowanych wymiarach. Ranga efektywna fuzji 192 → embedding 192 maleje z 24,37 do 14,53, przy poprawie separacji.

**Bramki i pooling.** W ep. 60 wagi kontekstu na poziomach S1 i S2 miały odpowiednio medianę 1,48 i 0,95. Zakresy od 5. do 95. percentyla to 0,17–1,81 i 0,20–1,57. Średnia przestrzenna zmienność na obraz wyniosła 0,55 i 0,41, znacznie więcej niż zmienność średnich między obrazami 0,12 i 0,07. Mediana RMS ważonego kontekstu podzielonego przez RMS bocznego wejścia to 2,05 na S1 i 1,21 na S2. S1 zwykle wzmacnia kontekst, S2 częściej go osłabia. Efektywny obszar uwagi (1/Σp²) stanowi medianę 1,6% mapy 128², a mediana cosinusa między wektorami uwagi i GAP wynosi 0,39. RMS map S3/S4 spada po projekcji z 3,73/2,62 do 0,93/0,96. Porównanie RMS samo w sobie mierzy skalę, a o zachowaniu separacji informują sondy.

W interwencji na zamrożonym V2 z ep. 60 podmiana obu bramek na 1 daje Macro F1 **0,424**, podmiana na średnią przestrzenną danego obrazu **0,397**, usunięcie tylko kontekstu S2 **0,386**, a usunięcie kontekstu S1 **0,065** wobec **0,563** natywnie. Ujednolicenie mapy attention daje **0,182**. Kierunek efektu powtórzył się w ep. 39 i 51. Zamrożona głowica jest zależna od wyuczonego położenia uwagi i bramek. Wyzerowanie kontekstu S1 odcina też ścieżkę z wcześniej połączonych poziomów. Te interwencje mierzą zależność istniejącego modelu od sygnału, zaś wydajność architektur ponownie wytrenowanych z uproszczoną fuzją pozostaje otwarta. [Aktywacje i rozkłady według klasy](activations.csv) · [Interwencje](interventions.csv) · [Interwencje według klasy](interventions_classes.csv)

![Sondy PCA48 według etapów i checkpointów](probes.svg)

![Rozkłady bramek i uśrednione mapy uwagi V2 w walidacji](gates_attention.svg)

## Błędy klasowe i diagnoza Capacity Matched

| Klasa | N | Capacity 59 AUC / AP | V2 60 AUC / AP | Capacity P / R / F1 | V2 P / R / F1 |
|---|---:|---|---|---|---|
| DR0 | 3381 | .825 / .907 | .897 / .946 | .846 / .947 / .894 | .890 / .969 / .927 |
| DR1 | 320 | .628 / .128 | .758 / .266 | .600 / .019 / .036 | .458 / .222 / .299 |
| DR2 | 730 | .838 / .555 | .897 / .657 | .570 / .511 / .539 | .686 / .601 / .641 |
| DR3 | 118 | .954 / .418 | .964 / .399 | .418 / .390 / .404 | .461 / .347 / .396 |
| DR4 | 77 | .976 / .568 | .980 / .604 | .514 / .468 / .490 | .623 / .494 / .551 |

- **DR0 i DR1.** Capacity Matched poprawnie wykrył 6 z 320 DR1, V2 71. AUC bezpośrednio dla DR0–DR1 wynosi 0,623→0,778, a bezpośrednia sonda PCA48 na embeddingu 0,612→0,771. Tiny KD 64 uzyskał 0,797 w tej samej sondzie. Brak rozdziału w Capacity pojawia się już przed głowicą, a nierównowaga 10:1 pogłębia jego wpływ na decyzje. Zbalansowana sonda Capacity podnosi recall DR1 do 0,350 przy precision 0,106 i AP 0,117. Zmiana nacisku na klasę w samej głowicy daje więc więcej detekcji kosztem fałszywych wskazań.
- **DR2.** V2 poprawił AUC, AP i F1 względem Capacity, ale AP 0,657 jest poniżej Tiny CE F2 0,679 oraz KD 72 0,734. Natywne AUC marginesu DR1–DR2 rośnie z 0,817 do 0,850, a KD 72 ma 0,868. Tu pozostaje rezerwa w reprezentacji obu klas.
- **DR3 i DR4.** Dla DR3 V2 ma wyższe AUC i precision wzgl. Capacity, lecz słabszy AP, recall i F1, a margines 2–3 ma AUC 0,822 wobec 0,828. Wczesny V2 z ep. 39 osiąga dla tej pary 0,845. DR4 poprawia F1 z 0,490 do 0,551, a AUC marginesu 3–4 z 0,825 do 0,870. Duża dysproporcja między AUC i AP DR3/DR4 wynika częściowo z małej liczności i trudnych pomyłek między stopniami o podobnych cechach. [Wszystkie checkpointy per klasa](classes.csv) · [Cztery pary sąsiednie](adjacent.csv)
- **Rozbieżności dla tych samych zdjęć.** Dla Capacity 59 i V2 60 liczności „tylko Capacity poprawny” / „tylko V2 poprawny” w kolejności DR0–DR4 wynoszą 67/141, 2/67, 77/143, 17/12 i 11/13. Dla porównania z Tiny CE F2 liczności to 69/35, 15/32, 64/77, 18/12 i 5/12. Poprawa V2 jest więc rozłożona nierówno między klasy. Szczegółowe przypadki z etykietą, obiema predykcjami i jakością obrazu zapisano lokalnie w `runs/lensnet-generations/disagreement_cases.csv`. [Agregacja rozbieżności](disagreement.csv)
- **Jakość obrazu.** Błąd V2 przy (p_mathrm{reject}<0,1) wynosi 14,9% w 3931 przypadkach, a przy (p_mathrm{reject}≥0,5) 31,3% w 163 przypadkach. W Capacity wartości wynoszą 19,6% i 37,4%. Na przykład DR0 i DR2 występują w tych koszykach z różnym udziałem. W CSV są liczności i błędy wewnątrz każdej klasy, również błędy o co najmniej dwa stopnie. W części z EyeQ błąd V2 wynosi 13,5% dla Good i 19,7% dla Usable. EyeQ jest dostępne dla 1531 obrazów, a (p_mathrm{reject}) to wynik modelu jakości. Obie zależności opisują zachowanie w zachowanej kohorcie. [Jakość i błędy według klasy](quality.csv)

**Capacity Matched słabiej dopasowywał dane już w treningu.** W zbliżonych epokach 59–60 treningowa CE z augmentacją wynosi 0,485 w Capacity i 0,354 w V2. W trybie inferencji na treningu natywna CE wynosi 0,423 vs 0,307. Na walidacji jest to 0,622 vs 0,526. Zbalansowana sonda embeddingu PCA48 ma Macro AP train→val 0,724→0,488 w Capacity i 0,802→0,549 w V2. Capacity zachowuje większą efektywną rangę w finale, ale osiąga słabszą separację już w S1–S4. Odzysk z fuzji Capacity jest realny, z 0,439 dla GAP S3+S4 do 0,461 dla fuzji i 0,488 w embeddingu. Zamiana głowicy na nieważoną sondę PCA48 daje ok. 0,489 Macro F1 przy AP 0,513, praktycznie takim samym jak natywne 0,515. CE, AUC i dane treningowe wskazują na słabsze uczenie użytecznych cech w tej konfiguracji. Sondy i przebieg z jednym seedem nie pozwalają przypisać przyczyny do konkretnego bloku, do harmonogramu dla szerokiego V1 ani do ich interakcji. Hipotezę o samym błędzie wznowienia osłabia to, że rozjazd powstał przed ep. 44 i przetrwał wszystkie punkty selekcji. [Porównanie treningu i walidacji](native_train_val.csv)

V2 sam również generalizuje gorzej z dalszym treningiem. Między ep. 39 i 60 treningowy AP rośnie z 0,674 do 0,810, a walidacyjny spada z 0,590 do 0,574, choć Macro F1 rośnie. Tiny KD ma korzystniejszy przekrój train→val AP 0,718→0,629 w ep. 64. Ważenie nieważonej/zbalansowanej sondy i zmiany w argmax pokazują, że sama reguła decyzyjna jest częścią wyniku Macro F1. Priorytetem kolejnego treningu jest wzrost walidacyjnej separacji mierzonej AP, AUC oraz sąsiednimi parami.

![Macierze pomyłek. Kolor to udział w klasie rzeczywistej, etykiety liczbowe to liczby obrazów.](confusion.svg)

![ROC i precision–recall dla każdej z pięciu klas](roc_pr.svg)

[Wykres AUC, AP i F1 według klasy](classes.svg)

## Następne eksperymenty według wartości badawczej

1. **V2 z distillation na identycznym backbone’ie.** Hipoteza wynika z przewagi małego Tiny KD w S3, S4 i AP DR1/DR2 oraz mniejszej luki train–val. Porównać V2 CE z V2 CE+KL (ten sam nauczyciel, T=3, waga 0,5). Utrzymać top-down, rozdzielczość, scheduler, augmentację i wybór według Macro F1 w obu ramionach. Raportować Macro AP i AP DR1–DR4, QWK, sąsiednie marginesy i sondy S3/S4 dla wcześniej ustalonych epok 39 i 60. To test hipotezy o nadzorze i generalizacji bez zmiany pojemności. Powtórzyć oba ramiona na tych samych seedach.
2. **Ablacja bloku wieloskalowego przy tej samej fuzji.** Kontrola to V2 z gałęziami 3/5/5 i dylatacją 1/1/2. Wariant zmienia wyłącznie rozbicie przestrzenne na dwie gałęzie 3/7, zachowując SE, stem, szerokości, głębokości i fuzję. Hipoteza zakłada, że przynajmniej część poprawy V2 powstaje przed projekcjami. Odczyty GAP i 2×2 w S2–S4 po wspólnym warmupie i do końca pozwolą ocenić, czy warto dalej rozwijać blok wieloskalowy. 
3. **Zmniejszenie pojemności późnych etapów przy zachowaniu fuzji.** Kontrola to pełne V2. Wariant zmienia jedynie szerokości S3/S4 z 288/512 na 192/384, pozostawiając ich głębokości, geometrię map i projekcje 96. Hipoteza zakłada zachowanie jakości fuzji przy niższym koszcie, ponieważ szerokie etapy stanowią ok. 90% parametrów, a ich GAP jest słabszy od małego Tiny. Jeśli wąski model straci głównie na DR3/DR4 lub QWK, większa pojemność będzie miała mierzalne uzasadnienie właśnie tam. Dane z sond nie uzasadniają teraz poszerzania fuzji ani globalnego zwiększania rozdzielczości.

Sondy i interwencje można odtworzyć poleceniami poniżej. Konsola treningu oraz cache sond to niezależne ścieżki.

```powershell
python -B scripts/audit_lens_generations.py
python -B scripts/audit_lens_generations.py v2_39 v2_51 v2_60 --interventions
python -B scripts/report_lens_generations.py --probe --report --bootstrap
```
