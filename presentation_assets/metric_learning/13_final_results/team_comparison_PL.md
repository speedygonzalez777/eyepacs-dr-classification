# Porównanie wyników z zachowaniem kohort

## Zgłoszone wyniki zespołu · niezależnie niezweryfikowane

Kohorta oczyszczona zespołu liczyła 4608 oczu. W każdej parze podano **CLAHE włączone / wyłączone**. AUC na walidacji i AUC w ocenie zespołu pochodzą z oddzielnych kolumn arkusza. PR-AUC zachowuje definicję raportowaną przez zespół.

| Model | Parametry | AUC walidacja | AUC ocena | PR-AUC ocena | Macro F1 ocena |
| --- | ---: | --- | --- | --- | --- |
| ConvNeXt-Tiny | 27 823 973 | 0,9230 / 0,9261 | 0,9220 / 0,9252 | 0,8865 / 0,8888 | 0,5889 / 0,5831 |
| ConvNeXtV2-Pico | 8 555 845 | 0,9161 / 0,9089 | 0,9234 / 0,9221 | 0,8879 / 0,8849 | 0,6188 / 0,6011 |
| ConvNeXtV2-Atto | 3 389 005 | 0,8986 / 0,9008 | 0,9018 / 0,9030 | 0,8603 / 0,8640 | 0,5850 / 0,5829 |
| MobileViT-S | 4 940 837 | 0,9022 / 0,9051 | 0,9151 / 0,9143 | 0,8760 / 0,8739 | 0,5875 / 0,5843 |
| MobileNetV3-Large | 4 208 437 | 0,8748 / 0,8792 | 0,8653 / 0,8778 | 0,8060 / 0,8200 | 0,5355 / 0,5352 |
| EfficientNetV2-B3 | 12 829 091 | 0,8655 / 0,8806 | 0,8684 / 0,8755 | 0,8173 / 0,8277 | 0,5469 / 0,5331 |

## Zweryfikowane wyniki projektu · odrębne protokoły

| Model | Parametry | Kohorta | Any-DR AUC | AP | DR0/DR1 AUC | Macro F1 |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Metric Learning A | 4 797 057 | Rezerwa V11, 4400 oczu | 0,8590 | 0,7939 | 0,6753 | 0,5103 |
| Metric Learning B | 4 015 234 | Rezerwa V11, 4400 oczu | 0,8616 | 0,8097 | 0,6607 | 0,4918 |
| V9 · destylacja logitów | 2 357 733 | V9, 3258 oczu, wczesny panel 2974 | 0,5206 | 0,1938 | 0,5477 | 0,1816 |
| V9 · student global + local | 2 410 534 | V9, 3258 oczu, wczesny panel 2974 | 0,5206 | 0,1938 | 0,5387 | 0,1816 |

Brak checkpointów i manifestów przypisanych do przebiegów zespołu uniemożliwia ocenę na tych samych pacjentach. [Źródło zespołu](https://docs.google.com/spreadsheets/d/17SNz936YBwlWlh84D0h0Cdhx0x2-OPI9hJOXn8T77Bc/edit#gid=1701) · [Dane tabeli](../../../metric_learning/results/team_comparison.csv)
