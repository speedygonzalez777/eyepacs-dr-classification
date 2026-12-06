# ZPB · metryczne uczenie reprezentacji dna oka

**Teza.** Zweryfikowany EfficientNet-B0 osiągnął ROC-AUC 0,8590 dla dowolnej retinopatii. Sonda liniowa na tym samym szkielecie uzyskała 0,8616. Odtworzyliśmy oba wyniki z oryginalnych JPEG-ów na 4 400 oczach, od 2 200 pacjentów, w tym 346 oczach DR1.

| Wariant | Parametry | Any-DR AUC / AP / F1 | DR0/DR1 AUC / AP / F1 | Macro F1 / weighted F1 / QWK |
| --- | ---: | --- | --- | --- |
| A · CE + SupCon, głowica neuronowa | 4 797 057 | 0,8590 / 0,7939 / 0,6996 | 0,6753 / 0,2522 / 0,3249 | 0,5103 / 0,7671 / 0,7037 |
| B · sonda liniowa 1280D | 4 015 234 | 0,8616 / 0,8097 / 0,7156 | 0,6607 / 0,2792 / 0,3154 | 0,4918 / 0,7718 / 0,6811 |

**Co wniósł SupCon.** W trzech dopasowanych parach średnia any-DR AUC wzrosła z 0,8481 do 0,8558. Różnica +0,00766 miała 95% przedział bootstrap pacjentów od +0,00180 do +0,01388. DR1 F1 wzrósł z 0,2708 do 0,3109, różnica +0,04003 [0,01189; 0,06781]. W tym punkcie pracy czułość wzrosła, a precyzja i swoistość spadły. Przedziały zmian w AUC DR0/DR1 i macro F1 obejmują zero.

Największy zaobserwowany efekt dała inicjalizacja ImageNet. Przy tej samej architekturze i budżecie wzrost any-DR AUC względem losowej inicjalizacji wyniósł +0,3411. Wyniki ablacji są eksploracyjne, warunkowe względem trzech dopasowanych par wytrenowanych modeli i oceniane na wcześniej obserwowanej rezerwie.

**Co można obronić.** Odtworzenie metryk V11 jest zweryfikowane. Wyniki zespołu dotyczą innej kohorty, a brak konfiguracji i manifestów związanych z przebiegami uniemożliwia porównanie na tych samych pacjentach. Końcowy zbiór testowy pozostał zamknięty. Brakuje niezależnej walidacji klinicznej.

[Plan slajdów](SLIDE_BY_SLIDE_PL.md) · [Notatki](SPEAKER_NOTES_PL.md) · [Pytania i odpowiedzi](QUESTIONS_AND_ANSWERS_PL.md) · [Indeks materiałów](ASSET_INDEX.md)
