# Pytania prowadzącego

**Co faktycznie wniósł SupCon?** Średnia różnica any-DR AUC wyniosła +0,00766 z przedziałem [0,00180; 0,01388] w badaniu eksploracyjnym. DR1 F1 wzrósł przy zamrożonych progach. Zysk wynikał z większej czułości przy niższej precyzji i swoistości. Dla rankingu DR0/DR1 przedział różnicy zawiera zero.

**Czy porównano ten sam budżet?** Tak. Trzy pary miały ten sam zakres parametrów, rozdzielczość, ImageNet, batch i harmonogram 3400 aktualizacji. Kontrola CE zachowała projekcję. Oddzielny bezpośredni klasyfikator zmienia głowicę oraz pooling.

**Dlaczego dwa modele mają różne parametry?** To dwa odczyty tego samego szkieletu B0. A zachowuje 788 224 parametry projekcji i głowicę neuronową. B ją usuwa i dodaje małe sondy na 1280D, ze średnią fit i kalibracją zapisaną w eksporcie.

**Dlaczego mała poprawa AUC może współistnieć ze wzrostem F1?** AUC integruje ranking po progach. F1 zależy od jednego progu i kompromisu precyzja–czułość. Próg ustalono na oddzielnej kalibracji.

**Skąd wiadomo, że wynik 0,8590 jest prawdziwy?** Wczytano model wskazany przez hash, odczytano oryginalne JPEG-i, niezależnie wyliczono metrykę scikit-learn i porównano wyniki każdego oka. Maksymalna różnica prawdopodobieństw wyniosła 1,86 × 10⁻⁸. AUC pozostało takie samo.

**Czy 0,8653 to wynik z tego samego etapu?** Po zaokrągleniu tak wyglądały dwie wartości selekcyjne, po 1800 i 3400 aktualizacjach. To różne pliki. Ewaluację wykonano na modelu 3400.

**Czy skan duplikatów wyklucza przeciek?** Potwierdzono brak duplikatów w 1797 parach z przesiewu i rozłączność ról według pacjenta. Skan może pominąć mocno przekształcone kopie i ponowne zdjęcia. Permutacja etykiet to dodatkowa kontrola implementacji metryk.

**Czy 0,9252 zespołu jest lepsze od 0,8616?** Przytoczone wartości są z dwóch protokołów. Pierwszy dotyczy oczyszczonej kohorty 4608 oczu, drugi rezerwy V11. Do wnioskowania porównawczego potrzebna jest wspólna lista nieużywanych wcześniej pacjentów oraz zidentyfikowane checkpointy.

**Dlaczego wybrać B?** B ma mniej wag i lepsze any-DR AUC i AP w odtworzeniu. A ma lepsze wczesne AUC, F1 i QWK. Wybór zależy od celu. W V11 silniejszym czynnikiem niż sam SupCon była inicjalizacja ImageNet.

**Czy model jest gotowy do zastosowania klinicznego?** Praca dotyczy wewnętrznego badania EyePACS. Zewnętrzna walidacja, reprezentatywna kalibracja i ustalenie punktu pracy pod cel kliniczny pozostają otwarte.
