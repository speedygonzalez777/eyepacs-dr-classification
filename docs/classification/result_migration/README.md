# Migracja wyników klasyfikacji

Przeniesiono **268 plików z 30 katalogów**, w tym 88 checkpointów. Dla każdego checkpointu zgadza się SHA-256 przed i po przeniesieniu. Każdy zapisany stan modelu załadowano z `strict=True` i sprawdzono inferencję na syntetycznym wejściu. Dla DINOv3 sprawdzono zapisaną głowicę na embeddingu wejściowym, ponieważ sam checkpoint zawiera wyłącznie parametry głowicy. Sprawdzono także działanie wybranej hierarchii wielozadaniowej z oryginalnym globalnym checkpointem KD. [Mapowanie ścieżek](../../../results/classification/path_migrations.json) · [SHA-256](sha256.csv) · [Weryfikacja checkpointów i stanu](verification.json)

## Podział wyników

```text
results/classification/
  from_scratch/<model>/<eksperyment>/<run_id>/
  transfer_learning/<model>/<eksperyment>/<run_id>/
  knowledge_distillation/<model>/<eksperyment>/<run_id>/
  fine_tuning/<model>/<eksperyment>/<run_id>/
  hierarchy/<model>/<eksperyment>/<run_id>/
```

| Kategoria | Kryterium | Przykłady |
|---|---|---|
| `from_scratch` | Losowa inicjalizacja bez nauczyciela ani routingu | Tiny CE, Dual-Tiny, V2, V1 Capacity Matched, samodzielny Detail |
| `transfer_learning` | Wagi spoza zadania EyePACS, niezależnie od zakresu odmrażania backbone’u | Inicjalizacja ImageNet, zamrożony DINOv3 z głowicą liniową |
| `knowledge_distillation` | Cel treningowy studenta obejmuje aktywnego nauczyciela | Tiny KD, Tiny KD z ordinal loss |
| `fine_tuning` | Wznawiamy uczenie parametrów z checkpointu EyePACS w nowym eksperymencie | Detail 768 i Detail 1024 |
| `hierarchy` | Trening lub złożenie systemu routingu z osobnych gałęzi | DR01 Specialist, Multitask 1024, paczki fuzji i hierarchii, Lens-HEM OOF |

Przy metodach łączonych pierwszeństwo ma hierarchia, potem KD, dostrajanie checkpointu EyePACS, transfer zewnętrzny i losowa inicjalizacja. Nowe runy zapisują kategorię, inicjalizację i techniki w metadanych. Dla przeniesionych runów opis jest zapisany osobno, ponieważ konfiguracja historyczna może być porównywana bajtowo ze stanem w checkpointcie. Siedem płaskich archiwów ImageNet i dawny run DINOv3 otrzymały identyfikator `legacy` w obrębie osobnych eksperymentów. Diagnostyka, lokalne próby infrastruktury i niezrealizowany plan OOF 5-fold zachowują dotychczasowe katalogi. [Klasyfikacja przeniesionych runów](methods.json)

## Zależności i wznowienie

- Przed migracją sprawdzono lokalne procesy Pythona i WSL, wpisy GPU w `nvidia-smi`, dostępność blokady kolejki i końcowy status kolejki. Procesy Pythona należały do sond zamrożonych reprezentacji. W katalogach źródłowych nie było aktywnych zapisów treningowych ani tymczasowych checkpointów.
- Sprawdzono zależności Tiny KD → nauczyciel ConvNeXt, DR01 Specialist → Tiny KD z epoki 72, Detail 768 → Dual z epoki 56, Detail 1024 → Detail 768 oraz Multitask → Detail 1024 i Tiny KD. Zaktualizowano odwołania w loaderach, skryptach hierarchii i raportach. Historyczne metadane pozostały z pierwotną proweniencją. Funkcja `resolve_result_path` obsługuje stare aliasy w CLI oraz loaderach zależnych checkpointów. Linki plikowe spoza repozytorium trzeba kierować na ścieżki z mapowania.
- Run Capacity Matched w `from_scratch` zawiera całą historię 1–71 oraz stan końcowy. Jego oryginalny stan po epoce 44, historia i checkpointy są w `segments/original`. Stara ścieżka artefaktu wskazuje na migawkę, a `--resume` przez tę ścieżkę używa kompletnego runu. Dawne `runs/resume` prowadzi bezpośrednio do kompletnego runu.
- Sprawdzono przywrócenie modelu, AdamW i schedulera ze stanów 44, 71 i 72. CLI `--resume` na odizolowanych kopiach V2 i Capacity Matched rozpoznało zakończenie przez early stopping i wróciło bez następnej epoki. Test regresyjny sprawdził zgodność trajektorii i odtworzenie plików po przerwanym zapisie na danych syntetycznych. Starsze runy posiadające tylko najlepsze checkpointy i eksporty inferencyjne nie mają pełnego stanu wymaganego przez `--resume`.
- Standardowe `--evaluate-validation --use-best-macro-f1` na kopiach obu runów odtworzyło zarchiwizowane wyniki na 4626 obrazach. V2 z ep. 60 uzyskał Macro F1 0,56296049 i QWK 0,77539594, a Capacity Matched z ep. 59 odpowiednio 0,47373389 i 0,67682693. Próba zapisała wyniki w katalogach tymczasowych.
- Oba wzorce konsoli i licznik fizycznych batchy sprawdzają testy regresyjne. Dodatkowe wyniki, w tym diagnostyka hierarchii, pozostają w CSV. Opublikowane stany i wagi zachowały zgodność SHA-256.

```powershell
python -B scripts/verify_classification_migration.py
python -B -m pytest tests/classification/test_result_paths.py tests/classification/test_training_progress.py tests/classification/test_lens_net_v2.py -q
```
