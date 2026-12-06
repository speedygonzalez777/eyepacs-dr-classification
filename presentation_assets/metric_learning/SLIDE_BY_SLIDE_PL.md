# Slajdy · tekst do skopiowania

| Slajd | Treść na slajd | Dokładny plik |
| --- | --- | --- |
| 1 · Retinopatia jako problem reprezentacji | Pięć klas DR0–DR4. Badamy ranking dowolnej DR oraz trudną granicę DR0/DR1. Cel to zwarty model i wiarygodna ocena. | [Rozdzielenie danych](03_dataset/patient_split.png) |
| 2 · Od rekonstrukcji do transferu | Autoenkoder i inpainting dały ranking bliski losowemu. Restauracja i własny enkoder poprawiły cechy. MIL, segmentacja, destylacja i późny transfer badały różne ograniczenia. | [Historia](12_experiment_history/development_history.png) |
| 3 · Własny enkoder | Pięć bloków. Top-1% i średnia z bloków 3 i 5 dają 768D. W V11 dodano 128D z bloku 2. | [Własny enkoder](01_architecture/custom_encoder.png) |
| 4 · EfficientNet-B0 | 512² RGB → 1280 × 16 × 16 → deskryptor 1280D. Inicjalizacja ImageNet i pooling ograniczony do pola dna oka. | [Pełna architektura](01_architecture/efficientnet_b0.png) · [MBConv](01_architecture/mbconv.png) |
| 5 · CE i SupCon | `L = CE + 0,15 × SupCon`. CE rozpoznaje klasę. SupCon strukturyzuje odległości wektorów 256D. Pozytywy to obrazy tej samej klasy. | [Ścieżki strat](02_training_pipeline/training_losses.png) |
| 6 · Dwa warianty wdrożenia | A wykorzystuje projekcję i klasyfikator neuronowy. B zachowuje deskryptor i wykorzystuje dwie sondy liniowe. W obu wariantach szkielet jest ten sam. | [A](01_architecture/inference_neural.png) · [B](01_architecture/inference_descriptor.png) · [Przycinanie](02_training_pipeline/deployment_pruning.png) |
| 7 · Jak ocenialiśmy | Role rozłączne według pacjenta. `s_any = 1 − p(DR0)`. DR0/DR1 ma odrębny wynik warunkowy. Zamrożona kalibracja i progi. | [Kohorty](03_dataset/patient_split.png) · [Krzywe selekcji](04_learning_curves/selection_curves.png) |
| 8 · Legit check | 4400 oczu, 2200 pacjentów, 346 DR1. Replay JPEG, zero rozbieżnych ID i etykiet. 1797 sprawdzonych par, 0 potwierdzonych duplikatów. | [Diagram kontroli](11_validation/legit_check.png) |
| 9 · Ranking i progi | AUC dowolnej DR 0,8590 i 0,8616. Wczesne DR pozostaje trudne. PR ujawnia użyteczność w warunkach rzadkiej klasy dodatniej. | [ROC](05_roc_curves/roc_locked.png) · [PR](06_precision_recall/pr_locked.png) |
| 10 · Pięć klas i reprezentacja | Macierze pomyłek i metryki klas pokazują rozkład błędów. PCA i t-SNE to wizualizacje opisowe. Projekcja oraz deskryptor mają różne własności sąsiedztwa. | [Macierze](07_confusion_matrices/confusion_locked.png) · [Per grade](07_confusion_matrices/per_grade_metrics.png) · [PCA/t-SNE](08_embeddings/pca_tsne_aggregate.png) |
| 11 · Kontrolowana ablacja | Any-DR AUC +0,00766 [0,00180; 0,01388]. DR1 F1 +0,04003 [0,01189; 0,06781]. Wczesna czułość rośnie kosztem precyzji i swoistości. | [Trzy ziarna](09_ablation_study/matched_seeds.png) · [Przedziały](09_ablation_study/paired_intervals.png) |
| 12 · Koszt i wynik końcowy | A ma 4,797 mln parametrów, B ma 4,015 mln. Oba wykorzystują około 2,01 GMAC na oko. Mediany GPU około 4,63 ms na tej karcie. JPEG dominuje w koszcie end-to-end. | [Parametry i GMAC](10_efficiency/deployment_cost.png) · [Czasy](10_efficiency/latency.png) · [Metryki](13_final_results/final_readouts.png) |
| 13 · Porównanie z zespołem | Wyniki zespołu dotyczą oczyszczonego zbioru 4608 oczu. Wyniki destylacji V9 dotyczą innych kohort wewnętrznych. Różnice kohort ograniczają porównanie. | [Tabela zespołu i V9](13_final_results/team_comparison_PL.md) |
| 14 · Wniosek naukowy | Odtworzyliśmy wyniki, a dominujący zaobserwowany wpływ miała inicjalizacja ImageNet. SupCon dał niewielki wzrost any-DR i zmianę punktu pracy DR1. Potrzebna jest niezależna kohorta. | [Podsumowanie dowodów](14_conclusions/conclusions.png) |

Wersja wektorowa każdego wykresu ma tę samą nazwę z rozszerzeniem `.svg`.
