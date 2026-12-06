# Metric learning

A descriptor describes one retinal image in 1280 dimensions. The projection maps this to a unit vector `z` in 256 dimensions. In the 20-eye grade-balanced update, the other eyes with the same grade are the positive set `P(i)`. SupCon averages `−log[exp(zᵢ·zₚ/τ) / Σₐ≠ᵢ exp(zᵢ·zₐ/τ)]` over the positive set for each eligible anchor and then over anchors. `τ = 0.1`. Cross-entropy is `−log p(y)` and supervises the five-grade classifier. The combined loss is `CE + 0.15 × SupCon`.

Both primary ablation arms keep the projection, classifier, optimizer, image preprocessing, augmentation, patient-aware batch schedule, BF16 and fixed update budget. The CE-only arm sets the projection contrastive contribution to zero. A separate conventional CE classifier with global average pooling and dropout provides a practical baseline. It changes the head and pooling and is outside the controlled loss contrast.

The descriptor probe fits separate linear classifiers on centered fitting-only embeddings. The 21-NN diagnostics center with fitting-only means and weight cosine neighbors by softmax temperature 0.05. Original kNN results are ranking diagnostics. [Ablation](ABLATION_STUDY.md) · [Readout table](../results/locked_seed_summary.csv)
