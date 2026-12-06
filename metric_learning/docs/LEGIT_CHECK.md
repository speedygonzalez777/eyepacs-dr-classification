# Independent verification

Independent scikit-learn scoring reproduced AUC from the stored predictions. Original-JPEG inference reproduced the neural AUC 0.8589821485549655 and descriptor-probe AUC 0.8616002055438741 with zero metric difference. No eye IDs or labels mismatched. Maximum neural probability difference was 1.86 × 10⁻⁸ and grade and threshold decisions agreed on every eye. The 1,800- and 3,400-update selection results both round to 0.8653. The checkpoint hashes differ and the evaluated model is the 3,400-update artifact.

The V11 roles were patient-disjoint. The independent duplicate screen checked 1,797 candidates, with zero exact or confirmed near matches. The 64-bit DCT and structural screen can miss substantially altered images and repeated acquisitions. Among 500 label permutations, mean AUC was 0.4994. Permutations test the metric implementation and complement the membership, provenance and normalization checks.

The separate release smoke test compared the two exported readouts to archived serving on eight fitting JPEGs. Pixel and field-mask preprocessing, probabilities, scores, grades and threshold decisions matched exactly. [Replay parity](../results/reproduction_parity.csv) · [Deployment parity](../results/deployment_parity.json) · [Audit table](../results/leakage_audit.csv)
