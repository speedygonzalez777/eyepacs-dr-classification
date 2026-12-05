# EyeQ quality labels

The `eyeq_quality` column of `manifests/clean_dataset/manifest.csv` (Good / Usable / Reject) comes
from `Label_EyeQ_train.csv`: manual image quality grades for 12,543 images of the
Kaggle EyePACS **train** set. Both original EyeQ annotation files are versioned in this directory. The clean-dataset contribution originated on the `users/rmichal/data-cleaning` branch.

- Source: https://github.com/HzFu/EyeQ, file `data/Label_EyeQ_train.csv`,
  commit `1dcfabb08cd31045de1a4a3ee82e48f6833697aa`.
- SHA-256: `34f39f8923f62a13fcaeccef7e5da7ec607b45805e7736042fa274b2731b9480`
- License: CC BY-NC-SA 4.0 (non-commercial use only).

Citation:

> H. Fu, B. Wang, J. Shen, S. Cui, Y. Xu, J. Liu, L. Shao,
> "Evaluation of Retinal Image Quality Assessment Networks in Different Color-spaces", MICCAI 2019.
> https://arxiv.org/abs/1907.05345
