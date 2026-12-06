# Architecture and deployment

Images are decoded as RGB, cropped to the bounding box of luminance above 10 with a two-percent margin, and resized to 512 × 512 with OpenCV `INTER_AREA`. A connected-component field mask keeps the largest component with RGB maximum above 5.1 and fills its holes. The model rescales to [0,1] and uses the ImageNet channel means (0.485, 0.456, 0.406) and standard deviations (0.229, 0.224, 0.225).

EfficientNet-B0 uses stem convolution, mobile inverted bottlenecks and a 1,280-channel head. The last tensor is 1280 × 16 × 16 for 512-pixel input. The field mask is average-pooled to that grid and thresholded at 0.5. Masked mean pooling gives the 1280D descriptor. An empty pooled mask falls back to the full spatial grid.

Model A uses 1280→512 linear, LayerNorm, GELU, 512→256 linear, L2 normalization and 256→5 classification. The grade logits are multiplied by eight. Its early score uses the grade-1 minus grade-0 logit before its separate calibration. The projection is retained for this serving path. Model B removes the original projection and classifier. It subtracts the fitting mean, normalizes the centered vector, and uses one 1280→5 grade probe and one 1280→1 conditional probe. Each export retains its actual fitted calibrators and thresholds. Optimizer and RNG state, training rosters and loss computation are outside both exports.

The original custom encoder has five two-convolution blocks at widths 32, 64, 128, 256 and 256. GroupNorm and ReLU accompany the convolutions. Pooling blocks 3 and 5 produced 768D and adding block 2 produced 896D in V11.

[B0 and MBConv diagrams](../../presentation_assets/metric_learning/01_architecture) · [Training and pruning diagrams](../../presentation_assets/metric_learning/02_training_pipeline)
