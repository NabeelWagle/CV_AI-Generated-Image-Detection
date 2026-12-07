# Matched E7-D robustness comparison

Both checkpoints use the same ordered 99,879 test images, frozen CLIP encoder, perturbation parameters and fixed threshold 0.5 (>=). Features are recomputed after perturbation. Conditions are JPEG quality 65/subsampling 2; 112×112 bicubic reduction and restoration; Pillow Gaussian blur radius 3; and Clean. Resolution uses explicit Clean fallback for 176 images per model (approximately 0.18%); no image is removed. Both runs report zero processing failures. Metrics include fallback images, so resolution means a mixture of actual resizing and documented fallback.

| Condition | Unaugmented Accuracy | Augmented Accuracy | Difference (percentage points) |
|---|---:|---:|---:|
| Clean | 86.69% | 75.01% | -11.68 |
| JPEG | 50.30% | 70.33% | +20.03 |
| Resolution | 55.80% | 72.75% | +16.95 |
| Blur | 57.12% | 73.32% | +16.20 |

Augmented E7-D has higher absolute Accuracy on all three tested perturbations, with a substantial clean-image cost. The result supports a robustness/clean-performance trade-off for these particular checkpoints and perturbations. Smaller accuracy_drop alone is not sufficient evidence because the models start at different clean baselines. No statistical significance is claimed.

summary.json contains macro8 Accuracy, Precision, Recall, F1, AUROC and AP for both models. metrics_by_source.csv contains recomputed source metrics, confusion counts, failures and fallback counts. Positive labels are AI-generated (1); real is 0. AUROC/AP use continuous scores. accuracy_drop is matched clean Accuracy minus perturbed Accuracy. The original E0+Aug scores generated alongside this run are excluded from this E7-D comparison and remain available in the external archive.
