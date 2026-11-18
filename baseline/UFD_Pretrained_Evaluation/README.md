
# UFD Baseline Test

## Model
Frozen CLIP ViT-L/14 with the official UFD ProGAN-trained classification head (`fc_weights.pth`). Preprocessing: CenterCrop(224) and CLIP normalization.

## Calibration
Use 2,500 real and 2,500 fake images held out from SD V1.4 training data. Select the threshold that maximizes calibration accuracy: **0.018**. Apply this fixed threshold to all eight test subsets; test labels are not used to select it.

## Results
#### Table 1. Real and fake accuracy (%) before and after calibration

| Generator        | Real@0.5 | Fake@0.5 | Real@0.018 | Fake@0.018 |
| ---------------- | -------- | -------- | ---------- | ---------- |
| BigGAN           | 97.42    | 82.95    | 80.48      | 98.48      |
| VQDM             | 97.45    | 73.40    | 80.95      | 95.45      |
| Wukong           | 97.90    | 44.22    | 80.90      | 85.73      |
| SD V1.4          | 97.35    | 30.15    | 81.57      | 77.47      |
| SD V1.5          | 97.68    | 29.46    | 81.06      | 76.79      |
| ADM              | 97.67    | 36.22    | 81.23      | 76.13      |
| GLIDE            | 97.67    | 27.40    | 80.48      | 72.75      |
| Midjourney       | 97.48    | 15.00    | 81.33      | 54.97      |
| **Mean (all 8)** | 97.58    | 42.35    | 81.00      | 79.72      |

#### Table 2: Accuracy (%) under different thresholds

| Generator                   | AP    | Acc@0.5 | Acc@0.018 | Acc@oracle |
| --------------------------- | ----- | ------- | --------- | ---------- |
| BigGAN                      | 98.21 | 90.18   | 89.48     | 93.08      |
| VQDM                        | 96.65 | 85.42   | 88.20     | 90.15      |
| Wukong                      | 91.34 | 71.06   | 83.32     | 83.52      |
| SD V1.4                     | 86.56 | 63.75   | 79.52     | 80.22      |
| SD V1.5                     | 86.19 | 63.57   | 78.92     | 79.46      |
| ADM                         | 87.13 | 66.94   | 78.68     | 78.78      |
| GLIDE                       | 84.26 | 62.53   | 76.62     | 77.34      |
| Midjourney                  | 74.61 | 56.24   | 68.15     | 69.12      |
| **Mean (all 8)**            | 88.12 | 69.96   | 80.36     | 81.46      |
| **Mean (7, excl. SD V1.4)** | 88.34 | 70.85   | 80.48     | 81.64      |

Calibration improves mean accuracy from 69.96% to 80.36%, with a small decrease for BigGAN. These are historical results on the original test sets.

Reproduction flow: `run_scores.sh` → `validate.py` → saved scores → `calib_analysis.py`. Per-test-set oracle thresholds are excluded from the reported results.
