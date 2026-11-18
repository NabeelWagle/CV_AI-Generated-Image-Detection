# E6: Expanded class cache

## Method

- **Main branch.** Reuse the original frozen E0 classifier logit from the E5 per-image test records.
- **Cache construction.** Keep the 16 training features per class from E5 and add 112 per class without replacement at seed 42. The resulting cache has 128 Real and 128 AI features.
- **Cache scoring.** Query the cache with L2-normalized CLIP features. For each class, average the cosine kernel weights using beta 5.5 and multiply by 16 to match the support scale of E5.
- **Fusion.** Compute the AI score as `sigmoid(z + (3/7) × (u_ai − u_real))`.
- **Threshold selection.** Use 0.5 for the primary evaluation. Choose the second cutoff (0.45940090) by maximizing accuracy on the independent SD v1.4 calibration split. Both cutoffs act on the same model scores.

## Results

### Default threshold (0.5)

| Source | Accuracy | Precision | Recall | F1 | AUROC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Midjourney | 0.8309 | 0.9559 | 0.6942 | 0.8043 | 0.9505 | 0.9507 |
| SD_v1.4 | 0.9787 | 0.9744 | 0.9833 | 0.9788 | 0.9978 | 0.9977 |
| SD_v1.5 | 0.9759 | 0.9681 | 0.9842 | 0.9761 | 0.9969 | 0.9966 |
| ADM | 0.5564 | 0.8146 | 0.1472 | 0.2493 | 0.7167 | 0.7016 |
| GLIDE | 0.8424 | 0.9527 | 0.7210 | 0.8208 | 0.9537 | 0.9542 |
| Wukong | 0.9156 | 0.9644 | 0.8632 | 0.9110 | 0.9806 | 0.9806 |
| VQDM | 0.6541 | 0.9183 | 0.3390 | 0.4952 | 0.8586 | 0.8539 |
| BigGAN | 0.5695 | 0.8437 | 0.1718 | 0.2855 | 0.7837 | 0.7567 |

### Calibrated threshold (0.459401)

| Source | Accuracy | Precision | Recall | F1 | AUROC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Midjourney | 0.8356 | 0.9522 | 0.7070 | 0.8115 | 0.9505 | 0.9507 |
| SD_v1.4 | 0.9782 | 0.9717 | 0.9852 | 0.9784 | 0.9978 | 0.9977 |
| SD_v1.5 | 0.9753 | 0.9658 | 0.9856 | 0.9756 | 0.9969 | 0.9966 |
| ADM | 0.5596 | 0.8110 | 0.1567 | 0.2626 | 0.7167 | 0.7016 |
| GLIDE | 0.8477 | 0.9498 | 0.7347 | 0.8285 | 0.9537 | 0.9542 |
| Wukong | 0.9184 | 0.9623 | 0.8712 | 0.9145 | 0.9806 | 0.9806 |
| VQDM | 0.6605 | 0.9124 | 0.3557 | 0.5118 | 0.8586 | 0.8539 |
| BigGAN | 0.5738 | 0.8384 | 0.1842 | 0.3020 | 0.7837 | 0.7567 |

## Summary

| Threshold | All 8 sources accuracy | 7 unseen sources accuracy | SD v1.4 accuracy |
|---|---:|---:|---:|
| Default (0.5) | 79.04% | 76.35% | 97.87% |
| Calibrated (0.459401) | 79.37% | 76.73% | 97.82% |

## Limitations

- **Low recall on several generators.** At 0.5, AI recall was 14.72% on ADM, 33.90% on VQDM, and 17.18% on BigGAN.
- **Limited gain from expansion.** With independently selected cutoffs, average accuracy across eight sources was 79.37% for E6 and 79.42% for E5.
- **Single cache draw.** The expansion uses a single fixed draw, so variation across alternative expansions is unmeasured.
- **Exploratory evaluation.** E6 reuses previously inspected first-round test sets.

## ROC diagnostics

Recall is the maximum attainable at a real-image false positive rate of 5% or less. Group values average source-level metrics.

| Experiment | Group | AUROC | AI recall at FPR ≤ 5% | Actual real FPR |
|---|---|---:|---:|---:|
| E0 | avg8 | 0.9051 | 0.6596 | 0.0497 |
| E0 | unseen7 | 0.8918 | 0.6120 | 0.0499 |
| E0 | sd14 | 0.9978 | 0.9928 | 0.0486 |
| E0 | target3 | 0.7869 | 0.2896 | 0.0499 |
| E5 | avg8 | 0.9048 | 0.6590 | 0.0498 |
| E5 | unseen7 | 0.8915 | 0.6113 | 0.0499 |
| E5 | sd14 | 0.9978 | 0.9932 | 0.0488 |
| E5 | target3 | 0.7864 | 0.2884 | 0.0499 |
| E6 | avg8 | 0.9048 | 0.6588 | 0.0495 |
| E6 | unseen7 | 0.8915 | 0.6111 | 0.0497 |
| E6 | sd14 | 0.9978 | 0.9930 | 0.0481 |
| E6 | target3 | 0.7863 | 0.2876 | 0.0498 |
| E0 | ADM | 0.7172 | 0.1935 | 0.0499 |
| E5 | ADM | 0.7168 | 0.1912 | 0.0498 |
| E6 | ADM | 0.7167 | 0.1898 | 0.0496 |

## Evaluation figures

Each source includes evaluation curves, confusion matrices, and a fixed example panel.

### Midjourney

![Midjourney evaluation curves](plots/Midjourney_curves.png)

![Midjourney confusion matrices](plots/Midjourney_confusion.png)

![Midjourney fixed example panel](panels/Midjourney.png)

### SD_v1.4

![SD_v1.4 evaluation curves](plots/SD_v1.4_curves.png)

![SD_v1.4 confusion matrices](plots/SD_v1.4_confusion.png)

![SD_v1.4 fixed example panel](panels/SD_v1.4.png)

### SD_v1.5

![SD_v1.5 evaluation curves](plots/SD_v1.5_curves.png)

![SD_v1.5 confusion matrices](plots/SD_v1.5_confusion.png)

![SD_v1.5 fixed example panel](panels/SD_v1.5.png)

### ADM

![ADM evaluation curves](plots/ADM_curves.png)

![ADM confusion matrices](plots/ADM_confusion.png)

![ADM fixed example panel](panels/ADM.png)

### GLIDE

![GLIDE evaluation curves](plots/GLIDE_curves.png)

![GLIDE confusion matrices](plots/GLIDE_confusion.png)

![GLIDE fixed example panel](panels/GLIDE.png)

### Wukong

![Wukong evaluation curves](plots/Wukong_curves.png)

![Wukong confusion matrices](plots/Wukong_confusion.png)

![Wukong fixed example panel](panels/Wukong.png)

### VQDM

![VQDM evaluation curves](plots/VQDM_curves.png)

![VQDM confusion matrices](plots/VQDM_confusion.png)

![VQDM fixed example panel](panels/VQDM.png)

### BigGAN

![BigGAN evaluation curves](plots/BigGAN_curves.png)

![BigGAN confusion matrices](plots/BigGAN_confusion.png)

![BigGAN fixed example panel](panels/BigGAN.png)
