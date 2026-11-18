# E5: Cache fusion coefficient ablation

## Method

- **Main branch.** Reuse the frozen E0 classifier logit recorded in the E4 evaluation.
- **Cache branch.** Reuse E4 support scores from 16 Real and 16 AI training features sampled at seed 42. E4 sums the cosine kernel weights within each class using beta 5.5.
- **Fusion.** Compute the AI score as `sigmoid(z + (3/7) × (u_ai − u_real))`. This reduces the cache coefficient from 1 in E4 to 3/7 in E5.
- **Threshold selection.** Use 0.5 for the primary evaluation. Choose the second cutoff (0.45496260) by maximizing accuracy on the independent SD v1.4 calibration split. Both cutoffs act on the same model scores.
- **Transfer threshold.** Evaluate the original E0 cutoff (0.42988142) in the [transfer results](legacy_threshold_metrics_by_source.csv).

## Results

### Default threshold (0.5)

| Source | Accuracy | Precision | Recall | F1 | AUROC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Midjourney | 0.8309 | 0.9547 | 0.6952 | 0.8045 | 0.9504 | 0.9506 |
| SD_v1.4 | 0.9786 | 0.9742 | 0.9832 | 0.9787 | 0.9978 | 0.9977 |
| SD_v1.5 | 0.9756 | 0.9679 | 0.9840 | 0.9759 | 0.9969 | 0.9967 |
| ADM | 0.5566 | 0.8139 | 0.1480 | 0.2505 | 0.7168 | 0.7015 |
| GLIDE | 0.8425 | 0.9515 | 0.7222 | 0.8211 | 0.9537 | 0.9542 |
| Wukong | 0.9156 | 0.9643 | 0.8633 | 0.9110 | 0.9805 | 0.9805 |
| VQDM | 0.6548 | 0.9178 | 0.3407 | 0.4969 | 0.8585 | 0.8536 |
| BigGAN | 0.5700 | 0.8439 | 0.1730 | 0.2871 | 0.7840 | 0.7565 |

### Calibrated threshold (0.454963)

| Source | Accuracy | Precision | Recall | F1 | AUROC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Midjourney | 0.8363 | 0.9515 | 0.7090 | 0.8125 | 0.9504 | 0.9506 |
| SD_v1.4 | 0.9781 | 0.9708 | 0.9858 | 0.9783 | 0.9978 | 0.9977 |
| SD_v1.5 | 0.9752 | 0.9651 | 0.9861 | 0.9755 | 0.9969 | 0.9967 |
| ADM | 0.5601 | 0.8097 | 0.1582 | 0.2646 | 0.7168 | 0.7015 |
| GLIDE | 0.8493 | 0.9496 | 0.7382 | 0.8306 | 0.9537 | 0.9542 |
| Wukong | 0.9186 | 0.9614 | 0.8725 | 0.9148 | 0.9805 | 0.9805 |
| VQDM | 0.6618 | 0.9116 | 0.3590 | 0.5151 | 0.8585 | 0.8536 |
| BigGAN | 0.5742 | 0.8379 | 0.1852 | 0.3033 | 0.7840 | 0.7565 |

## Summary

| Threshold | All 8 sources accuracy | 7 unseen sources accuracy | SD v1.4 accuracy |
|---|---:|---:|---:|
| Default (0.5) | 79.06% | 76.37% | 97.86% |
| Calibrated (0.454963) | 79.42% | 76.79% | 97.81% |

## Limitations

- **Low recall on several generators.** At 0.5, AI recall was 14.80% on ADM, 34.07% on VQDM, and 17.30% on BigGAN.
- **Single cache draw.** The coefficient ablation uses one fixed cache sample. Its sensitivity to a different draw was unmeasured.
- **Exploratory evaluation.** E5 uses the previously inspected first-round test sets. The results characterize this coefficient change on those sets.

## E0, E4, and E5 comparison

| Experiment | Threshold type | Group | Accuracy | AI recall | AUROC | False positive rate |
|---|---|---|---:|---:|---:|---:|
| E0 | default | avg8 | 0.7881 | 0.6059 | 0.9051 | 0.0293 |
| E0 | default | unseen7 | 0.7608 | 0.5522 | 0.8918 | 0.0301 |
| E0 | default | sd14 | 0.9794 | 0.9823 | 0.9978 | 0.0236 |
| E0 | default | target3 | 0.5900 | 0.2103 | 0.7869 | 0.0296 |
| E0 | calibrated | avg8 | 0.7938 | 0.6224 | 0.9051 | 0.0345 |
| E0 | calibrated | unseen7 | 0.7675 | 0.5707 | 0.8918 | 0.0353 |
| E0 | calibrated | sd14 | 0.9779 | 0.9845 | 0.9978 | 0.0287 |
| E0 | calibrated | target3 | 0.5986 | 0.2327 | 0.7869 | 0.0348 |
| E4 | default | avg8 | 0.7936 | 0.6240 | 0.9045 | 0.0365 |
| E4 | default | unseen7 | 0.7673 | 0.5722 | 0.8911 | 0.0372 |
| E4 | default | sd14 | 0.9776 | 0.9865 | 0.9978 | 0.0314 |
| E4 | default | target3 | 0.5976 | 0.2324 | 0.7857 | 0.0365 |
| E4 | calibrated | avg8 | 0.7871 | 0.6045 | 0.9045 | 0.0299 |
| E4 | calibrated | unseen7 | 0.7596 | 0.5505 | 0.8911 | 0.0308 |
| E4 | calibrated | sd14 | 0.9791 | 0.9822 | 0.9978 | 0.0239 |
| E4 | calibrated | target3 | 0.5877 | 0.2062 | 0.7857 | 0.0301 |
| E5 | default | avg8 | 0.7906 | 0.6137 | 0.9048 | 0.0322 |
| E5 | default | unseen7 | 0.7637 | 0.5609 | 0.8915 | 0.0330 |
| E5 | default | sd14 | 0.9786 | 0.9832 | 0.9978 | 0.0261 |
| E5 | default | target3 | 0.5938 | 0.2206 | 0.7864 | 0.0322 |
| E5 | calibrated | avg8 | 0.7942 | 0.6242 | 0.9048 | 0.0355 |
| E5 | calibrated | unseen7 | 0.7679 | 0.5726 | 0.8915 | 0.0363 |
| E5 | calibrated | sd14 | 0.9781 | 0.9858 | 0.9978 | 0.0298 |
| E5 | calibrated | target3 | 0.5987 | 0.2341 | 0.7864 | 0.0360 |

## E4 reversals at threshold 0.5

| Group | E4 errors reverted | E4 corrections lost | New flips outside E4 |
|---|---:|---:|---:|
| avg8 | 217 | 499 | 0 |
| unseen7 | 185 | 479 | 0 |
| sd14 | 32 | 20 | 0 |
| target3 | 79 | 215 | 0 |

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
