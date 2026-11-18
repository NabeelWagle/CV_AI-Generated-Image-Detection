# E4: Tip-inspired cache logit addition

## Method

- **Main branch.** Freeze the E0 CLIP ViT-L/14 encoder and Linear(768, 1) classifier. The classifier takes the original 768-dimensional CLIP feature on CPU and outputs logit `z`.
- **Cache construction.** Draw 16 Real and 16 AI examples from the training split without replacement using NumPy seed 42. L2-normalize the cached features and each cache query. E4 uses the existing binary head without retraining or cache augmentation.
- **Cache scoring.** Compute each weight as `exp(-5.5 × (1 − cosine similarity))` and sum the weights within each class to obtain `u_real` and `u_ai`.
- **Fusion.** Add the cache support difference to the original logit with coefficient 1. The AI score is `sigmoid(z + u_ai − u_real)`.
- **Threshold selection.** Use 0.5 for the primary evaluation and 0.58475353 for the decision threshold selected by accuracy on the independent SD v1.4 calibration split. The cache and fusion parameters are fixed during selection. The original E0 threshold (0.42988142) is evaluated in the [transfer results](legacy_threshold_metrics_by_source.csv).

## Results

### Default threshold (0.5)

| Source | Accuracy | Precision | Recall | F1 | AUROC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Midjourney | 0.8367 | 0.9511 | 0.7102 | 0.8132 | 0.9502 | 0.9503 |
| SD_v1.4 | 0.9776 | 0.9692 | 0.9865 | 0.9778 | 0.9978 | 0.9977 |
| SD_v1.5 | 0.9748 | 0.9638 | 0.9866 | 0.9751 | 0.9969 | 0.9967 |
| ADM | 0.5591 | 0.8037 | 0.1577 | 0.2636 | 0.7161 | 0.6999 |
| GLIDE | 0.8491 | 0.9479 | 0.7393 | 0.8307 | 0.9534 | 0.9539 |
| Wukong | 0.9175 | 0.9598 | 0.8717 | 0.9136 | 0.9802 | 0.9803 |
| VQDM | 0.6606 | 0.9113 | 0.3563 | 0.5123 | 0.8575 | 0.8519 |
| BigGAN | 0.5731 | 0.8352 | 0.1833 | 0.3007 | 0.7836 | 0.7545 |


### Calibrated threshold (0.584754)

| Source | Accuracy | Precision | Recall | F1 | AUROC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Midjourney | 0.8263 | 0.9558 | 0.6845 | 0.7977 | 0.9502 | 0.9503 |
| SD_v1.4 | 0.9791 | 0.9763 | 0.9822 | 0.9792 | 0.9978 | 0.9977 |
| SD_v1.5 | 0.9758 | 0.9697 | 0.9822 | 0.9759 | 0.9969 | 0.9967 |
| ADM | 0.5525 | 0.8134 | 0.1373 | 0.2350 | 0.7161 | 0.6999 |
| GLIDE | 0.8395 | 0.9566 | 0.7118 | 0.8162 | 0.9534 | 0.9539 |
| Wukong | 0.9129 | 0.9658 | 0.8563 | 0.9078 | 0.9802 | 0.9803 |
| VQDM | 0.6474 | 0.9187 | 0.3240 | 0.4791 | 0.8575 | 0.8519 |
| BigGAN | 0.5632 | 0.8399 | 0.1573 | 0.2650 | 0.7836 | 0.7545 |

## Summary

| Threshold | All 8 sources accuracy | 7 unseen sources accuracy | SD v1.4 accuracy |
|---|---:|---:|---:|
| Default (0.5) | 79.36% | 76.73% | 97.76% |
| Calibrated (0.584754) | 78.71% | 75.96% | 97.91% |

## Limitations

- **Threshold transfer across generators.** The SD v1.4 cutoff increased SD v1.4 accuracy from 97.76% to 97.91%, while average accuracy across the seven unseen sources fell from 76.73% to 75.96%.
- **Low recall on several generators.** At the primary threshold of 0.5, AI recall was 15.77% on ADM, 35.63% on VQDM, and 18.33% on BigGAN. E4 missed most generated images from these three sources.
- **Sensitivity to cache selection.** E4 evaluates one sample of 16 training examples per class at seed 42. Variation across alternative cache draws was unmeasured.
- **Exploratory evaluation.** E4 reuses first-round test sets whose results had already been inspected. The findings are exploratory. Reliability of the AI score as a probability and robustness to image perturbations were outside the evaluation.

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
