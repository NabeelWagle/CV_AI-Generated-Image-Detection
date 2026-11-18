# E7-A: Local branch only

## Method

- **Global branch.** Remove the global CLIP branch and classify using only local forensic features.
- **Patch selection.** Use six-band DCT scoring to choose the two highest- and two lowest-scoring 32 × 32 patches per image from stride-16 windows. Reuse the selected patches across epochs.
- **Local branch and classifier.** Apply SRM filtering and process the high- and low-scoring patch pairs with separate ResNet-50 encoders. Pool the four patch features and score the 2048-dimensional local feature with a linear classifier.
- **Training and checkpoint selection.** Train the local encoders and classifier for 50 epochs on the original 291,508 training images. The lowest validation binary cross-entropy occurred at epoch 34.
- **Threshold selection.** Use 0.5 for the primary evaluation. Choose the second cutoff (0.72095804) by maximizing accuracy on the independent SD v1.4 calibration split. Both cutoffs act on the same model scores.

## Results

### Default threshold (0.5)

| Source | Accuracy | Precision | Recall | F1 | AUROC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Midjourney | 0.7351 | 0.9986 | 0.4713 | 0.6404 | 0.9854 | 0.9850 |
| SD_v1.4 | 0.9997 | 0.9998 | 0.9995 | 0.9997 | 1.0000 | 1.0000 |
| SD_v1.5 | 0.9994 | 0.9997 | 0.9991 | 0.9994 | 1.0000 | 1.0000 |
| ADM | 0.7232 | 0.9996 | 0.4472 | 0.6179 | 0.9941 | 0.9936 |
| GLIDE | 0.9760 | 0.9998 | 0.9522 | 0.9754 | 0.9992 | 0.9993 |
| Wukong | 0.9969 | 0.9995 | 0.9943 | 0.9969 | 1.0000 | 1.0000 |
| VQDM | 0.8214 | 0.9995 | 0.6433 | 0.7828 | 0.9971 | 0.9971 |
| BigGAN | 0.5860 | 1.0000 | 0.1730 | 0.2950 | 0.9765 | 0.9742 |

### Calibrated threshold (0.720958)

| Source | Accuracy | Precision | Recall | F1 | AUROC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Midjourney | 0.7216 | 0.9992 | 0.4440 | 0.6148 | 0.9854 | 0.9850 |
| SD_v1.4 | 0.9997 | 1.0000 | 0.9993 | 0.9997 | 1.0000 | 1.0000 |
| SD_v1.5 | 0.9994 | 0.9999 | 0.9990 | 0.9994 | 1.0000 | 1.0000 |
| ADM | 0.7069 | 0.9996 | 0.4145 | 0.5860 | 0.9941 | 0.9936 |
| GLIDE | 0.9731 | 0.9998 | 0.9465 | 0.9724 | 0.9992 | 0.9993 |
| Wukong | 0.9958 | 0.9997 | 0.9920 | 0.9958 | 1.0000 | 1.0000 |
| VQDM | 0.7953 | 0.9994 | 0.5913 | 0.7430 | 0.9971 | 0.9971 |
| BigGAN | 0.5728 | 1.0000 | 0.1465 | 0.2556 | 0.9765 | 0.9742 |

## Summary

| Threshold | All 8 sources accuracy | 7 unseen sources accuracy | SD v1.4 accuracy |
|---|---:|---:|---:|
| Default (0.5) | 85.47% | 83.40% | 99.97% |
| Calibrated (0.720958) | 84.56% | 82.36% | 99.97% |

## Limitations

- **Low recall on several generators.** At 0.5, AI recall was 44.72% on ADM, 64.33% on VQDM, and 17.30% on BigGAN.
- **Sampling trade-off.** Four fixed patches cover only part of each image.
- **Comparison scope.** Removing CLIP changes the available feature representation and classifier input. The result describes this local-only detector.
- **Evaluation scope.** The experiment uses original images and previously inspected test sets. Robustness to image perturbations remains unmeasured.

## ROC diagnostics

[Per-source ROC diagnostics](roc_diagnostics_by_source.csv) include AI recall at a real-image false positive rate of 5% or less.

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
