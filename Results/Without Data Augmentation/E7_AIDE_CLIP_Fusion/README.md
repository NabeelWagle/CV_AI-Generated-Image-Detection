# E7: AIDE-style local features and CLIP fusion

## Method

- **Global branch.** Reuse frozen 768-dimensional CLIP features for the full image.
- **Patch selection.** Use six-band DCT scoring to choose the two highest- and two lowest-scoring 32 × 32 patches per image from stride-16 windows. Reuse the selected patches across epochs.
- **Local branch and fusion.** Apply SRM filtering and process the high- and low-scoring patch pairs with separate ResNet-50 encoders. Pool the four patch features, concatenate the result with the global feature, and score it with a linear classifier.
- **Training and checkpoint selection.** Train the local encoders and classifier for 50 epochs on the original 291,508 training images. The lowest validation binary cross-entropy occurred at epoch 27.
- **Threshold selection.** Use 0.5 for the primary evaluation. Choose the second cutoff (0.50000000) by maximizing accuracy on the independent SD v1.4 calibration split. Both cutoffs act on the same model scores.

## Results

### Default threshold (0.5)

| Source | Accuracy | Precision | Recall | F1 | AUROC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Midjourney | 0.7685 | 0.9997 | 0.5375 | 0.6991 | 0.9871 | 0.9878 |
| SD_v1.4 | 0.9997 | 0.9998 | 0.9995 | 0.9997 | 1.0000 | 1.0000 |
| SD_v1.5 | 0.9997 | 0.9996 | 0.9997 | 0.9997 | 1.0000 | 1.0000 |
| ADM | 0.6746 | 0.9981 | 0.3505 | 0.5188 | 0.9827 | 0.9815 |
| GLIDE | 0.9649 | 0.9996 | 0.9302 | 0.9637 | 0.9994 | 0.9994 |
| Wukong | 0.9970 | 0.9998 | 0.9942 | 0.9970 | 1.0000 | 1.0000 |
| VQDM | 0.7436 | 0.9997 | 0.4878 | 0.6557 | 0.9943 | 0.9943 |
| BigGAN | 0.5576 | 0.9971 | 0.1165 | 0.2086 | 0.9586 | 0.9564 |

### Calibrated threshold (0.500000)

| Source | Accuracy | Precision | Recall | F1 | AUROC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Midjourney | 0.7685 | 0.9997 | 0.5375 | 0.6991 | 0.9871 | 0.9878 |
| SD_v1.4 | 0.9997 | 0.9998 | 0.9995 | 0.9997 | 1.0000 | 1.0000 |
| SD_v1.5 | 0.9997 | 0.9996 | 0.9997 | 0.9997 | 1.0000 | 1.0000 |
| ADM | 0.6746 | 0.9981 | 0.3505 | 0.5188 | 0.9827 | 0.9815 |
| GLIDE | 0.9649 | 0.9996 | 0.9302 | 0.9637 | 0.9994 | 0.9994 |
| Wukong | 0.9970 | 0.9998 | 0.9942 | 0.9970 | 1.0000 | 1.0000 |
| VQDM | 0.7436 | 0.9997 | 0.4878 | 0.6557 | 0.9943 | 0.9943 |
| BigGAN | 0.5576 | 0.9971 | 0.1165 | 0.2086 | 0.9586 | 0.9564 |

## Summary

| Threshold | All 8 sources accuracy | 7 unseen sources accuracy | SD v1.4 accuracy |
|---|---:|---:|---:|
| Default (0.5) | 83.82% | 81.51% | 99.97% |
| Calibrated (0.500000) | 83.82% | 81.51% | 99.97% |

## Limitations

- **Low recall on several generators.** At 0.5, AI recall was 35.05% on ADM, 48.78% on VQDM, and 11.65% on BigGAN.
- **Sampling trade-off.** Four fixed patches cover only part of each image.
- **Comparison scope.** The run evaluates the combined detector, including its global branch; it does not isolate the contribution of each component.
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
