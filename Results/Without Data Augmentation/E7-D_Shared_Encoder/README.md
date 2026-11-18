# E7-D: Shared local encoder and CLIP fusion

## Method

- **Global branch.** Reuse frozen 768-dimensional CLIP features for the full image.
- **Patch selection.** Use six-band DCT scoring to choose the two highest- and two lowest-scoring 32 × 32 patches per image from stride-16 windows. Reuse the selected patches across epochs.
- **Local branch and fusion.** Apply SRM filtering and process all four patches with one shared ResNet-50 encoder. Pool the patch features, concatenate the result with the global feature, and score it with a linear classifier.
- **Training and checkpoint selection.** Train the local encoder and classifier for 50 epochs on the original 291,508 training images. The lowest validation binary cross-entropy occurred at epoch 28.
- **Threshold selection.** Use 0.5 for the primary evaluation. Choose the second cutoff (0.50000000) by maximizing accuracy on the independent SD v1.4 calibration split. Both cutoffs act on the same model scores.

## Results

### Default threshold (0.5)

| Source | Accuracy | Precision | Recall | F1 | AUROC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Midjourney | 0.8251 | 0.9995 | 0.6508 | 0.7883 | 0.9964 | 0.9963 |
| SD_v1.4 | 0.9998 | 0.9997 | 1.0000 | 0.9998 | 1.0000 | 1.0000 |
| SD_v1.5 | 0.9998 | 0.9997 | 0.9999 | 0.9998 | 1.0000 | 1.0000 |
| ADM | 0.7211 | 0.9996 | 0.4428 | 0.6138 | 0.9911 | 0.9905 |
| GLIDE | 0.9776 | 1.0000 | 0.9553 | 0.9772 | 0.9994 | 0.9994 |
| Wukong | 0.9986 | 0.9998 | 0.9973 | 0.9986 | 1.0000 | 1.0000 |
| VQDM | 0.8453 | 0.9995 | 0.6912 | 0.8172 | 0.9981 | 0.9981 |
| BigGAN | 0.5678 | 1.0000 | 0.1367 | 0.2405 | 0.9650 | 0.9623 |

### Calibrated threshold (0.500000)

| Source | Accuracy | Precision | Recall | F1 | AUROC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Midjourney | 0.8251 | 0.9995 | 0.6508 | 0.7883 | 0.9964 | 0.9963 |
| SD_v1.4 | 0.9998 | 0.9997 | 1.0000 | 0.9998 | 1.0000 | 1.0000 |
| SD_v1.5 | 0.9998 | 0.9997 | 0.9999 | 0.9998 | 1.0000 | 1.0000 |
| ADM | 0.7211 | 0.9996 | 0.4428 | 0.6138 | 0.9911 | 0.9905 |
| GLIDE | 0.9776 | 1.0000 | 0.9553 | 0.9772 | 0.9994 | 0.9994 |
| Wukong | 0.9986 | 0.9998 | 0.9973 | 0.9986 | 1.0000 | 1.0000 |
| VQDM | 0.8453 | 0.9995 | 0.6912 | 0.8172 | 0.9981 | 0.9981 |
| BigGAN | 0.5678 | 1.0000 | 0.1367 | 0.2405 | 0.9650 | 0.9623 |

## Summary

| Threshold | All 8 sources accuracy | 7 unseen sources accuracy | SD v1.4 accuracy |
|---|---:|---:|---:|
| Default (0.5) | 86.69% | 84.79% | 99.98% |
| Calibrated (0.500000) | 86.69% | 84.79% | 99.98% |

## Limitations

- **Low recall on several generators.** At 0.5, AI recall was 44.28% on ADM, 69.12% on VQDM, and 13.67% on BigGAN.
- **Sampling trade-off.** Four fixed patches cover only part of each image.
- **Capacity difference.** Sharing the encoder changes both weight sharing and model capacity relative to the two-encoder detector.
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
