# E7-B: Random patch selection

## Method

- **Global branch.** Reuse frozen 768-dimensional CLIP features for the full image.
- **Patch selection.** Use seed 42 to choose four distinct 32 × 32 patches per image from stride-16 windows. Reuse the selected coordinates across epochs.
- **Local branch and fusion.** Apply SRM filtering and process the two patch pairs with separate ResNet-50 encoders. Pool the four patch features, concatenate the result with the global feature, and score it with a linear classifier.
- **Training and checkpoint selection.** Train the local encoders and classifier for 50 epochs on the original 291,508 training images. The lowest validation binary cross-entropy occurred at epoch 40.
- **Threshold selection.** Use 0.5 for the primary evaluation. Choose the second cutoff (0.39840644) by maximizing accuracy on the independent SD v1.4 calibration split. Both cutoffs act on the same model scores.

## Results

### Default threshold (0.5)

| Source | Accuracy | Precision | Recall | F1 | AUROC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Midjourney | 0.8329 | 0.9997 | 0.6663 | 0.7997 | 0.9976 | 0.9975 |
| SD_v1.4 | 0.9996 | 0.9997 | 0.9995 | 0.9996 | 1.0000 | 1.0000 |
| SD_v1.5 | 0.9997 | 0.9996 | 0.9997 | 0.9997 | 1.0000 | 1.0000 |
| ADM | 0.5895 | 0.9982 | 0.1802 | 0.3052 | 0.9791 | 0.9766 |
| GLIDE | 0.8439 | 1.0000 | 0.6882 | 0.8153 | 0.9987 | 0.9987 |
| Wukong | 0.9970 | 1.0000 | 0.9940 | 0.9970 | 1.0000 | 1.0000 |
| VQDM | 0.7391 | 0.9997 | 0.4788 | 0.6475 | 0.9950 | 0.9947 |
| BigGAN | 0.5434 | 0.9981 | 0.0880 | 0.1617 | 0.9586 | 0.9553 |

### Calibrated threshold (0.398406)

| Source | Accuracy | Precision | Recall | F1 | AUROC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Midjourney | 0.8426 | 0.9993 | 0.6860 | 0.8135 | 0.9976 | 0.9975 |
| SD_v1.4 | 0.9997 | 0.9997 | 0.9997 | 0.9997 | 1.0000 | 1.0000 |
| SD_v1.5 | 0.9996 | 0.9995 | 0.9997 | 0.9996 | 1.0000 | 1.0000 |
| ADM | 0.5997 | 0.9983 | 0.2005 | 0.3339 | 0.9791 | 0.9766 |
| GLIDE | 0.8570 | 0.9998 | 0.7145 | 0.8334 | 0.9987 | 0.9987 |
| Wukong | 0.9976 | 1.0000 | 0.9952 | 0.9976 | 1.0000 | 1.0000 |
| VQDM | 0.7545 | 0.9993 | 0.5097 | 0.6751 | 0.9950 | 0.9947 |
| BigGAN | 0.5480 | 0.9966 | 0.0973 | 0.1773 | 0.9586 | 0.9553 |

## Summary

| Threshold | All 8 sources accuracy | 7 unseen sources accuracy | SD v1.4 accuracy |
|---|---:|---:|---:|
| Default (0.5) | 81.81% | 79.22% | 99.96% |
| Calibrated (0.398406) | 82.48% | 79.98% | 99.97% |

## Limitations

- **Low recall on several generators.** At 0.5, AI recall was 18.02% on ADM, 47.88% on VQDM, and 8.80% on BigGAN.
- **Single random patch draw.** Variation across patch draws and training seeds is unmeasured.
- **Sampling trade-off.** Four fixed patches cover only part of each image. The run evaluates the combined detector, including its global branch.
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
