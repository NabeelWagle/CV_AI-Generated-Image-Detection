# E0: UFD linear-probe baseline

## Method

- **Input features.** Resize whole images to 224 × 224 with bicubic interpolation and apply CLIP normalization. Extract raw float32, 768-dimensional features using frozen CLIP ViT-L/14.
- **Classifier.** Train a Linear(768, 1) classifier on Real images and SD v1.4-generated training images using AdamW with learning rate 0.0001, weight decay 0, and batch size 256.
- **Checkpoint selection.** Select by binary cross-entropy on the independent SD v1.4 validation split. The run completed 50 epochs and selected epoch 50.
- **Threshold selection.** Use 0.5 for the primary evaluation. Choose the second cutoff (0.42988142) by maximizing accuracy on the independent SD v1.4 calibration split. Both cutoffs act on the same model scores.

## Results

### Default threshold (0.5)

| Source | Accuracy | Precision | Recall | F1 | AUROC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Midjourney | 0.8269 | 0.9578 | 0.6842 | 0.7982 | 0.9504 | 0.9507 |
| SD_v1.4 | 0.9794 | 0.9766 | 0.9823 | 0.9795 | 0.9978 | 0.9977 |
| SD_v1.5 | 0.9761 | 0.9703 | 0.9822 | 0.9762 | 0.9969 | 0.9966 |
| ADM | 0.5545 | 0.8184 | 0.1412 | 0.2408 | 0.7172 | 0.7025 |
| GLIDE | 0.8384 | 0.9560 | 0.7098 | 0.8147 | 0.9539 | 0.9544 |
| Wukong | 0.9142 | 0.9671 | 0.8578 | 0.9092 | 0.9807 | 0.9807 |
| VQDM | 0.6499 | 0.9234 | 0.3275 | 0.4835 | 0.8592 | 0.8548 |
| BigGAN | 0.5657 | 0.8440 | 0.1623 | 0.2723 | 0.7843 | 0.7578 |

### Calibrated threshold (0.429881)

| Source | Accuracy | Precision | Recall | F1 | AUROC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Midjourney | 0.8351 | 0.9523 | 0.7058 | 0.8108 | 0.9504 | 0.9507 |
| SD_v1.4 | 0.9779 | 0.9717 | 0.9845 | 0.9781 | 0.9978 | 0.9977 |
| SD_v1.5 | 0.9753 | 0.9660 | 0.9854 | 0.9756 | 0.9969 | 0.9966 |
| ADM | 0.5598 | 0.8130 | 0.1565 | 0.2625 | 0.7172 | 0.7025 |
| GLIDE | 0.8474 | 0.9499 | 0.7338 | 0.8280 | 0.9539 | 0.9544 |
| Wukong | 0.9187 | 0.9626 | 0.8715 | 0.9148 | 0.9807 | 0.9807 |
| VQDM | 0.6611 | 0.9140 | 0.3562 | 0.5126 | 0.8592 | 0.8548 |
| BigGAN | 0.5749 | 0.8425 | 0.1855 | 0.3041 | 0.7843 | 0.7578 |

## Summary

| Threshold | All 8 sources accuracy | 7 unseen sources accuracy | SD v1.4 accuracy |
|---|---:|---:|---:|
| Default (0.5) | 78.81% | 76.08% | 97.94% |
| Calibrated (0.429881) | 79.38% | 76.75% | 97.79% |

## Limitations

- **Low recall on several generators.** At 0.5, AI recall was 14.12% on ADM, 32.75% on VQDM, and 16.23% on BigGAN.
- **Single training seed.** The baseline reports one training run at seed 42, so variation across seeds is unmeasured.
- **Evaluation scope.** Training and threshold selection use SD v1.4. The test evaluates transfer across generators on original images. Robustness to image perturbations remains unmeasured.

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

### Training curves

![Classifier training curves](training_curves.png)

Dataset provenance and the test exclusion list are documented in [Datasets](../../../Datasets/README.md).
