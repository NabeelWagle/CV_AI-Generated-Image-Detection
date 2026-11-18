# E2: GFRE residuals and linear classifier

## Method

- **Input features.** Reuse the original 768-dimensional features from frozen CLIP ViT-L/14 for the same image splits.
- **Feature reconstruction.** Fit a 768 → 512 → 256 → 512 → 768 autoencoder on generated SD v1.4 training features and select its checkpoint by mean L1 loss on generated validation features. Freeze the selected autoencoder.
- **Classifier.** Feed the element-wise absolute reconstruction residual into a 768 → 1 linear classifier. Train with AdamW, learning rate 0.0001, weight decay 0, and batch size 256.
- **Training and checkpoint selection.** Train for 50 epochs and select by SD v1.4 validation binary cross-entropy. The selected checkpoint is epoch 50.
- **Threshold selection.** Use 0.5 for the primary evaluation. Choose the second cutoff (0.52102959) by maximizing accuracy on the independent SD v1.4 calibration split. Both cutoffs act on the same model scores.

## Results

### Default threshold (0.5)

| Source | Accuracy | Precision | Recall | F1 | AUROC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Midjourney | 0.6810 | 0.7457 | 0.5502 | 0.6332 | 0.7620 | 0.7420 |
| SD_v1.4 | 0.8397 | 0.8237 | 0.8650 | 0.8438 | 0.9165 | 0.9096 |
| SD_v1.5 | 0.8315 | 0.8138 | 0.8600 | 0.8362 | 0.9108 | 0.9033 |
| ADM | 0.5221 | 0.5521 | 0.2392 | 0.3338 | 0.5976 | 0.5495 |
| GLIDE | 0.7090 | 0.7554 | 0.6193 | 0.6806 | 0.7958 | 0.7659 |
| Wukong | 0.7385 | 0.7774 | 0.6693 | 0.7193 | 0.8250 | 0.8234 |
| VQDM | 0.5959 | 0.6676 | 0.3833 | 0.4870 | 0.6937 | 0.6510 |
| BigGAN | 0.5958 | 0.6692 | 0.3807 | 0.4853 | 0.6986 | 0.6535 |

### Calibrated threshold (0.521030)

| Source | Accuracy | Precision | Recall | F1 | AUROC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Midjourney | 0.6768 | 0.7524 | 0.5278 | 0.6204 | 0.7620 | 0.7420 |
| SD_v1.4 | 0.8405 | 0.8336 | 0.8515 | 0.8424 | 0.9165 | 0.9096 |
| SD_v1.5 | 0.8315 | 0.8227 | 0.8453 | 0.8339 | 0.9108 | 0.9033 |
| ADM | 0.5189 | 0.5485 | 0.2188 | 0.3128 | 0.5976 | 0.5495 |
| GLIDE | 0.7052 | 0.7643 | 0.5945 | 0.6688 | 0.7958 | 0.7659 |
| Wukong | 0.7384 | 0.7889 | 0.6520 | 0.7139 | 0.8250 | 0.8234 |
| VQDM | 0.5892 | 0.6679 | 0.3560 | 0.4644 | 0.6937 | 0.6510 |
| BigGAN | 0.5900 | 0.6706 | 0.3557 | 0.4648 | 0.6986 | 0.6535 |

## Summary

| Threshold | All 8 sources accuracy | 7 unseen sources accuracy | SD v1.4 accuracy |
|---|---:|---:|---:|
| Default (0.5) | 68.92% | 66.77% | 83.97% |
| Calibrated (0.521030) | 68.63% | 66.43% | 84.05% |

## Limitations

- **Low recall on several generators.** At 0.5, AI recall was 23.92% on ADM, 38.33% on VQDM, and 38.07% on BigGAN.
- **Feature representation.** The detector uses frozen whole-image CLIP features; it does not learn a local patch encoder.
- **Architecture scope.** The classifier and autoencoder widths are project choices. This experiment is not a verified exact reproduction of a published architecture.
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
