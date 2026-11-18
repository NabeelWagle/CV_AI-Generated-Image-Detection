# E1: Raw CLIP features and MLP

## Method

- **Input features.** Reuse the original 768-dimensional features from frozen CLIP ViT-L/14 for the same image splits.
- **Feature representation.** Use the raw CLIP features without reconstruction residuals or feature normalization.
- **Classifier.** Feed the features into a 768 → 256 → 64 → 1 MLP. Train with AdamW, learning rate 0.0001, weight decay 0, and batch size 256.
- **Training and checkpoint selection.** Train on the original image split and select by SD v1.4 validation binary cross-entropy. Training stopped after 13 epochs and selected epoch 8.
- **Threshold selection.** Use 0.5 for the primary evaluation. Choose the second cutoff (0.65996420) by maximizing accuracy on the independent SD v1.4 calibration split. Both cutoffs act on the same model scores.

## Results

### Default threshold (0.5)

| Source | Accuracy | Precision | Recall | F1 | AUROC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Midjourney | 0.8057 | 0.9742 | 0.6283 | 0.7639 | 0.9563 | 0.9563 |
| SD_v1.4 | 0.9912 | 0.9881 | 0.9943 | 0.9912 | 0.9996 | 0.9996 |
| SD_v1.5 | 0.9883 | 0.9842 | 0.9925 | 0.9883 | 0.9993 | 0.9992 |
| ADM | 0.5561 | 0.8844 | 0.1300 | 0.2267 | 0.7303 | 0.7324 |
| GLIDE | 0.8324 | 0.9743 | 0.6833 | 0.8033 | 0.9660 | 0.9667 |
| Wukong | 0.9267 | 0.9814 | 0.8700 | 0.9223 | 0.9885 | 0.9888 |
| VQDM | 0.6567 | 0.9622 | 0.3268 | 0.4879 | 0.8880 | 0.8898 |
| BigGAN | 0.5594 | 0.9127 | 0.1325 | 0.2314 | 0.7962 | 0.7802 |

### Calibrated threshold (0.659964)

| Source | Accuracy | Precision | Recall | F1 | AUROC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Midjourney | 0.7883 | 0.9776 | 0.5905 | 0.7363 | 0.9563 | 0.9563 |
| SD_v1.4 | 0.9909 | 0.9902 | 0.9917 | 0.9909 | 0.9996 | 0.9996 |
| SD_v1.5 | 0.9892 | 0.9886 | 0.9897 | 0.9892 | 0.9993 | 0.9992 |
| ADM | 0.5475 | 0.8892 | 0.1097 | 0.1953 | 0.7303 | 0.7324 |
| GLIDE | 0.8162 | 0.9798 | 0.6462 | 0.7787 | 0.9660 | 0.9667 |
| Wukong | 0.9169 | 0.9843 | 0.8475 | 0.9108 | 0.9885 | 0.9888 |
| VQDM | 0.6384 | 0.9653 | 0.2877 | 0.4432 | 0.8880 | 0.8898 |
| BigGAN | 0.5488 | 0.9193 | 0.1082 | 0.1936 | 0.7962 | 0.7802 |

## Summary

| Threshold | All 8 sources accuracy | 7 unseen sources accuracy | SD v1.4 accuracy |
|---|---:|---:|---:|
| Default (0.5) | 78.95% | 76.07% | 99.12% |
| Calibrated (0.659964) | 77.95% | 74.93% | 99.09% |

## Limitations

- **Low recall on several generators.** At 0.5, AI recall was 13.00% on ADM, 32.68% on VQDM, and 13.25% on BigGAN.
- **Feature representation.** The detector uses frozen whole-image CLIP features; it does not learn a local patch encoder.
- **Architecture scope.** The classifier widths are project choices. This experiment is not a verified exact reproduction of a published architecture.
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
