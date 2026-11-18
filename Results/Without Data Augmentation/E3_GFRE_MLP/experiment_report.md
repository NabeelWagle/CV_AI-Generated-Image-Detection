# E3: GFRE residuals and MLP (seed 42)

## Method

- **Input features.** Reuse the original 768-dimensional features from frozen CLIP ViT-L/14 for the same image splits.
- **Feature reconstruction.** Fit a 768 → 512 → 256 → 512 → 768 autoencoder on generated SD v1.4 training features and select its checkpoint by mean L1 loss on generated validation features. Freeze the selected autoencoder.
- **Classifier.** Feed the element-wise absolute reconstruction residual into a 768 → 256 → 64 → 1 MLP. Train with AdamW, learning rate 0.0001, weight decay 0, and batch size 256.
- **Checkpoint selection.** Train with seed 42 and select by SD v1.4 validation binary cross-entropy. Training stopped after 28 epochs and selected epoch 23.
- **Threshold selection.** Use 0.5 for the primary evaluation. Choose the second cutoff (0.58896470) by maximizing accuracy on the independent SD v1.4 calibration split. Both cutoffs act on the same model scores.

## Results

### Default threshold (0.5)

| Source | Accuracy | Precision | Recall | F1 | AUROC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Midjourney | 0.6818 | 0.7602 | 0.5320 | 0.6259 | 0.7694 | 0.7571 |
| SD_v1.4 | 0.8573 | 0.8416 | 0.8808 | 0.8607 | 0.9359 | 0.9348 |
| SD_v1.5 | 0.8533 | 0.8386 | 0.8753 | 0.8565 | 0.9311 | 0.9307 |
| ADM | 0.5276 | 0.5718 | 0.2237 | 0.3216 | 0.6118 | 0.5649 |
| GLIDE | 0.6938 | 0.7587 | 0.5695 | 0.6506 | 0.7902 | 0.7608 |
| Wukong | 0.7457 | 0.7932 | 0.6657 | 0.7239 | 0.8362 | 0.8403 |
| VQDM | 0.6013 | 0.6916 | 0.3667 | 0.4793 | 0.6991 | 0.6606 |
| BigGAN | 0.5518 | 0.6193 | 0.2717 | 0.3777 | 0.6458 | 0.5978 |

### Calibrated threshold (0.588965)

| Source | Accuracy | Precision | Recall | F1 | AUROC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Midjourney | 0.6696 | 0.7788 | 0.4747 | 0.5898 | 0.7694 | 0.7571 |
| SD_v1.4 | 0.8585 | 0.8640 | 0.8515 | 0.8577 | 0.9359 | 0.9348 |
| SD_v1.5 | 0.8514 | 0.8589 | 0.8411 | 0.8499 | 0.9311 | 0.9307 |
| ADM | 0.5210 | 0.5685 | 0.1783 | 0.2715 | 0.6118 | 0.5649 |
| GLIDE | 0.6785 | 0.7731 | 0.5065 | 0.6120 | 0.7902 | 0.7608 |
| Wukong | 0.7380 | 0.8165 | 0.6148 | 0.7015 | 0.8362 | 0.8403 |
| VQDM | 0.5865 | 0.7002 | 0.3037 | 0.4236 | 0.6991 | 0.6606 |
| BigGAN | 0.5408 | 0.6182 | 0.2162 | 0.3203 | 0.6458 | 0.5978 |

## Summary

| Threshold | All 8 sources accuracy | 7 unseen sources accuracy | SD v1.4 accuracy |
|---|---:|---:|---:|
| Default (0.5) | 68.91% | 66.50% | 85.73% |
| Calibrated (0.588965) | 68.05% | 65.51% | 85.85% |

Across seeds 42, 43, and 44, mean eight-source accuracy was 67.97% at the default threshold and 67.98% with per-seed calibrated thresholds.

## Limitations

- **Low recall on several generators.** At 0.5, AI recall was 22.37% on ADM, 36.67% on VQDM, and 27.17% on BigGAN.
- **Comparison with E0.** At 0.5, average accuracy across eight sources was 68.91% in this run and 78.81% for E0. The comparison changes the feature representation and classifier together.
- **Exploratory evaluation.** E3 reuses previously inspected test sets. The findings are exploratory.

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

![Autoencoder training curves](ae_training_curves.png)

This repository publishes the E3 results for seed 42. The full experiment also ran seeds 43 and 44.
