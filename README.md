# AI-Generated Image Detection Across Generators

Course project for **ARIN5201 / MAIE5421 Computer Vision, HKUST, Fall 2026**.

This project studies how AI-generated image detectors transfer from one training generator to other generators. We evaluate the official ProGAN-trained UniversalFakeDetect (UFD) head as a reference, retrain a frozen-CLIP linear probe on Stable Diffusion v1.4 (E0), and investigate larger classifier heads, feature reconstruction, feature-cache fusion, and local forensic patch features (E1-E7 and ablations).

The repository separates **source code**, **experimental results**, **dataset audit notes**, and **project documents**. Start with the folder guide below, then follow the code or result link for the experiment of interest.

## Repository structure

```text
.
├── Datasets/                         # Dataset description, counts, and test exclusions
├── Documentation/                    # Project proposal and its LaTeX source
├── baseline/
│   ├── UFD_Pretrained_Evaluation/     # Evaluation of the official ProGAN-trained UFD head
│   └── E0_UFD/                       # SD v1.4 linear-probe baseline and feature pipeline
├── Methods/                          # E1-E7 extensions and E7 ablations
└── Results/
    ├── Without Data Augmentation/    # Clean-training experiment reports and predictions
    └── With Data Augmentation/       # E0 and E7-D augmented-training and robustness results
```

Folder names and capitalization in links follow the GitHub repository.

## Folder guide

| Folder | Contents and purpose |
| --- | --- |
| [Datasets](Datasets/) | GenImage source descriptions, development/test image counts, and test-set audit policy. Its [README](Datasets/README.md) explains within-source duplicate removal and cross-split overlap exclusions. The [overlap CSV](Datasets/excluded_test_overlaps.csv) lists the 108 cross-split exclusions only. Download image data separately from the [official GenImage repository](https://github.com/GenImage-Dataset/GenImage). |
| [Documentation](Documentation/) | The original [project proposal](Documentation/ProjectProposal.pdf) and its [LaTeX source](Documentation/Proposal.tex), documenting the planned scope and methodology. |
| [baseline/UFD_Pretrained_Evaluation](baseline/UFD_Pretrained_Evaluation/) | Scripts and a result summary for the released UFD classifier head trained on ProGAN. Includes score extraction, evaluation, and threshold analysis. The head is evaluated without retraining. |
| [baseline/E0_UFD](baseline/E0_UFD/) | The retrained E0 baseline: data auditing and splitting, frozen CLIP feature extraction, linear-head training, threshold selection, and eight-source evaluation. This pipeline produces the manifests and feature caches reused by later methods. |
| [Methods](Methods/) | Experiment-specific implementations, configuration files, dependency lists, and run instructions for the extensions and ablations listed below. Read each method's README before running it. |
| [Results/Without Data Augmentation](Results/Without%20Data%20Augmentation/) | Published E0-E7-D clean-training results. Each experiment has a report, per-source metrics, per-image predictions, and evaluation figures; additional artifacts vary by experiment. The folder's [README](Results/Without%20Data%20Augmentation/README.md) indexes the reports and prediction CSVs. |
| [Results/With Data Augmentation](Results/With%20Data%20Augmentation/) | Published augmented-training results for [E0](Results/With%20Data%20Augmentation/E0/README.md) and [E7-D](Results/With%20Data%20Augmentation/E7-D_Shared_Encoder/README.md). Includes clean-test metrics, JPEG/resolution/blur robustness evaluations, experiment reports, and provenance records. See the augmented-training guide below for current, historical, and exploratory result folders. |

The two baseline folders serve different purposes: **official UFD** retains its ProGAN-trained head, whereas **E0** trains a new classifier on SD v1.4. Their training data, preprocessing, calibration sets, and historical test protocols differ; consult their individual reports before comparing results.

## Experiment guide

The following table maps each experiment to its implementation and published clean-training results. `K` denotes the number of cache examples **per class**.

| Experiment | What it changes | Code | Results |
| --- | --- | --- | --- |
| Official UFD | Frozen CLIP ViT-L/14 with the released ProGAN-trained head; reference evaluation and threshold analysis. | [Code and report](baseline/UFD_Pretrained_Evaluation/) | [Summary](baseline/UFD_Pretrained_Evaluation/README.md) |
| E0 | Train a linear classifier on raw frozen 768-dimensional CLIP features from SD v1.4. | [Code](baseline/E0_UFD/) | [Report](Results/Without%20Data%20Augmentation/E0_UFD/README.md) |
| E1 | Replace E0's linear classifier with a 768 → 256 → 64 → 1 MLP. | [Code](Methods/E1_RawCLIP_MLP/) | [Report](Results/Without%20Data%20Augmentation/E1_RawCLIP_MLP/README.md) |
| E2 | Train an autoencoder on generated-image CLIP features, then classify absolute reconstruction residuals with a linear head. | [Code](Methods/E2_GFRE_Linear/) | [Report](Results/Without%20Data%20Augmentation/E2_GFRE_Linear/README.md) |
| E3 | Use the reconstruction residual representation with an MLP classifier. | [Code](Methods/E3_GFRE_MLP/) | [Report](Results/Without%20Data%20Augmentation/E3_GFRE_MLP/README.md) |
| E4 | Add a training-free, Tip-Adapter-inspired cache to the frozen E0 classifier: K=16, fusion weight α=1. | [Code](Methods/E4_TipInspired_Fusion/) | [Report](Results/Without%20Data%20Augmentation/E4_TipInspired_Fusion/README.md) |
| E5 | Keep the E4 cache and reduce the fusion weight to α=3/7. | [Code](Methods/E5_TipInspired_Alpha3over7/) | [Report](Results/Without%20Data%20Augmentation/E5_TipInspired_Alpha3over7/README.md) |
| E6 | Expand the cache to K=128, retain α=3/7, and normalize class support to the E5 scale. | [Code](Methods/E6_TipInspired_128shot/) | [Report](Results/Without%20Data%20Augmentation/E6_TipInspired_128shot/README.md) |
| E7 | Fuse frozen global CLIP features with local SRM-filtered features from DCT-selected patches, using two ResNet-50 encoders. | [Code](Methods/E7_AIDE_CLIP_Fusion/) | [Report](Results/Without%20Data%20Augmentation/E7_AIDE_CLIP_Fusion/README.md) |
| E7-A | Remove the global CLIP branch and classify local patch features only. | [Code](Methods/E7-A_Local_Only/) | [Report](Results/Without%20Data%20Augmentation/E7-A_Local_Only/README.md) |
| E7-B | Replace DCT patch selection with four fixed random patches per image. | [Code](Methods/E7-B_Random_Patches/) | [Report](Results/Without%20Data%20Augmentation/E7-B_Random_Patches/README.md) |
| E7-D | Process all four DCT-selected patches with one shared ResNet-50 encoder and fuse them with CLIP features. | [Code](Methods/E7-D_Shared_Encoder/) | [Report](Results/Without%20Data%20Augmentation/E7-D_Shared_Encoder/README.md) |

GFRE-, Tip-Adapter-, and AIDE-inspired methods are project implementations. Their experiment names do not imply exact reproduction of every setting in the original papers.

### Augmented-training results

The [With Data Augmentation](Results/With%20Data%20Augmentation/) directory contains two published experiments. Both retrain on the original SD v1.4 training split with fixed per-image choices among Clean, JPEG quality 65, resolution 112 bicubic down/up, and Pillow Gaussian blur radius 3, each assigned with probability 25% at seed 42. Validation remains clean. The reports document clean fallbacks for resolution assignments on small images.

| Experiment | Published results and evaluation scope | Code | Results |
| --- | --- | --- | --- |
| E0 + Augmentation | Augmented CLIP linear probe. The experiment root contains the canonical clean-test metrics, training history, and provenance records. `robustness/` contains the newer audited evaluation on clean and perturbed images; `historical_robustness/` preserves the earlier exports. | [Code](Methods/E0_Augmented/README.md) | [Report](Results/With%20Data%20Augmentation/E0/README.md) · [Audited robustness](Results/With%20Data%20Augmentation/E0/robustness/README.md) |
| E7-D + Augmentation | Augmented shared-encoder CLIP/local-patch detector. The experiment root contains formal clean-test metrics and publication provenance. `robustness/` compares augmented and unaugmented checkpoints on matched transformed test images. `exploratory_pilots/` contains separate validation-only studies. | [Code](Methods/E7-D_Augmented/README.md) | [Report](Results/With%20Data%20Augmentation/E7-D_Shared_Encoder/README.md) · [Matched robustness comparison](Results/With%20Data%20Augmentation/E7-D_Shared_Encoder/robustness/README.md) |

The audited robustness evaluations use the same 99,879-image test manifest, a fixed decision threshold of 0.5, and unweighted eight-source averages. For E0 + Augmentation, no calibrated-threshold result is published; do not reuse the original E0 threshold. For E7-D + Augmentation, the independently selected calibration threshold is also 0.5.

Use E0's newer `robustness/` exports for audited condition metrics; its historical unaugmented E0 corruption scores retain their documented limitations. E7-D's `exploratory_pilots/` studies are not formal test-set results. Interpret perturbation gains alongside clean-image performance: augmented E7-D improves accuracy under the three tested perturbations but reduces clean-test accuracy.

These folders publish summary/per-source metrics and provenance artifacts. Full per-image predictions, checkpoints, feature caches, and raw images are retained outside Git; consult the experiment reports for access and reproduction details.

## Data and evaluation protocol

E0 and the unaugmented extensions use only the audited **GenImage SD v1.4 training subset** for development:

| Split | Images | Purpose |
| --- | ---: | --- |
| Training | 291,508 | Fit model parameters or construct feature caches. |
| Validation | 16,193 | Select model checkpoints. |
| Calibration | 16,193 | Select decision thresholds independently of test labels. |
| Test | 99,879 | Evaluate across eight sources after test exclusions. |

The eight test sources are **Midjourney, SD v1.4, SD v1.5, ADM, GLIDE, Wukong, VQDM, and BigGAN**. The final test size is **100,000 - 13 within-source duplicates - 108 cross-split overlaps = 99,879**. See [Datasets/README.md](Datasets/README.md) for the per-source counts and exclusion procedure.

- **Labels:** real = 0; AI-generated = 1.
- **Default decision threshold:** predict AI-generated when the sigmoid score is at least 0.5.
- **Calibrated decision threshold:** select by accuracy on the independent SD v1.4 calibration split and apply unchanged to all test sources. Threshold selection does not calibrate the scores into probabilities of correctness.
- **Metrics:** Accuracy, AUROC, and Average Precision (AP), with AI-generated as the positive class; reports also include Precision, Recall, and F1.
- **Aggregation:** `avg8` is the unweighted mean of source-level metrics over all eight sources; `unseen7` excludes SD v1.4. These are not pooled, image-weighted metrics.

The official pretrained UFD reference uses a separate historical protocol, including a 5,000-image calibration set and the original test sets. The split table above describes E0 and its extensions, not that reference evaluation.

## Reading result files

Start with the experiment's result `README.md` for its method, thresholds, metrics, and limitations. Common artifacts include:

| File or folder | How to use it |
| --- | --- |
| `metrics_by_source.csv` | Compare source-level metrics at the default and calibrated thresholds. |
| `summary.json` | Read aggregate `avg8`, `unseen7`, and SD v1.4 metrics. |
| `predictions.csv` | Inspect per-image labels, continuous scores, predictions, and correctness at both thresholds. Paths are relative to the dataset root. |
| `threshold.json` | Check the selected decision threshold and associated provenance, where published. |
| `training_history.csv` | Inspect loss and validation history for methods with trained components, where published. |
| `plots/` and `panels/` | View evaluation curves, confusion matrices, and fixed image examples. |
| `roc_diagnostics_*.csv` | Inspect additional operating-point diagnostics, where published. |

In prediction exports, `p_ai` is the continuous AI-class score. `default_confidence` and `calibrated_confidence` refer to the score assigned to the predicted class under the corresponding threshold; they are not independently calibrated probabilities. Use continuous AI-class scores for AUROC and AP.

For the augmented-training folders, root-level `summary.json` and `metrics_by_source.csv` describe clean testing; the corresponding files under `robustness/` describe condition-specific evaluations. Their schemas differ from the two-threshold clean-training exports above. Follow each experiment's README when selecting or comparing files.

## Reproduction starting points

1. Read the [dataset audit notes](Datasets/README.md), obtain GenImage separately, and reproduce the required test exclusions.
2. Follow the [E0 instructions](baseline/E0_UFD/README.md) to configure paths, prepare audited splits, extract frozen CLIP features, train the baseline, and evaluate it. Preserve its manifests and feature caches for later methods.
3. Open the relevant experiment under [Methods](Methods/) and follow its own README, dependency list, configuration, and job scripts. E1-E6 reuse E0 CLIP features; E7 variants additionally require image patches and ResNet-50 initialization weights.
4. Compare the resulting metrics with the matching folder under [Results/Without Data Augmentation](Results/Without%20Data%20Augmentation/), checking data identities, checkpoint selection, thresholds, and aggregation before interpreting differences.

The recorded E0 environment uses **Python 3.10, PyTorch 2.5.1, torchvision 0.20.1, and CUDA 12.1**, with H800 GPUs for feature extraction. Package-specific requirements and Slurm settings are documented in the individual experiment folders. Dataset images, pretrained weights, trained checkpoints, and full feature caches must be obtained or generated separately; the published result tables alone are not sufficient to rerun training.

Most reported comparisons use seed 42; E3 also has additional seed experiments described in its report. Method development reuses previously inspected test sets, so comparisons should be interpreted as exploratory even though checkpoint and threshold selection use separate validation and calibration splits.
