# Dataset and test exclusions

The experiments use GenImage, which pairs real ImageNet photographs with images produced by eight generators. Development uses the Stable Diffusion v1.4 subset for training, validation, and calibration. Evaluation covers Midjourney, Stable Diffusion v1.4, Stable Diffusion v1.5, ADM, GLIDE, Wukong, VQDM, and BigGAN. Download the dataset from the [official GenImage repository](https://github.com/GenImage-Dataset/GenImage).

## Test-set audit and final size

The original eight-source test set contains **100,000 images**. The audit removes **13 within-source exact duplicates** and **108 images overlapping with the development splits**, leaving **99,879 test images**:

**100,000 - 13 - 108 = 99,879.**

Duplicate and overlap checks compare decoded RGB pixel content. Within-source deduplication keeps one canonical image for each same-label duplicate group; cross-split checks then exclude test images matching development images. Conflicting-label matches are rejected rather than silently deduplicated.

| Test source | Original images | Within-source duplicates removed | Cross-split overlaps removed | Final test images |
| --- | ---: | ---: | ---: | ---: |
| Midjourney | 12,000 | 2 | 8 | 11,990 |
| SD v1.4 | 12,000 | 0 | 17 | 11,983 |
| SD v1.5 | 16,000 | 10 | 16 | 15,974 |
| ADM | 12,000 | 0 | 12 | 11,988 |
| GLIDE | 12,000 | 0 | 16 | 11,984 |
| Wukong | 12,000 | 1 | 15 | 11,984 |
| VQDM | 12,000 | 0 | 10 | 11,990 |
| BigGAN | 12,000 | 0 | 14 | 11,986 |
| **Total** | **100,000** | **13** | **108** | **99,879** |

Of the 13 within-source duplicates removed, Midjourney contributes 2 real images, SD v1.5 contributes 2 real and 8 AI-generated images, and Wukong contributes 1 real image. All 108 cross-split overlaps are real images. In total, the audit removes 113 real and 8 AI-generated images, leaving **49,887 real and 49,992 AI-generated images**.

## Test images excluded for cross-split overlap

The test set excludes 108 real images whose decoded pixels exactly match a same-label image in a development split. Removing those test entries prevents identical content from appearing in both development and evaluation. The evaluation rejects cross-split image matches with conflicting labels.

| Test source | Training overlap | Validation overlap | Calibration overlap | Total cross-split overlaps |
| --- | ---: | ---: | ---: | ---: |
| Midjourney | 7 | 0 | 1 | 8 |
| SD v1.4 | 16 | 0 | 1 | 17 |
| SD v1.5 | 16 | 0 | 0 | 16 |
| ADM | 11 | 1 | 0 | 12 |
| GLIDE | 15 | 0 | 1 | 16 |
| Wukong | 14 | 0 | 1 | 15 |
| VQDM | 10 | 0 | 0 | 10 |
| BigGAN | 14 | 0 | 0 | 14 |
| **Total** | **103** | **1** | **4** | **108** |

[excluded_test_overlaps.csv](excluded_test_overlaps.csv) records **only the 108 cross-split overlap exclusions**; it does not include the 13 within-source duplicates. To reproduce the final test set, first perform within-source exact deduplication, then apply the cross-split exclusions in this CSV. Applying the CSV alone to the original 100,000 images leaves 99,892 images, not the final 99,879. Both path columns are relative to the GenImage data root used by the project. Each row gives the test source, the excluded image, its label, the exclusion reason, and the matching development split and image. The label 0 denotes a real image.

## Image counts by split

The test rows show the final evaluation counts after all exclusions. The test set contains **99,879 images**.

| Dataset | Split | Real | AI-generated | Total |
| --- | --- | ---: | ---: | ---: |
| SD v1.4 | Train | 145,709 | 145,799 | 291,508 |
| SD v1.4 | Validation | 8,094 | 8,099 | 16,193 |
| SD v1.4 | Calibration | 8,094 | 8,099 | 16,193 |
| Midjourney | Test | 5,990 | 6,000 | 11,990 |
| SD v1.4 | Test | 5,983 | 6,000 | 11,983 |
| SD v1.5 | Test | 7,982 | 7,992 | 15,974 |
| ADM | Test | 5,988 | 6,000 | 11,988 |
| GLIDE | Test | 5,984 | 6,000 | 11,984 |
| Wukong | Test | 5,984 | 6,000 | 11,984 |
| VQDM | Test | 5,990 | 6,000 | 11,990 |
| BigGAN | Test | 5,986 | 6,000 | 11,986 |
