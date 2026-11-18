# Dataset and test exclusions

The experiments use GenImage, which pairs real ImageNet photographs with images produced by eight generators. Development uses the Stable Diffusion v1.4 subset for training, validation, and calibration. Evaluation covers Midjourney, Stable Diffusion v1.4, Stable Diffusion v1.5, ADM, GLIDE, Wukong, VQDM, and BigGAN. Download the dataset from the [official GenImage repository](https://github.com/GenImage-Dataset/GenImage).

## Test images excluded for cross-split overlap

The test set excludes 108 real images whose decoded pixels exactly match a same-label image in a development split. Removing those test entries prevents identical content from appearing in both development and evaluation. The evaluation rejects cross-split image matches with conflicting labels.

| Test source | Training overlap | Validation overlap | Calibration overlap | Total excluded |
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

Use [excluded_test_overlaps.csv](excluded_test_overlaps.csv) to apply the exclusions to the test input. Both path columns are relative to the GenImage data root used by the project. Each row gives the test source, the excluded image, its label, the exclusion reason, and the matching development split and image. The label 0 denotes a real image.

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
