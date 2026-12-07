# Exploratory validation studies

These follow-up studies were motivated after observing earlier test results. They use training and independent validation subsets, not test images for fitting or scoring. They are exploratory, single-seed studies and do not replace the formal original-policy result.

metrics_by_strategy.csv includes the seven-arm 800 training / 200 validation / 3 epoch study and the original/reduced/resblur 2000 training / 1000 validation / 15 epoch follow-up. summary.json records policies, checkpoint identities, source artifact hashes and clean parity checks. See the policy JSON files for exact definitions; names alone are not specifications.

| Strategy (larger Pilot) | Clean | JPEG | Resolution | Blur |
|---|---:|---:|---:|---:|
| Original | .975 | .917 | .950 | .921 |
| Reduced | .968 | .930 | .920 | .912 |
| Resblur | .960 | .917 | .960 | .926 |

No alternative is best under every condition, so the already completed original 25/25/25/25 formal run was retained. Increasing both sample size and training duration changed the earlier pattern; this does not isolate underfitting as its cause. Differences have not been tested for statistical significance and cannot be declared equivalent or within noise. The larger follow-up contains no clean-only arm and cannot by itself establish augmentation versus no augmentation.
