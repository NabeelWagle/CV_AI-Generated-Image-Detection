# Experiment results

The reports include per-source metrics at the fixed and calibrated thresholds, summary tables, and evaluation figures. The [dataset notes](../../Datasets/README.md) describe the common test exclusions.

Each prediction CSV contains one row per test image. The `default_confidence` and `calibrated_confidence` columns give the score assigned to the predicted class under the corresponding decision threshold. Image paths are relative to the dataset root.

| Experiment | Report | Per-image predictions |
| --- | --- | --- |
| E0 | [View report](E0_UFD/README.md) | [CSV](E0_UFD/predictions.csv) |
| E3 | [View report](E3_GFRE_MLP/README.md) | [CSV](E3_GFRE_MLP/predictions.csv) |
| E4 | [View report](E4_TipInspired_Fusion/README.md) | [CSV](E4_TipInspired_Fusion/predictions.csv) |
| E5 | [View report](E5_TipInspired_Alpha3over7/README.md) | [CSV](E5_TipInspired_Alpha3over7/predictions.csv) |
| E6 | [View report](E6_TipInspired_128shot/README.md) | [CSV](E6_TipInspired_128shot/predictions.csv) |
| E7-B | [View report](E7-B_Random_Patches/README.md) | [CSV](E7-B_Random_Patches/predictions.csv) |
