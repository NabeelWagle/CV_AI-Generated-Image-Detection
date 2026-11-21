# E0 + Augmentation results

Completed SD v1.4 training: 291,508 train / 16,193 clean validation; seed42,
50 completed epochs, best epoch50 selected by minimum validation BCE. The original
protocol retains patience5/min_delta1e-4; it did not stop early in this run.

Fixed per-image policy: Clean/JPEG65 (subsampling2)/resolution112 bicubic down/up
restore/Pillow blur radius3, each probability25%. The sample's root-relative path
and seed determine its condition. Assigned resolution on images below112 in either
axis executes an explicitly audited Clean fallback. Training fallback count596.
No samples removed or resampled. Validation stays Clean. Label nature=0, ai=1.

| Condition | Original E0 accuracy | E0+Aug accuracy | Difference (percentage points) |
|---|---:|---:|---:|
| Clean | 78.8115% | 78.0735% | -0.7380 |
| JPEG | 63.1346% | 73.6281% | +10.4935 |
| Resolution | 65.0218% | 75.4791% | +10.4573 |
| Blur | 73.5244% | 71.5626% | -1.9618 |

These are arithmetic macro averages over eight generators at score_ai >=0.5,
using the audited99,879-image test manifest. Models use the same features for each
condition. Main metrics are accuracy/AUROC/AP. This is one seed, not statistical
significance or evidence of improvement for every generator/metric. Resolution
AUROC/AP do not improve despite improved fixed-threshold accuracy; see historical_robustness/robustness_summary.json.

Validation accuracy0.9670228, AUROC0.9956389, AP0.9953837. Validation and clean test
metrics were independently recomputed from received per-image predictions.
Checkpoint hash, source identities, environment and policy are in provenance.json.

## Access for Qingnan

The following are currently in yhuangkg's SuperPOD account; these paths document
location, NOT shared access permission. Ask the owner for an accessible copy if
needed. No public/shared download URL has been established yet.

- Checkpoint: `/home/yhuangkg/CV-Project/e0_runs/e0_full_aug/best.pth`
- Validation predictions: same directory, `validation_predictions.csv`.
- Clean test predictions: `/home/yhuangkg/CV-Project/e0_runs/e0_full_aug_eval/test_predictions.csv`
- Training audit: `/home/yhuangkg/CV-Project/e0_runs/e0_full_aug/input_audit.csv`
- Robustness caches: `/home/yhuangkg/CV-Project/e0_runs/e0_robustness_eval/corrupted_features/`

best.pth is a plain Linear(768,1) state_dict, not a full CLIP checkpoint.
Load using torch.load(...,map_location='cpu',weights_only=True), load_state_dict,
eval; score_ai=sigmoid(head(raw_float32_clip_features)), prediction=score_ai>=0.5.
Do not reuse the original E0 calibrated threshold0.429881 for this new head.

## Published file layout and evaluation provenance

summary.json and metrics_by_source.csv are the canonical original clean-test export, with recomputed Precision, Recall, F1 and confusion counts at the fixed threshold. No calibrated result is published for this augmented head. Do not reuse the original E0 calibrated threshold.

robustness/ contains the newer streaming re-evaluation of this same E0+Aug checkpoint performed alongside E7-D evaluation. The new per-image records bind ordered paths, labels and original SHA256 to the fixed test manifest, and record actual corruption, dimensions and fallback reasons. Source metrics were recomputed from those predictions; 176 resolution fallbacks and zero failures were verified. The clean classification decisions match the original clean export. Small numerical score differences can slightly change AUROC/AP; the two exports are not represented as bitwise equal.

historical_robustness/ retains the earlier published tables unchanged. That historical run only checked cache filenames on resume; its received bundle lacked per-image fallback audit and its corrupted features were not independently recomputed at initial acceptance. Use the newer robustness/ tables for the audited E0+Aug condition metrics. Original unaugmented E0 corruption scores in the top comparison remain historical reference results, with their original limitations; the new run does not retrospectively validate those caches.

Training audit (307,701 rows including validation), checkpoint identity and clean predictions passed the original acceptance. Full training wall-clock time is unavailable; completion-invocation time is not total training time. Pillow versions differ across historical runs; parity on selected images is not proof of all-image cross-version equivalence. This is a single-seed experiment, without significance testing.

No raw images, weights, feature caches, full predictions or original reference
packages are stored in this Git folder. Code and commands: [E0 integration](../../../Methods/E0_Augmented/README.md).

CSV line endings are normalized to LF for Git; numeric values are unchanged.
