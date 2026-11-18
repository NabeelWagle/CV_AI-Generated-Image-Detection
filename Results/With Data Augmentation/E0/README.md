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
AUROC/AP do not improve despite improved fixed-threshold accuracy; see JSON.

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

## Audit limits

Training audit307,701 rows (including validation),596 training fallbacks, checkpoint
identity, code hashes, validation16,193 and clean test99,879 predictions passed local
acceptance. Robustness64 CSV rows and JSON summaries agree internally; corrupted
features were not independently re-extracted/recomputed during acceptance.
The historical176 test-resolution fallbacks lack per-image audit in the received
bundle. Current cache resume checks only filenames and does not bind cache files
to source/configuration. Keep the historical caches; do not mix runs or report the
cache provenance as independently verified. Test-time Clean fallback differs from
the older pretrained reference's rejected-small-image protocol.
Full wall-clock runtime is unavailable; the11.72s completion invocation is not total
training time. Pillow12.2.0 here differs from original E0's12.3.0; preprocessing
parity gates passed on small samples, not an all-image cross-version equivalence proof.

No raw images, weights, feature caches, full predictions or original reference
packages are stored in this Git folder. Code and commands: [E0 integration](../../../Methods/E0_Augmented/README.md).

CSV line endings are normalized to LF for Git; numeric values are unchanged.
