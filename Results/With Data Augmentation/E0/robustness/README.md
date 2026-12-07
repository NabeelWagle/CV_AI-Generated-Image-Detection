# Audited E0+Aug robustness re-evaluation

Recomputed during the matched E7-D/E0 evaluation: 99,879 images per condition, zero failures, 176 explicit resolution Clean fallbacks. Threshold is 0.5 with >=; AI=1, real=0. Metrics average eight sources equally. Parameters: JPEG65/subsampling2, resolution112 bicubic down/up restoring dimensions, Pillow blur radius3. Transformations precede E0 preprocessing and new frozen CLIP extraction.

The CSV includes Accuracy, Precision, Recall, F1, AUROC, AP, confusion counts, failures and fallbacks, recomputed from external predictions. provenance.json records input identities, hashes and verification. Joint run metadata also includes E7-D identities; only E0 scores are reported here.

The canonical original clean export is one directory above. Clean classification decisions agree exactly; maximum numerical score difference is approximately 4.47e-7, slightly affecting ranking metrics. Historical unaugmented E0 corruption caches were not revalidated by this augmented-head run. Single seed; no significance claim.
