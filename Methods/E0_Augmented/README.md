# E0 online training augmentation handoff

This package contains the E0 augmentation integration and small tests. Run commands
from THIS directory so local integration/ and augmentation/ imports resolve.
Original `Methods/E0_UFD/` and its historical results are unchanged.

Results and checkpoint access instructions:
[Results/With Data Augmentation/E0](../../Results/With%20Data%20Augmentation/E0/README.md).
Read its audit limits before interpreting robustness or resuming caches.

## Required external inputs

- Original audited full_20261104_220415 result directory, including code_snapshot,
  config/identity/manifests, original clean feature caches and reference best.pth.
  The original reference package is NOT copied here. Methods/E0_UFD code alone is
  not a substitute for the fixed archived manifests and cache identities.
- Actual GenImage images at an accessible mapped data root.
- E0-matching UFD source and ViT-L-14.pt, hashes in result provenance.json.
- A passed real CLIP parity summary matching the baseline identity.
- Existing compatible torch/torchvision environment. Reference versions are in
  requirements-reference.txt; do not blindly reinstall a working CUDA environment.

## Checks and training

```bash
python -B -m unittest discover -s tests -v
python -B -m augmentation.smoke_test
python -B -m integration.train_augmented --help
```

Copy integration/e0_full_augmented.example.json to an ignored config.local.json,
fill absolute input/output paths; preserve model=E0, mode=full, CUDA, seed42,
training_feature_cache=memory and approved corruption parameters. It starts a new
head using original initialization; it does not fine-tune the old E0 head.

```bash
python -B -m integration.train_augmented --config "$PWD/config.local.json" --preflight-only
python -B -m integration.train_augmented --config "$PWD/config.local.json" --resume
```

Preflight creates the run directory. Without preflight, omit --resume for a new run.
Validation remains Clean and uses identity-checked original cache features.
Fixed transformed features are memoized IN RAM (~0.9GB for full train); no new
training images/features are written to disk. Both CLIP and source images stay
frozen; original E0 train_arrays handles the linear head, optimizer and selection.
Epoch-boundary last.pth contains optimizer/shuffle/RNG/history for resume. Only
resume after the old writer stops; remove a stale .writer.lock only after that.
Keep code/config/backend/environment identical. A cold resume re-extracts the
in-RAM cache. Epoch-boundary replay may lose work since the last completed epoch.

For Slurm, CV_REPO must point to THIS Methods/E0_Augmented directory, PYTHON_BIN to
the existing interpreter. Supply your actual account/partition/QOS at submission.
The12h template limit is not a verified account entitlement. No automatic submission.

## Clean test and historical robustness replay

```bash
python -B -m integration.evaluate_cached_test --baseline /ABS/original_results \
  --checkpoint /ABS/augmented_run/best.pth --output /ABS/NEW_clean_eval
python -B -m integration.robustness_eval --baseline /ABS/original_results \
  --checkpoint-clean /ABS/original_results/best.pth \
  --checkpoint-aug /ABS/augmented_run/best.pth \
  --ufd-root /ABS/UniversalFakeDetect --clip-weights /ABS/ViT-L-14.pt \
  --image-root /ABS/GenImage --output /ABS/NEW_robust_eval
```

The historical robustness extractor DOES write corrupted feature caches, unlike
training. Its resume does not validate cache provenance; use a fresh dedicated
output and never reuse caches from another configuration. Fallback counts printed
on resume cover newly extracted files only. Existing results are retained as-is.

The original shared runner imports fusion_data as a compatibility dependency;
this handoff supplies no E7 experiment package/jobs/configuration and supports E0
only. Original run source bytes are preserved for verification against provenance.
