# E7-D with training augmentation

This isolated integration reuses the team's E7-D model and trainer through an explicit `--e7d-root`. Obtain the exact source package used by the run from the model owner; source hashes are checked. The original package, UFD source, images, cached baseline features and pretrained weights are external inputs and are not distributed here. Existing Methods/E7-D_Shared_Encoder remains unchanged. Source hashes can differ across package revisions even when the E7-D computation is equivalent; never bypass an identity check to resume an old run.

## Protocol

Train on 291,508 SD v1.4 images; use 16,193 clean validation images and 16,193 independent calibration images. Evaluate the original deduplicated 99,879-image eight-source test manifest. Frozen CLIP ViT-L/14 produces raw FP32 768-dimensional features without L2 normalization. Preprocessing is RGB → perturbation → whole-image bicubic resize to 224×224 → FP32 /255 → CLIP normalization. The local branch selects four 32×32 DCT patches from that same perturbed RGB image; a shared SRM ResNet-50 pools local features before fusion.

Seed 42 assigns each training image a fixed condition using its relative path: Clean, JPEG quality 65/subsampling 2, resolution 112 with bicubic down/up restoring original dimensions, or Pillow Gaussian blur radius 3, each with probability 25%. Resolution assignments on images with either side below 112 execute explicit Clean fallback. Audit records retain both assigned and executed conditions. Validation is clean. Images are never saved; paired CLIP features and DCT patches are cached for E7-D training.

The original trainer uses AdamW (lr 5e-4, weight decay .01), microbatch 8, accumulation 4, CUDA BF16, seed 42, 50 epochs and minimum validation BCE checkpoint selection. Primary predictions use score >= 0.5. Calibration uses its own held-out split, never test data.

## Run from this directory

Install dependencies in an existing compatible environment; the historical CUDA environment used Python 3.11, torch 2.5.1+cu121, torchvision 0.20.1, numpy 1.26.4 and scikit-learn 1.6.1. Use `python -m integration.e7d_pairs --help`, `python -m integration.e7d_train --help`, `python -m integration.e7d_robustness --help` and `python -m integration.e7d_unaug_robustness --help` for explicit input paths. Pair preparation additionally requires the original E0 augmented run identity and a passed real CLIP parity record. Outputs must be new directories; resume requires matching identities.

1. Prepare full pairs with e7d_pairs, providing baseline, e0-run JSON, image-root, e7d-root, ufd-root, clip-weights, parity-summary, device and output. Omitting selection uses full manifests.
2. Train with e7d_train, supplying cache, e7d-root, resnet-weights, device and output. Use --resume only after the previous writer exits.
3. Evaluate augmented E7-D and E0 heads with e7d_robustness. Evaluate the verified original E7-D checkpoint with e7d_unaug_robustness. Both stream new corrupted-image features and retain audited prediction chunks.

The special e7d_resume wrapper permits only the two historically observed Linux kernel metadata differences; it checks the original runner hash and records actual runtime. It is not general cross-environment checkpoint migration. This publication includes the latest local source; historical hashes in provenance identify code used by each completed run. Do not replace an active server run's code with this publication and expect resume to work.

## Exploratory validation studies

Explicit probability JSON files and e7d_probability_pairs support selected Pilot splits. The latest trainer permits exploratory Pilot budgets up to 15 epochs; full mode remains 50 epochs. make_selection prepares deterministic balanced selections. e7d_pilot_perturbations accepts --arms, --pilot-dir and --validation-per-class; its legacy defaults refer to the original SuperPOD project layout and must be reviewed before use. These exploratory studies were performed after inspection of earlier test results and do not constitute independent confirmation.

## Local checks

Run `python -B -m unittest discover -s tests -v` and `python -B -m augmentation.smoke_test` from this directory. Tests use synthetic images and mock encoders; one optional E0 trainer test requires a private snapshot and is skipped when absent. GPU/full-data reproduction requires the external inputs. No new training or GPU jobs were run during publication.

Results and limitations: [E7-D augmented results](../../Results/With%20Data%20Augmentation/E7-D_Shared_Encoder/README.md).
