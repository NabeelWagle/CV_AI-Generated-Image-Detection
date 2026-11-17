# E0 UFD Baseline with Frozen CLIP Features

## Experiment Workflow

```mermaid
flowchart LR
    I["Image"] --> C["Frozen CLIP ViT-L/14"]
    C --> F["768-dimensional features"]
    F --> L["Linear(768, 1)"]
    L --> S["Sigmoid"]
    S --> O["Real or AI-generated"]
```

## Experiment Parameters

| Item | Value |
|---|---|
| Data splits | Stratified 90% training, 5% validation, and 5% calibration after auditing the original SD v1.4 training set |
| Full-run split sizes | 291,508 training images, 16,193 validation images, and 16,193 calibration images |
| Seed and labels | Seed 42. Real is 0 and AI-generated is 1. |
| Input | Original RGB images resized to 224×224 with bicubic interpolation and standardized with the CLIP channel mean and standard deviation |
| Feature extractor | Frozen CLIP ViT-L/14. Cache 768-dimensional float32 features without L2 normalization. |
| Classifier | `Linear(768, 1)` with 769 trainable parameters. Initialize weights from Normal(0, 0.02) and bias to zero. |
| Optimizer and loss | AdamW, learning rate 1e-4, weight decay 0, betas (0.9, 0.999), and BCEWithLogitsLoss |
| Training and model selection | Batch size 256, up to 50 epochs, patience 5, min_delta 1e-4. Select the checkpoint with the lowest validation BCE. |
| Decision thresholds | Fixed threshold of 0.5 and an accuracy-based threshold selected on the independent SD v1.4 calibration split |

## Compute and Runtime

| Stage | Requested resources and job limit | Recorded application runtime |
|---|---|---:|
| Data preparation | CPU. The package provides a direct command for a CPU allocation. | |
| Batch benchmark | Part of the development extraction job | 232.37 s |
| Development feature extraction | 1 GPU, 8 CPU cores, 32 GB RAM, 12 hours for benchmark and extraction | 1,562.51 s |
| Classifier training | 4 CPU cores, 16 GB RAM, 2 hours for training and calibration | 71.51 s |
| Threshold calibration | Part of the CPU training job | 4.49 s |
| Test feature extraction | 1 GPU, 8 CPU cores, 32 GB RAM, 4 hours for test extraction and evaluation | 580.45 s |
| Test evaluation | Part of the test job. The classifier is evaluated on CPU. | 20.34 s |

The full run used an NVIDIA H800 for feature extraction and selected an extraction batch size of 64. Timings come from the archived `stage_*.json` records and exclude queue time. A preparation timing record is unavailable.

## Full Run Results

The full run completed 50 epochs and selected epoch 50. Its independently selected SD v1.4 threshold was approximately 0.429881. The results are stored in [full_20261104_220415](../ufd_sd14_results/full_20261104_220415/), including predictions for 99,879 test images across Midjourney, SD v1.4, SD v1.5, ADM, GLIDE, Wukong, VQDM, and BigGAN.

The archived evaluation excluded 108 same-label images with exact content overlap across the development and test sets. The policy and exclusions are recorded in [test_deduplication_provenance.json](../ufd_sd14_results/full_20261104_220415/test_deduplication_provenance.json) and [excluded_test_overlaps.csv](../ufd_sd14_results/full_20261104_220415/excluded_test_overlaps.csv). The packaged test runner stops on exact cross-split overlap, so reproduction from the original data requires applying those recorded exclusions to the test inputs before test extraction. Use the archived manifests and feature caches to compare later experiments against this E0 run.

## Reproduction

### 1. Uploads and Dependencies

Upload the `E0_UFD/` directory to SuperPOD and ensure the compute nodes can read the UniversalFakeDetect checkout, the `ViT-L-14.pt` CLIP weights, the SD v1.4 training images, and all eight test image directories.

### 2. Environment

Activate the working SuperPOD environment. The full run used Python 3.10, torch 2.5.1+cu121, torchvision 0.20.1+cu121, NumPy 1.26.4, and setuptools 69.5.1. See `requirements.txt` for the remaining dependencies. Use the same interpreter for the CPU and GPU stages.

```bash
python -c "import torch, torchvision, numpy, PIL, matplotlib, sklearn; print(torch.__version__)"
export PYTHON_BIN="$(python -c 'import sys; print(sys.executable)')"
```

### 3. Configuration

Run from the package directory.

```bash
cp config.example.json config.json
```

| Field | What to enter |
|---|---|
| `data_root` | Absolute path to the Datasets root |
| `sd14_train_dir` and `test_dirs` | Paths relative to `data_root` or absolute paths. Keep all eight test source names. |
| `class_folders` | Names of the real and generated class folders, `nature` and `ai` by default |
| `ufd_repo` and `clip_weights` | Absolute paths to the UniversalFakeDetect checkout and the CLIP weights |
| `output_dir` | New absolute output directory. Replace `REPLACE_WITH_NEW_FULL_RUN_NAME` before starting. |

Preparation audits decoded RGB content, removes same-label exact duplicates and unreadable training images, and stops on conflicting labels. The audited data determines the split sizes in `counts.json`. Preparation records the configuration, sample identities, code, and weight hashes for later stages.

### 4. Submit a Run

Run preparation in a CPU allocation. Submit each subsequent job from the package directory after the previous stage finishes.

```bash
"$PYTHON_BIN" -u run_experiment.py prepare --config "$PWD/config.json"

sbatch --export=ALL --account=YOUR_ACCOUNT --partition=YOUR_H800_PARTITION \
  submit_extract.sbatch "$PWD/config.json"

sbatch --export=ALL --account=YOUR_ACCOUNT --partition=YOUR_CPU_PARTITION \
  submit_cpu.sbatch "$PWD/config.json"

sbatch --export=ALL --account=YOUR_ACCOUNT --partition=YOUR_H800_PARTITION \
  submit_test.sbatch "$PWD/config.json"
```

1. The extraction job benchmarks candidate batch sizes on training images, checks feature consistency and memory use, then extracts train, validation, and calibration features.
2. The CPU job trains the head, selects the checkpoint by validation BCE, and selects the SD v1.4 threshold by calibration accuracy. Ties go to the threshold closest to 0.5 and then to the smaller value.
3. The test job audits the eight test sources after the model and calibration threshold are fixed, extracts their features, and evaluates both decision thresholds. It saves 48 fixed examples as eight panels.

### 5. Resume an Interrupted Run

Extraction validates completed feature chunks before continuing. Classifier training resumes from the last completed epoch in `last.pth`. If a terminated job leaves `.stage.lock` in the output directory, confirm the previous job has ended before removing the stale lock and resubmitting with the original code and configuration. Stage failures are recorded in `failure_STAGE.json`.

### 6. Outputs and Retrieval

- `predictions.csv` contains one row per test image and the original 14 fields for scores and predictions at both thresholds.
- `metrics_by_source.csv` contains 16 rows, one per source and threshold. AUROC and AP use continuous scores. `summary.json` reports arithmetic source averages for avg8, unseen7, and SD v1.4.
- `plots/` and `panels/` contain evaluation plots and the eight fixed 2×3 example panels.
- `best.pth`, `last.pth`, `training_history.csv`, and `training_curves.png` record the selected head, resume state, and training history.
- `threshold.json` and `calibration_predictions.csv` record the decision threshold and calibration scores. The sigmoid scores are uncalibrated probabilities.
- `features/` contains the 11 split caches with chunk indices and checksums. The run also saves manifests, benchmark records, an English report, and `completed.json`.

Keep the full results directory available to later experiments that reuse the E0 features. Download the result tables, plots, report, and Slurm logs for analysis.

## Local Verification

```bash
python -m unittest discover -s tests -v
python run_experiment.py --help
```

The local tests use synthetic images and features. See `local_verification.json` for the recorded checks and the full-run archive for the measured results.
