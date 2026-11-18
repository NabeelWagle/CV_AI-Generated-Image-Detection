# E2 GFRE Reconstruction Residuals and a Linear Head

## Experiment Workflow

```mermaid
flowchart LR
    X["Frozen CLIP features, 768 dimensions"] --> AE["Autoencoder fitted on generated training images"]
    X --> R["abs(f - AE(f))"]
    AE --> R
    R --> H["Linear 768 → 1"]
    H --> S["AI-generated image score"]
    S --> T["Fixed and SD v1.4 calibration thresholds"]
    T --> O["Evaluation across eight sources"]
```

## Experiment Parameters

| Item | Value |
|---|---|
| Data splits | Original E0 training, validation, calibration and deduplicated test splits |
| Training seeds | 42, 43, 44 |
| Classifier input | 768-dimensional absolute reconstruction residuals |
| Classifier | Linear 768 → 1 |
| Optimizer | AdamW, learning rate 1e-4, weight decay 0, batch size 256 |
| Model selection | Lowest validation BCE, up to 50 epochs, patience 5, min_delta 1e-4 |
| Thresholds | 0.5 and independent SD v1.4 calibration accuracy optimum |
| Images | Original images, augmentation disabled |

The autoencoder uses 768 → 512 → 256 → 512 → 768, hidden ReLU layers and a linear output. Fit on generated training images with Adam, learning rate 1e-4, batch size 512 and mean L1 loss. Select using generated validation images, up to 50 epochs, patience 5 and min_delta 1e-5. Freeze it before classifier training.

## Compute and Runtime

The submission script requests 1 GPU, 8 CPU cores, 32 GB RAM and a 4-hour limit. The reproduction example selects the H800 partition. Actual stage timing is recorded by each run.

## Reproduction

### 1. Uploads and Dependencies

Upload the full package directory to SuperPOD. The code archive contains the implementation. The runner also needs read access to the following files in the first-round `full_20261104_220415/` directory.

```text
config.json
identity.json
manifest.json
test_manifest.json
example_manifest.json
counts.json
clean_test_counts.json
test_deduplication_provenance.json
features/
  train/          # index.json and all completed .npy chunks
  validation/
  calibration/
  test_Midjourney/
  test_SD_v1.4/
  test_SD_v1.5/
  test_ADM/
  test_GLIDE/
  test_Wukong/
  test_VQDM/
  test_BigGAN/
```

Share the complete first-round results directory to ensure all feature files are present. If `excluded_training_images.json`, `excluded_test_images.json`, or `excluded_test_overlaps.csv` are available, the runner copies them into the new results as audit records.

The eight original panels use the 48 test images listed in `example_manifest.json`. Share the full Datasets directory or provide these 48 images in their original subdirectories relative to `data_root`. Training and metric computation use the cached features.

The runner uses first-round features after checking their identity, order, shape, finite values, and SHA256 hashes. Keep the original manifest paths and set `image_root` to locate panel images. Prediction CSVs retain the original image paths so results can be compared across machines.

The first-round splits contain 291,508 training images, 16,193 validation images, and 16,193 calibration images. The deduplicated test set contains 99,879 images from eight sources. The runner checks the expected metadata and cache identities and stops on mismatched or incomplete inputs.

### 2. Environment

Activate the working first-round environment with Python 3.10, torch 2.5.1+cu121, NumPy 1.26.4, Pillow, Matplotlib, and scikit-learn. Use `requirements.txt` as a version reference. If the existing CUDA PyTorch installation works, install only the dependencies you need.

```bash
python -m pip install 'Pillow>=9.1' 'matplotlib>=3.7' 'scikit-learn>=1.3,<1.7'
python -c "import torch,numpy,PIL,matplotlib,sklearn; print(torch.__version__); print('Dependencies available')"
export PYTHON_BIN="$(python -c 'import sys; print(sys.executable)')"
```

CUDA may be unavailable during CPU stages. Run the full `all` stage in a GPU allocation. The configured `device=cuda` requires a CUDA device. For resumption, use the same package and Python environment, device model, and CPU thread count. The runner records the environment and autoencoder weight identity to document potential floating-point differences across systems.

### 3. Configuration

Run the following from the package directory.

```bash
cp config.example.json config.json
```

Replace the `REPLACE_` placeholders in `config.json` with your absolute paths.

| Field | What to enter |
|---|---|
| `baseline_dir` | Complete first-round results directory. A shared read-only directory is supported. |
| `output_dir` | New, dedicated results directory that does not exist at the start of the first run |
| `image_root` | Accessible Datasets root corresponding to `data_root` in the first-round `config.json` |
| `device` | Use `cuda` for the full run. Explicitly select `cpu` for local or CPU validation. |
| `cpu_threads` | Default 4 |

Use a dedicated `output_dir` outside the baseline directory. `experiment.json` fixes the training settings, seeds, and architecture. `expected_baseline.json` defines the required baseline identity.

### 4. Submit a Run

Submit from the package directory using the account and H800 partition from a working job.

```bash
sbatch --export=ALL --account=YOUR_ACCOUNT --partition=YOUR_H800_PARTITION submit.sbatch "$PWD/config.json"
```

The default allocation requests 1 GPU, 8 CPU cores, 32 GB of RAM, and a 4-hour limit. Select the H800 through the assigned partition and account. The log records the GPU used. If your partition has a shorter limit, adjust `#SBATCH --time` and resume using the instructions below.

The submission runs these steps.

1. Check the fixed first-round manifests, 11 feature caches, development/test deduplication, and 48 panel images.
2. Save code and configuration snapshots and prepare the three seed directories.
3. Train the autoencoder and linear classifier separately. The autoencoder uses generated training images, while the classifier uses the full original training split.
4. After all three classifiers finish training, choose a separate threshold for each classifier on the independent calibration split.
5. Write `models_locked.json` to lock all models and thresholds before testing on the eight sources.
6. Export first-round-compatible results for each seed and write the root `completed.json`.

Keep the E1, E2, and E3 settings fixed after testing. Use the SD v1.4 validation loss for checkpoint selection within a run and evaluate generalization on the unseen sources.

To run stages individually, use the following commands on the appropriate computing resources.

```bash
"$PYTHON_BIN" -u run_experiment.py check --config "$PWD/config.json"
"$PYTHON_BIN" -u run_experiment.py prepare --config "$PWD/config.json"
"$PYTHON_BIN" -u run_experiment.py train --config "$PWD/config.json"
"$PYTHON_BIN" -u run_experiment.py calibrate --config "$PWD/config.json"
"$PYTHON_BIN" -u run_experiment.py evaluate --config "$PWD/config.json"
```

Run `check` on resources that permit storage and CPU work. It reads and verifies the complete cache. Run `prepare` once, or let `all` prepare a new run automatically. Once the models are locked, continue with `evaluate` or `all`.

### 5. Resume an Interrupted Run

Each completed epoch atomically saves the resume state, optimizer, shuffle state, and Python, NumPy, torch, and CUDA random states. An incomplete epoch restarts from the last completed epoch. Resume the autoencoder and classifier separately. When rerun, `all` verifies completion markers and skips already evaluated seeds.

A normal exit removes `.stage.lock`. If Slurm terminated the job and a lock remains, follow these steps.

1. Confirm in the scheduler that the previous job for this experiment has fully exited.
2. Remove only the stale `.stage.lock` from the **new results root**. Keep prior results and checkpoints.
3. Resubmit the same sbatch command with the original code, configuration, and environment.

Use one job per results directory. If the code, input identity, device, or environment changes, restore the previous setup or start in a new output directory. See `failure_STAGE.json` for errors. The test prediction CSV is published atomically after the complete file is written.

### 6. Outputs and Retrieval

The root contains configuration, code identity, `experiment_matrix.json`, `cache_reuse.json`, `models_locked.json`, stage environment and timing records, and `completed.json`. Each of `seed_42`, `seed_43`, and `seed_44` contains the following.

- `predictions.csv` has the original 14 fields and one row per test image.
- `metrics_by_source.csv` has the original field order and 16 rows, with two thresholds per source and AI as the positive class.
- `summary.json` groups default and calibrated results by accuracy, AUROC, and AP for avg8, unseen7, and sd14.
- `training_history.csv` and `training_curves.png` record classifier BCE and training and validation accuracy, AUROC, and AP.
- `threshold.json` and `calibration_predictions.csv` record the independently selected threshold and the identity of its inputs.
- `best.pth` contains the classifier and frozen autoencoder state. Load it with the package loader. `last.pth` contains the resume state.
- `plots/` contains 16 figures covering ROC, precision-recall, score distributions, and confusion matrices at both thresholds.
- `panels/` contains eight fixed 2×3 panels with three real and three fake images per source, matching the first round.
- `experiment_report.md` documents the method, results, error cases, and limitations. The run also saves identity, split, audit, environment, and completion records.
- Autoencoder artifacts include `ae_best.pth`, `ae_last.pth`, `ae_training_history.csv`, `ae_training_curves.png`, and completion and timing records. The autoencoder L1 and classifier BCE curves are stored separately.

The primary threshold is 0.5. The comparison threshold maximizes accuracy on the SD v1.4 calibration split. Break ties by proximity to 0.5, then by the smaller threshold. Apply that threshold across all sources. AUROC and AP use continuous scores, and source averages use the arithmetic mean. Model probabilities are reported as uncalibrated.

Once the run has finished and no job is writing results, run the following from the source directory.

```bash
"$PYTHON_BIN" export_results.py --results /absolute/path/E2_results --output /absolute/path/E2_results.tar.gz
```

Write the new tar.gz file outside the results directory and download it with the Slurm logs. E1 and E2 runners should export their results in the same way. The export contains all seeds, predictions, figures, models, calibration records, and identities needed for comparison. Large duplicate manifests and resume checkpoints stay on the server. Share the full export.

Extract the E1, E2, and E3 result archives locally, then run `compare_results.py` from the parent directory or this package.

```bash
python compare_results.py \
  --e0 /absolute/path/full_20261104_220415 \
  --e1 /absolute/path/E1_results \
  --e2 /absolute/path/E2_results \
  --e3 /absolute/path/E3_results \
  --output /absolute/path/comparison_new
```

The comparison runs with NumPy, Matplotlib, and scikit-learn on CPU. It recomputes metrics and rejects mismatched test identities. E0 has one run at seed 42, so standard deviation is omitted. E3 is the prespecified primary method, and the comparison includes the fixed set of seeds.

### 7. Local Verification

```bash
export MPLCONFIGDIR="${TMPDIR:-/tmp}/gfre-test-mpl"
python -m unittest discover -s tests -v
python run_experiment.py --help
bash -n submit.sbatch
```

Local tests use small synthetic feature and image samples to cover three model combinations, generated-only autoencoder fitting, freezing, L1 loss, resume equivalence, early stopping, model locking, calibration, eight-source outputs, export, and local comparison. They shorten training only within the test harness. The formal settings remain in `experiment.json`. The tests run independently of other experiment packages.

The local checks use synthetic data. Full reproduction requires the original baseline inputs and a GPU allocation.
