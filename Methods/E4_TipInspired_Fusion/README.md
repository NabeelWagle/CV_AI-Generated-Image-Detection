# E4 Tip-Adapter-Inspired Cache Fusion

> **For a better view of this README and its diagrams, open Markdown Preview in VS Code.**

| Action | Mac | Windows |
| --- | --- | --- |
| Open Markdown Preview | `⌘ + Shift + V` | `Ctrl + Shift + V` |

## Experiment Workflow

```mermaid
flowchart LR
    A["Frozen E0 CLIP features"] --> H["Logit from the<br/>frozen E0 classifier"]
    A --> K["Sum cache support<br/>from 16 entries per class"]
    H --> L["Original logit +<br/>1 × cache support difference"]
    K --> L
    L --> T["Fixed threshold and<br/>SD v1.4 calibration threshold"]
    T --> O["Test across eight sources<br/>and export results"]
```

## Experiment Parameters

| Item | Value |
|---|---|
| Training | Frozen E0 classifier with inference and evaluation |
| Cache | 16 Real and 16 AI entries |
| Random seed and kernel parameter | 42, β = 5.5 |
| Fusion coefficient | α = 1 |
| Class support | Sum of kernel weights |
| Fusion | Original classifier logit + α × (AI support − Real support) |
| Decision thresholds | Fixed threshold of 0.5 and an accuracy-based threshold from the independent SD v1.4 calibration split |

## Compute and Runtime

| Item | Value |
|---|---|
| Requested resources | 1 GPU (H800 partition in the submission example), 8 CPU cores, 32 GB of RAM, and a 2-hour job limit |
| Observed environment | NVIDIA H800 for CUDA cache queries and CPU inference for the original classifier. PyTorch was configured to use 4 CPU threads. |
| Measured runtime | 30.66 seconds, as measured by the application's `all` stage |

Default requests come from `submit.sbatch`. Check Slurm accounting for the allocated CPU cores, memory, and total job time. The application timing comes from `Project/result/E4_TipInspired_Fusion/stage_all.json`.

## Full Run Results

The full run is complete. Its results are stored locally in `Project/result/E4_TipInspired_Fusion/` and archived on GitHub in `results/E4_TipInspired_Fusion/`.

## Reproduction

Upload this standalone E4 package to SuperPOD. It uses the original CLIP features and frozen classifier with the existing images.

**The final protocol adds the weighted cache support difference to the classifier logit.**

```text
z_original = C0(raw_feature)
S_original = [0, z_original]                # [Real, AI]
weight_i = exp(-5.5 * (1 - cosine(query, key_i)))
u_real = sum(weight_i for Real cache items)
u_ai = sum(weight_i for AI cache items)
S_final = [u_real, z_original + u_ai]        # alpha=1
p_final = sigmoid(z_original + u_ai - u_real)
```

Use alpha=1, beta=5.5, and seed=42. The fixed cache includes 16 training entries per class, for 32 total. Class support uses a direct sum over all cache entries. When reporting the cache branch alone, use `p_cache=softmax([u_real,u_ai])[AI]`.

This adaptation uses the first-round binary classifier and builds the cache from unaugmented training features. Alpha scales the cache support difference in the fused logit. See the [Tip-Adapter implementation](https://github.com/gaopengcuhk/Tip-Adapter/blob/main/main_imagenet.py).

**Generated logs, fields, plots, and reports use English. Outputs retain the original paths and report probabilities as uncalibrated model scores.**

### 1. Input Files

The runner needs access to the following files in the first-round `full_20261104_220415/` directory.

- `best.pth`, `training_complete.json`, and `threshold.json` contain the original classifier and its run metadata.
- `config.json`, `identity.json`, `manifest.json`, `test_manifest.json`, and `example_manifest.json`.
- `counts.json`, `clean_test_counts.json`, and `test_deduplication_provenance.json`.
- `predictions.csv`, `calibration_predictions.csv`, `metrics_by_source.csv`, `summary.json`, and `completed.json` support original-branch checks and later comparisons.
- Provide the `index.json` and `.npy` chunks for `features/train/`, `features/validation/`, `features/calibration/`, and all eight `features/test_*/` directories.
- The 48 test images in `example_manifest.json` reproduce the eight original panels. Share the full Datasets directory or provide those 48 images with their original relative paths.

Share the complete first-round results directory to ensure all files are present. The original classifier runs on the CPU using raw features, and cache queries can run on the H800.

Keep the original paths in the first-round manifests and `config.json`. Set the new `image_root` to locate panel images. Prediction CSVs retain the original paths for comparisons across runs.

### 2. Environment and Configuration

Activate the working first-round environment with Python 3.10, torch 2.5.1+cu121, NumPy 1.26.4, Pillow, Matplotlib, and scikit-learn. Use `requirements.txt` as a version reference.

```bash
python -c "import torch,numpy,PIL,matplotlib,sklearn; print(torch.__version__); print('Dependencies available')"
export PYTHON_BIN="$(python -c 'import sys; print(sys.executable)')"
cp config.example.json config.json
```

Replace the `REPLACE_` placeholders in `config.json` with your absolute paths.

| Field | What to enter |
|---|---|
| `baseline_dir` | Complete first-round results directory. A shared read-only directory is supported. |
| `output_dir` | New, dedicated results directory that does not exist at the start of the first run |
| `image_root` | Accessible Datasets root corresponding to `data_root` in the original `config.json` |
| `device` | The default is `cuda`. Explicitly set `cpu` for CPU runs. |
| `cpu_threads` | Default 4, matching the original CPU classifier |

Use a dedicated `output_dir` outside the baseline directory. `experiment.json` fixes the 16 entries per class, alpha=1, beta=5.5, and seed=42. `expected_baseline.json` defines the required baseline identity.

### 3. Submit to SuperPOD

Submit from the extracted package directory.

```bash
sbatch --export=ALL --account=YOUR_ACCOUNT --partition=YOUR_H800_PARTITION submit.sbatch "$PWD/config.json"
```

Use the account and partition from a working H800 job. The default allocation requests 1 GPU, 8 CPU cores, 32 GB of RAM, and a 2-hour limit. The run covers verification, cache queries, calibration, and output generation.

The `all` command runs these steps.

1. Verify the original weights, metadata, 11 feature caches, and fixed panel images. Check for exact content overlap between development and test data.
2. Use `numpy.random.default_rng(42)` to sample without replacement from the original training split. Draw 16 Real entries first, then 16 AI entries. Save the original manifest indices, paths, labels, and hashes.
3. Normalize stored features and queries within the cache branch. The original classifier receives raw features.
4. Compute fused scores on the independent calibration split and verify the original branch against first-round calibration probabilities for every image.
5. Select the fused threshold and lock the original classifier, cache, protocol, and threshold before testing on all eight sources.
6. Check original-branch scores against first-round test predictions image by image and generate compatible metrics and plots.

The run saves scores in atomic blocks of 1,024 queries. Original classifier inference uses batches of 1,024, while the cache computes similarities in batches of 128 queries against 32 keys.

To run stages individually, use the following commands on the appropriate computing resources.

```bash
"$PYTHON_BIN" -u run_experiment.py check --config "$PWD/config.json"
"$PYTHON_BIN" -u run_experiment.py prepare --config "$PWD/config.json"
"$PYTHON_BIN" -u run_experiment.py calibrate --config "$PWD/config.json"
"$PYTHON_BIN" -u run_experiment.py evaluate --config "$PWD/config.json"
```

Run `check` on resources that permit storage and CPU work. It reads and verifies the complete cache. Run `prepare` once, or let `all` prepare a new run automatically.

### 4. Thresholds and Outputs

The primary threshold is 0.5. The new calibrated threshold maximizes accuracy on the original independent SD v1.4 calibration split. Break ties by proximity to 0.5, then by the smaller threshold. Alpha, beta, and cache membership are fixed during threshold selection.

The transfer comparison uses the exact original threshold `0.42988142371177673`. The original classifier weights remain fixed. Evaluate generalization using the unseen-source results.

The output root follows the first-round format.

| File | Contents |
|---|---|
| `predictions.csv` | Original 14 fields in their original order, one row per test image. `p_ai` contains the final sigmoid score. |
| `metrics_by_source.csv` | Original fields with 16 rows across eight sources and two thresholds, default and calibrated |
| `summary.json` | default/calibrated → accuracy/auroc/ap → avg8/unseen7/sd14 |
| `threshold.json`, `calibration_predictions.csv` | New fusion threshold and calibration records |
| `plots/` | 16 figures with the original ROC, precision-recall, and score distribution layouts, plus confusion matrices at both thresholds |
| `panels/` | Eight 2×3 panels using the same 48 images as the first round |
| `experiment_report.md` | English report on the method, results, thresholds, and limitations |
| Configuration, manifest, environment, timing, identity, and completion records | Record the inference-only run and the reused CLIP features |

Additional diagnostic files accompany the main CSVs.

- `branch_scores.csv` records the original logit and probability, `u_real`, `u_ai`, the final logit, the cache-only probability, and the final probability.
- `branch_metrics_by_source.csv` contains 16 rows for the original classifier and cache branch at 0.5.
- `legacy_threshold_metrics_by_source.csv` and `legacy_threshold_summary.json` report the final scores at the original threshold across eight sources.
- `cache_manifest.json`, `cache_keys.npy`, and `cache_labels.npy` identify the 32 sampled training entries.
- `original_head.pth` is a byte-for-byte copy of the original classifier for auditing.
- `original_branch_calibration_check.json` and `original_branch_test_check.json` record per-image probability comparisons with the first round.
- `models_locked.json` records the classifier, cache, protocol, and thresholds fixed before testing.
- `score_chunks/` contains reusable score blocks for resumption and can stay on the server.

The run uses a single fixed cache with seed 42. Outputs contain inference and evaluation artifacts, with one result per setting.

### 5. Resume an Interrupted Run

Completed score blocks are saved atomically, verified, and reused. Incomplete blocks are recomputed. Resume with the same code, configuration, package version, Python environment, device model, and CPU thread count. The runner stops if the locked weights, cache, protocol, or thresholds change.

A normal exit removes `.stage.lock` from the new results root. If Slurm terminates the job and a lock remains, follow these steps.

1. Confirm that the previous job has exited.
2. Remove the stale `.stage.lock` from the new results root.
3. Resubmit the same sbatch command with the original settings.

Preserve prior results, model locks, and verification files. If `prepare` leaves a partial directory, keep it and use a new output directory. Errors are recorded in `failure_STAGE.json`. The runner publishes the full CSV atomically and writes `completed.json` to mark completion.

### 6. Export and Compare Locally

Once the job finishes and no process is writing results, run the following.

```bash
"$PYTHON_BIN" export_results.py --results /absolute/path/E4_results --output /absolute/path/E4_results.tar.gz
```

Download the tar.gz and Slurm logs. The export includes primary results, diagnostics, figures, the 32 cache keys and labels, the original classifier copy, model locks, and calibration records. Duplicate large manifests, `score_chunks/`, and resume files stay on the server.

Extract the files locally and run the comparison entry point below.

```bash
python compare_e4.py \
  --e0 /absolute/path/full_20261104_220415 \
  --e4 /absolute/path/E4_results \
  --output /absolute/path/E4_comparison_new
```

Point arguments to the results roots and choose a new output directory. The comparison requires NumPy, scikit-learn, Matplotlib, and Pillow. Provide E0's full data manifests, original classifier, predictions, metrics, and thresholds.

The comparison recomputes primary, branch, and original-threshold transfer metrics. It checks test images, labels, order, original classifier identity, the fixed seed-42 cache, and the per-image equation `z_final=z_original+u_ai-u_real`. It exports per-source results and differences, avg8/unseen7/sd14/target3 summaries, an English report, and comparison plots. The calibrated comparison uses each method's own threshold.

### 7. Local Verification

```bash
export MPLCONFIGDIR="${TMPDIR:-/tmp}/e4-test-mpl"
python -m unittest discover -s tests -v
python run_experiment.py --help
bash -n submit.sbatch
```

Synthetic tests cover the formula, original-branch raw inputs, fixed sampling, training split membership, frozen weights, error handling, resume equivalence, model locking, calibration, compatible fields, 24 figures, comparison after export, and rejection of invalid results. See `local_verification.json` for the completed checks.

Local checks use synthetic data. The separate full run above provides the H800 and eight-source evaluation results.
