# E6 Larger Per-Class Cache

> **For a better view of this README and its diagrams, open Markdown Preview in VS Code.**

| Action | Mac | Windows |
| --- | --- | --- |
| Open Markdown Preview | `⌘ + Shift + V` | `Ctrl + Shift + V` |

## Experiment Workflow

```mermaid
flowchart LR
    H["Original logit z₀ from the<br/>frozen E0 classifier"] --> F["Fused logit<br/>z₀ + 3/7 × Δcache"]
    K["Cache branch<br/>Keep 16 entries and sample 112 more per class<br/>Recompute weights and take the mean × 16"] --> D["Δcache = AI support − Real support"]
    D --> F
    F --> P["Sigmoid gives the AI score"]
    P --> T["Evaluate eight sources at 0.5 and at the<br/>independent SD v1.4 calibration threshold"]
```

At test time, the main branch reads the original E0 logit from E5's per-image records. The cache branch queries the enlarged cache with E0 test features. New cache entries come from E0 training features.

## Experiment Parameters

| Item | Value |
|---|---|
| Training | Frozen E0 classifier with inference and evaluation |
| Cache | 128 entries per class, with 16 retained from E4 and 112 added |
| Random seed and kernel parameter | 42, β = 5.5 |
| Fusion coefficient | α = 3/7 |
| Class support | Mean kernel weight × 16 |
| Fusion | Original classifier logit + α × (AI support − Real support) |
| Decision thresholds | Fixed threshold of 0.5 and an accuracy-based threshold from the independent SD v1.4 calibration split |

## Compute and Runtime

| Item | Value |
|---|---|
| Requested resources | 4 CPU cores, 16 GB of RAM, and a 2-hour job limit |
| Observed environment | CPU. The application configured PyTorch to use 4 CPU threads. |
| Measured runtime | 28.07 seconds, as measured by the application |

Default requests come from `submit.sbatch`. Check Slurm accounting for the allocated CPU cores, memory, and total job time. The application timing comes from `Project/result/E6_TipInspired_128shot/timing.json`.

## Full Run Results

The full run is complete. Its results are stored locally in `Project/result/E6_TipInspired_128shot/` and archived on GitHub in `results/E6_TipInspired_128shot/`.

## Reproduction

E6 retains the 32 E5 cache entries. It uses `numpy.random.default_rng(42)` to sample 112 additional entries per class without replacement from the original training split, processing Real first and then AI. The output records original manifest row numbers, image identities, labels, and retention flags.

Class support is the mean kernel weight for the class multiplied by 16. The kernel parameter is beta=5.5 and the fusion coefficient is alpha=3/7. With the original 16 entries per class, this equals E5's sum of kernel weights. Testing reuses E5's original classifier logits and uses first-round features to compute support from the enlarged cache. Independent calibration uses the original frozen classifier and the first-round SD v1.4 calibration features.

### Inputs and Run

Use a working Python environment with PyTorch, NumPy, scikit-learn, Pillow, and Matplotlib. See `requirements.txt` for version references. From the extracted package directory, run the following command.

```bash
python run_experiment.py \
  --e0 '/absolute/path/full_20261104_220415' \
  --e4 '/absolute/path/E4_results' \
  --e5 '/absolute/path/E5_results' \
  --image-root '/absolute/path/Datasets' \
  --output '/absolute/path/E6_results'
```

- `--e0` points to the complete first-round results, including training and calibration feature chunks and test chunks for all eight sources.
- `--e4` points to the completed E4 results or an extracted results export. E6 uses the 32 locked cache entries and the branch records.
- `--e5` points to the completed E5 results root, which contains `branch_scores.csv`, predictions, identity records, and the completion marker.
- `--image-root` points to the original example image root. The runner uses the 48 images from the first-round manifest to create eight panels.
- `--output` points to a new directory outside the inputs.

On SuperPOD, activate the environment and export `PYTHON_BIN` as the absolute path to its Python interpreter. Replace `python run_experiment.py` in the command above with `sbatch --export=ALL --account=YOUR_ACCOUNT --partition=YOUR_CPU_PARTITION submit.sbatch` and keep the remaining arguments. The default request is 4 CPU cores, 16 GB of RAM, and 2 hours. Use your assigned CPU partition and account.

### Outputs

- `predictions.csv` keeps the original 14 fields. `metrics_by_source.csv` keeps two rows per source across eight sources. The default threshold is 0.5, and the second threshold maximizes accuracy on the independent SD v1.4 calibration split.
- `comparison_by_source.csv` and `comparison_summary.csv` give per-source and group comparisons of E0, E5, and E6.
- `roc_diagnostics_by_source.csv` records AUROC, the highest attainable AI recall at a real-image FPR of at most 5%, the observed FPR, the threshold, and counts. Equal scores cross the threshold together. If several points achieve the highest recall, choose the lowest FPR and then the highest threshold. This threshold is used for ROC diagnostics.
- `roc_diagnostics_summary.csv` gives macro averages for avg8, unseen7, SD v1.4, and ADM/VQDM/BigGAN. The English report also lists ADM separately.
- `cache_manifest.json`, the key and label arrays, `branch_scores.csv`, and `identity.json` record sampling and score provenance. Outputs also include the original plot layouts, calibration predictions, runtime, and a completion marker.

Results are written to a temporary sibling directory and published after metric recomputation passes. Rerun the same command after an interruption. The experiment uses one fixed draw. Use AUROC and recall at the fixed false-positive-rate limit on the same test images to assess the larger cache.
