# E5 Cache Fusion Coefficient Ablation

> **For a better view of this README and its diagrams, open Markdown Preview in VS Code.**

| Action | Mac | Windows |
| --- | --- | --- |
| Open Markdown Preview | `⌘ + Shift + V` | `Ctrl + Shift + V` |

## Experiment Workflow

```mermaid
flowchart LR
    H["Original logit z₀ from the<br/>frozen E0 classifier"] --> F["Fused logit<br/>z₀ + 3/7 × Δcache"]
    K["Cache branch<br/>Reuse E4 kernel weight sums<br/>from 16 entries per class"] --> D["Δcache = AI support − Real support"]
    D --> F
    F --> P["Sigmoid gives the AI score"]
    P --> T["Evaluate eight sources at 0.5 and at the<br/>independent SD v1.4 calibration threshold"]
```

At test time, both branch scores come from the E4 per-image records.

## Experiment Parameters

| Item | Value |
|---|---|
| Training | Frozen E0 classifier with inference and evaluation |
| Cache | 16 Real and 16 AI entries |
| Random seed and kernel parameter | 42, β = 5.5 |
| Fusion coefficient | α = 3/7 |
| Class support | Sum of kernel weights |
| Fusion | Original classifier logit + α × (AI support − Real support) |
| Decision thresholds | Fixed threshold of 0.5 and an accuracy-based threshold from the independent SD v1.4 calibration split |

## Compute and Runtime

| Item | Value |
|---|---|
| Requested resources | 4 CPU cores, 16 GB of RAM, and a 1-hour job limit |
| Observed environment | CPU with verified E4 score blocks reused for calibration |
| Measured runtime | 24.00 seconds, as measured by the application |

Default requests come from `submit.sbatch`. Check Slurm accounting for the allocated CPU cores, memory, and total job time. The application timing comes from `Project/result/E5_TipInspired_Alpha3over7/timing.json`.

## Full Run Results

The full run is complete. Its results are stored locally in `Project/result/E5_TipInspired_Alpha3over7/` and archived on GitHub in `results/E5_TipInspired_Alpha3over7/`.

## Reproduction

E5 uses `sigmoid(z_original + (3/7) * (u_ai - u_real))`. It reuses E4's original classifier, seed=42, beta=5.5, and 16 cache entries for each of Real and AI. The package computes E5 from the completed E4 per-image scores and compares E0, E4, and E5 on the same test manifest.

### Inputs

- `--e0` points to the complete first-round results directory, `full_20261104_220415`.
- `--e4` points to the completed E4 results root. Use the original server directory or an extracted `export_results.py` archive. It must contain `branch_scores.csv`, calibration records, lock files, the cache, and the completion marker.
- `--image-root` points to the Datasets root. The runner uses the 48 images from the first-round example manifest to generate panels.
- `--output` points to a new results directory outside both inputs.

The runner reuses complete E4 calibration score blocks when available. For exports without those blocks, it recomputes the calibration branches on the CPU from first-round calibration features and the locked E4 cache. It verifies that the E0 and E4 calibration scores can be reproduced within tolerance, then selects the E5 threshold using the first-round rule. The default threshold is 0.5. A separate transfer evaluation uses the exact first-round threshold of 0.42988142371177673.

### Run

Use the working first-round Python environment. See `requirements.txt` for dependencies. PyTorch supports CPU recomputation when calibration score blocks are absent. With the inputs available locally, run the following from the package directory.

```bash
python run_experiment.py \
  --e0 '/absolute/path/full_20261104_220415' \
  --e4 '/absolute/path/E4_results' \
  --image-root '/absolute/path/Datasets' \
  --output '/absolute/path/E5_results'
```

On SuperPOD, set `PYTHON_BIN` to the absolute path of Python in the active environment. From the package directory, replace `python run_experiment.py` in the command above with `sbatch --export=ALL --account=YOUR_ACCOUNT --partition=YOUR_CPU_PARTITION submit.sbatch` and keep the four arguments. Use your assigned CPU partition and account. Once the job finishes, download the entire E5 output directory, including the comparison.

### Outputs

- `predictions.csv` keeps the original 14 fields in order. The primary metrics table keeps 16 rows across eight sources and two thresholds. The output also includes the original summary format, 16 plots, and eight panels using the same images.
- `branch_scores.csv` keeps the E4 branch and fusion scores and adds `z_e5` and `p_e5`.
- `comparison_by_source.csv` and `comparison_summary.csv` give per-source and group metrics for E0, E4, and E5.
- `decision_flips_by_source.csv` and `decision_flips_summary.csv` count changed decisions, corrections, and new errors at the shared 0.5 threshold. Summary counts are summed across sources.
- `e4_reversals_by_source.csv` and `e4_reversals_summary.csv` count E4 errors corrected by E5, E4 corrections lost in E5, and new changes relative to E0.
- `threshold.json`, `calibration_predictions.csv`, `legacy_threshold_metrics_by_source.csv`, `experiment_report.md`, and the identity, environment, timing, and completion records document calibration and audit details.

Results are written to a temporary sibling directory and published after metric checks pass. After an interruption, rerun the same command. The runner requires a fresh output directory. Generated results and reports use English.
