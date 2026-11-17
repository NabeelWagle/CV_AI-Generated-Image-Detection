# E7-B Random Patches

## Experiment Workflow

```mermaid
flowchart LR
    X["Original image"] --> P["Sample four fixed random patches<br/>using the split and row index"]
    P --> S["Resize to 256 × 256, normalize,<br/>and apply the fixed SRM filter"]
    S --> R["Two independent ResNet-50 encoders"]
    R --> M["Average four patch embeddings<br/>to obtain 2048 features"]
    X --> C["Cached whole-image embeddings<br/>from frozen CLIP, 768 dimensions"]
    C --> F["Concatenate into 2816 features"]
    M --> F
    F --> L["Linear 2816 → 1"]
    L --> T["Fixed threshold and<br/>SD v1.4 calibration threshold"]
    T --> O["Test across eight sources<br/>and export results"]
```

## Experiment Parameters

| Item | Value |
|---|---|
| Training data | Full original E0 training split with 291,508 images and no data augmentation |
| Training | 50 epochs, seed 42, BF16, microbatch size 8, and 4 gradient accumulation steps |
| Optimization | AdamW, learning rate 5e-4, weight decay 0.01, and BCEWithLogitsLoss |
| Patches | Sample four fixed random patches per image using the split and row index. Use a 32 × 32 window with stride 16, then resize patches to 256 × 256. |
| Local encoders | Two independent ResNet-50 encoders initialized with official ImageNet-1K V1 weights. Average the four patch embeddings equally. |
| Local branch input | Normalize patches, then apply the fixed SRM filter. |
| Linear head | Concatenate the 768-dimensional CLIP embedding and 2048-dimensional local embedding, then apply a 2816 → 1 linear head. |
| Model selection | Checkpoint with the lowest validation BCE |
| Decision thresholds | Fixed threshold of 0.5 and an accuracy-based threshold from the independent SD v1.4 calibration split |

## Compute and Runtime

| Item | Value |
|---|---|
| Requested resources | GPU job with 1 H800, 8 CPU cores, 32 GB of RAM, and a 12-hour time limit. Random patch preprocessing requests 8 CPU cores and 32 GB of RAM. |
| Observed resources | 1 NVIDIA H800 with CUDA 12.1. Actual CPU allocation and peak RAM usage remain unverified. |
| Measured runtime | Training and validation: 50,890.09 s (14 h 8 min 10.09 s), summed across the 50 recorded epoch intervals. Resumed epochs record only the invocation that completed them. Test evaluation: 119.02 s (1 min 59.02 s). Preprocessing, calibration, and total Slurm wall time remain unverified. |

When archiving results, retain `training_complete.json`, `training_history.csv`, `evaluation_timing.json`, and all Slurm job logs.

## Full Run Results

Full-run results are pending collection from SuperPOD or the person running the experiment. The GitHub results directory is `results/E7-B_Random_Patches/`.

## Reproduction

E7-B builds a fixed cache of random patches from the original images. Training uses first-round frozen CLIP features, SRM, and two ResNet-50 encoders. The existing full E7 results serve as the reference for the final comparison.

### Environment and Inputs

Enter the experiment source directory. The full E7 run used PyTorch 2.5.1, torchvision 0.20.1, and CUDA 12.1. Use the same SuperPOD environment if available. See `requirements.txt` for dependencies.

```bash
export PYTHON_BIN="$(command -v python)"
"$PYTHON_BIN" -c 'import torch,torchvision,numpy,scipy,PIL,sklearn,matplotlib; print(torch.__version__,torchvision.__version__,torch.version.cuda)'
E0='/absolute/path/full_20261104_220415'
IMAGES='/absolute/path/Datasets'
WORK='/absolute/path/E7_ablation_runs'
E7_ARCHIVE='/absolute/path/E7_AIDE_CLIP_Fusion_Results_20261114.tar.gz'
CPU_PARTITION='YOUR_CPU_PARTITION'
H800_PARTITION='YOUR_H800_PARTITION'
ACCOUNT='YOUR_ACCOUNT'
mkdir -p "$WORK" pretrained
```

If you have the verified November 14, 2026 E7 archive, extract the official initialization weights from it.

```bash
tar -xOzf "$E7_ARCHIVE" \
  E7_AIDE_CLIP_Fusion_deployment_20261113/code/E7_AIDE_CLIP_Fusion/pretrained/resnet50-0676ba61.pth \
  > pretrained/resnet50-0676ba61.pth
```

Run `bash prepare_weights.sh` to verify the full SHA-256 hash of an existing weights file or download it from the official source. The training entry point checks the hash again. If the cluster has no internet access, download the file on a connected machine and upload it. All four ablations use the same file.

```bash
bash prepare_weights.sh
WEIGHTS="$PWD/pretrained/resnet50-0676ba61.pth"
```

### Build the Random Patch Cache and Train

`E0` points to the first-round results directory, which must contain `features/`. Set `IMAGES` to the original image root and keep the relative paths from the original manifest. Reuse the official weights from the full E7 results archive. E7-B builds its patch cache directly from the images.

E7-B uses E7's 32 × 32 sliding window, stride 16, and edge-replication padding. For each image, sample four patches without replacement using `default_rng([42, split_id, row_index])`. Send the first two patches to the first encoder and the remaining two to the second. Reuse the same coordinates across all 50 epochs.

Use the following commands on your SuperPOD account to build the cache, train, and test. You can also build the cache locally with Python if you have all original images, the same preprocessing environment, and enough disk space. Upload the complete cache directory afterward. The full training run requires one H800 with BF16 support.

```bash
RANDOM_CACHE="$WORK/random_cache"
sbatch --export=ALL --account="$ACCOUNT" --partition="$CPU_PARTITION" submit_cpu.sbatch \
  --e0 "$E0" --image-root "$IMAGES" --output "$RANDOM_CACHE"
# Submit after the CPU job finishes and writes prepared.json.
sbatch --export=ALL --account="$ACCOUNT" --partition="$H800_PARTITION" submit_gpu.sbatch E7-B \
  --e0 "$E0" --image-root "$IMAGES" --patch-cache "$RANDOM_CACHE" \
  --resnet-weights "$WEIGHTS" --output "$WORK/E7-B"
```

To build the cache locally, use the following command.

```bash
"$PYTHON_BIN" prepare_cache.py --method random \
  --e0 "$E0" --image-root "$IMAGES" --output "$RANDOM_CACHE"
```

### Summarize E0, E7, and the Four Ablations

Place the three `results/` directories from your teammate under the corresponding E7-A, E7-C, and E7-D directories in `ACD_RESULTS`. Point `E7_RESULTS` to the inner `results/results/` directory in the original archive. You can run the summary locally on the CPU with a compatible Python environment.

```bash
E7_RESULTS='/absolute/path/E7_AIDE_CLIP_Fusion_deployment_20261113/results/results'
ACD_RESULTS='/absolute/path/teammate_ablation_results'
"$PYTHON_BIN" summarize.py --e0 "$E0" --e7 "$E7_RESULTS" \
  --e7-a "$ACD_RESULTS/E7-A/results" --e7-b "$WORK/E7-B/results" \
  --e7-c "$ACD_RESULTS/E7-C/results" --e7-d "$ACD_RESULTS/E7-D/results" \
  --output "$WORK/summary"
```

The summary verifies the test image order across all six runs, recomputes the metrics, and reports how each ablation differs from full E7.

### Training and Outputs

Each ablation uses the full first-round training split of 291,508 images for 50 epochs on one H800, with BF16, seed 42, microbatch size 8, 4 gradient accumulation steps, AdamW (learning rate 5e-4 and weight decay 0.01), and BCEWithLogitsLoss. Data augmentation is disabled. For the final group of 8 + 8 + 4 samples, divide the summed loss by 20 before the update. Select the checkpoint with the lowest original validation BCE and break ties by choosing the earlier epoch.

The GPU job trains, selects a threshold on the original independent SD v1.4 calibration split, and locks the model and threshold before testing. Calibration maximizes accuracy. Break ties by proximity to 0.5, then by the smaller threshold. The default time limit is 12 hours. Use `sbatch --time=...` to adjust it to your partition's limits. Training saves `last.pth` every 500 optimization steps and at the end of each epoch. Resubmit the original command to resume after the job ends or is interrupted. Patch preprocessing resumes in blocks of 512 images.

Each `results/` directory contains the 14-field predictions table, the 16-row metrics table, summary JSON, plots in the original layout, eight fixed example panels, training and calibration records, ROC results, and a completion marker.
