# E7-A Local Only

## Experiment Workflow

Two independent SRM-based ResNet-50 encoders process high- and low-frequency patches. The classifier uses the pooled local features.

```mermaid
flowchart LR
    I["Original image"] --> D["32×32 patches, stride 16, six-band DCT scoring"]
    D --> P["Two highest and two lowest scoring patches"]
    P --> S["Resize to 256×256, normalize, fixed SRM"]
    S --> R["Independent high/low ResNet-50 encoders"]
    R --> L["Mean-pooled local features, 2048 dimensions"]
    L --> H["Linear 2048 → 1"]
    H --> O["AI score and eight-source evaluation"]
```

## Experiment Parameters

| Item | Value |
|---|---|
| Splits | Original E0 splits, 291,508 training images |
| Seed | 42 |
| Training | 50 epochs, BF16, microbatch 8, gradient accumulation 4 |
| Optimizer | AdamW, learning rate 5e-4, weight decay 0.01 |
| Loss | BCEWithLogitsLoss |
| Model selection | Lowest validation BCE, earliest epoch on ties |
| Augmentation | Disabled |
| Frozen components | CLIP features and SRM filters |
| Initialization | Official ImageNet-1K V1 ResNet-50 weights, verified by full SHA256 |
| Thresholds | 0.5 and independent SD v1.4 calibration accuracy optimum |

The last accumulation group uses its actual image count. Calibration ties are resolved by proximity to 0.5, then by the smaller threshold. The chosen threshold is applied across all eight sources. AUROC and AP use continuous scores.

## Compute and Runtime

The GPU script requests one GPU, 8 CPU cores, 32 GB RAM and a 12-hour limit. Use an H800 allocation. CPU preparation requests 8 CPU cores, 32 GB RAM and a 12-hour limit. Override the time limit with `sbatch --time=...` to match the partition. Run records contain actual stage timings.

## Reproduction

### 1. Inputs and Dependencies

Provide the original `full_20261104_220415` baseline directory and original Datasets root. `expected_baseline.json` defines the required metadata and feature-index identities. Keep the baseline manifests and cached feature chunks available. Preparation checks the original image hashes and binds patches to manifest order and labels. Evaluation reads the original fixed panel images.

The local-only runner reads labels and patches. Rebuilding the shared DCT cache follows the original preparation protocol and requires the baseline inputs.

Use the working SuperPOD environment with PyTorch 2.5.1, torchvision 0.20.1 and CUDA 12.1. Refer to `requirements.txt` for the remaining dependencies.

```bash
export PYTHON_BIN="$(command -v python)"
"$PYTHON_BIN" -c 'import torch,torchvision,numpy,scipy,PIL,sklearn,matplotlib; print(torch.__version__,torchvision.__version__,torch.version.cuda)'
bash prepare_weights.sh
E0='/absolute/path/full_20261104_220415'
IMAGES='/absolute/path/Datasets'
WEIGHTS="$PWD/pretrained/resnet50-0676ba61.pth"
OUT='/absolute/path/E7-A_run'
```

The weight preparation script downloads the official ResNet-50 weights and verifies SHA256. For offline execution, obtain the weights on a connected machine and place them at the same path before running the check.

### 2. Prepare Patches

Use the original E7 run root containing `patch_cache/`, `prepared.json`, `patch_context.json` and `run_identity.json`.

```bash
DCT='/absolute/path/original_E7_run'
```

If rebuilding is required, set `DCT` to a dedicated new cache directory and submit the following CPU job. Wait for it to finish before training.

```bash
sbatch --export=ALL --account=YOUR_ACCOUNT --partition=YOUR_CPU_PARTITION \
  submit_cpu.sbatch --e0 "$E0" --image-root "$IMAGES" --output "$DCT"
```

### 3. Train, Calibrate and Evaluate

Submit from this method directory.

```bash
sbatch --export=ALL --account=YOUR_ACCOUNT --partition=YOUR_H800_PARTITION \
  submit_gpu.sbatch E7-A --e0 "$E0" --image-root "$IMAGES" \
  --patch-cache "$DCT" \
  --resnet-weights "$WEIGHTS" --output "$OUT"
```

The GPU script runs training, calibration and evaluation in order. Use a dedicated output directory for each experiment. Model and calibration identities are locked before testing.

### 4. Resume an Interrupted Run

Training saves `last.pth` every 500 optimizer updates and at each epoch end, including optimizer and random states. After the previous job exits, resubmit the same command with the same source, environment, inputs and output directory. Completed stages are verified. Patch preparation resumes in verified chunks of 512 images.

Use this packaged source to start a fresh run. Source-file identity checks can reject checkpoints created with a different package layout. Resume an existing server run with its original source package.

### 5. Generated Outputs

The run directory contains checkpoints, training history, calibration records and input identities. The `results/` directory contains the 14-field prediction table, 16-row source metrics, summaries, plots, eight fixed example panels and completion checksums. AI-generated images are the positive class. Source averages are arithmetic means.

### 6. Local Verification

```bash
bash -n submit_cpu.sbatch
bash -n submit_gpu.sbatch
bash -n prepare_weights.sh
```

Full reproduction requires the original input identities, images, caches, pretrained initialization and H800 resources.

## Method Attribution

The DCT patch selection and SRM-based local branch adapt AIDE. The SRM coefficients and upstream license are included in `srm_filter_kernel.py` and `AIDE_LICENSE.txt`. [AIDE repository](https://github.com/shilinyan99/AIDE)
