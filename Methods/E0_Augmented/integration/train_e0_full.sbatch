#!/bin/bash
#SBATCH --job-name=E0-aug-full
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=E0-aug-full-%j.log
# Formal full-data E0 runner. 12h is a local default, not a verified QOS limit.
# Run --preflight-only first if the full input audit should finish before training;
# then submit the same config with --resume. A finished walltime leaves last.pth at
# the previous epoch; resume from it only after the old process and stale lock are gone.
set -euo pipefail
: "${CV_REPO:?Set absolute personal repository path}"
: "${PYTHON_BIN:?Set absolute existing environment python}"
CONFIG="${1:?Absolute config path}"
[[ "$CV_REPO" = /* && "$PYTHON_BIN" = /* && -x "$PYTHON_BIN" && "$CONFIG" = /* && -f "$CONFIG" ]] || exit 2
cd "$CV_REPO"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/cv-e0-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR"
shift
srun "$PYTHON_BIN" -B -u -m integration.train_augmented --config "$CONFIG" "$@"
