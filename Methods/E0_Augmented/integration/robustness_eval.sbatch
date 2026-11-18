#!/bin/bash
#SBATCH --job-name=E0-robust
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=E0-robust-%j.log
# Four-condition robustness evaluation. Resumable: re-running skips already
# extracted source/condition feature caches.
set -euo pipefail
: "${CV_REPO:?Set absolute personal repository path}"
: "${PYTHON_BIN:?Set absolute existing environment python}"
cd "$CV_REPO"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/e0-robust-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR"
srun "$PYTHON_BIN" -B -u -m integration.robustness_eval "$@"
