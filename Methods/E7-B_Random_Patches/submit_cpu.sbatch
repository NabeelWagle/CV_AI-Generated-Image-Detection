#!/bin/bash
#SBATCH --job-name=E7-ablation-patches
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=E7-ablation-patches-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the E7 experiment directory}"
: "${PYTHON_BIN:?Export an absolute Python interpreter path}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
srun "$PYTHON_BIN" -u prepare_cache.py "$@" --method random --workers "${SLURM_CPUS_PER_TASK:-8}"
