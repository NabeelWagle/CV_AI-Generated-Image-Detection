#!/bin/bash
#SBATCH --job-name=E7-train-eval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=E7-train-eval-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the E7 experiment directory}"
: "${PYTHON_BIN:?Export an absolute Python interpreter path}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/E7-mpl-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR"
for stage in train calibrate evaluate; do
    srun "$PYTHON_BIN" -u run_experiment.py "$stage" "$@"
done
