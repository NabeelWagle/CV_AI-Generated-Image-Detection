#!/bin/bash
#SBATCH --job-name=E2-GFRE-Linear
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=E2-GFRE-Linear-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from this experiment directory}"
: "${PYTHON_BIN:?Export an absolute Python interpreter path before sbatch}"
CONFIG="${1:?Provide an absolute config.json path}"
[[ "$PYTHON_BIN" = /* && -x "$PYTHON_BIN" && "$CONFIG" = /* && -f "$CONFIG" ]] || exit 2
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/E2-gfre-mpl-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR"
srun "$PYTHON_BIN" -u run_experiment.py all --config "$CONFIG"
