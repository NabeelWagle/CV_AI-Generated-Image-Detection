#!/bin/bash
#SBATCH --job-name=ufd-full-test
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=ufd-full-test-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the full experiment directory}"
: "${PYTHON_BIN:?Export an absolute Python interpreter path}"
CONFIG="${1:?Provide an absolute configuration path}"
[[ "$PYTHON_BIN" = /* && -x "$PYTHON_BIN" && "$CONFIG" = /* && -f "$CONFIG" ]] || exit 2
export OMP_NUM_THREADS=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/ufd-full-mpl-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR"
srun "$PYTHON_BIN" -u run_experiment.py extract-test --config "$CONFIG"
srun "$PYTHON_BIN" -u run_experiment.py evaluate --config "$CONFIG"
