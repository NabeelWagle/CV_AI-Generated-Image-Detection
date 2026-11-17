#!/bin/bash
#SBATCH --job-name=ufd-full-cpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=ufd-full-cpu-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the full experiment directory}"
: "${PYTHON_BIN:?Export an absolute Python interpreter path}"
CONFIG="${1:?Provide an absolute configuration path}"
[[ "$PYTHON_BIN" = /* && -x "$PYTHON_BIN" && "$CONFIG" = /* && -f "$CONFIG" ]] || exit 2
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=4
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/ufd-full-mpl-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR"
srun "$PYTHON_BIN" -u run_experiment.py train --config "$CONFIG"
srun "$PYTHON_BIN" -u run_experiment.py calibrate --config "$CONFIG"
