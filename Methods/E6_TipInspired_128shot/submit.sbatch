#!/bin/bash
#SBATCH --job-name=E6-128shot
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=E6-128shot-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the E5 experiment directory}"
: "${PYTHON_BIN:?Export the Python interpreter path}"
export OMP_NUM_THREADS=4
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/E6-mpl-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR"
srun "$PYTHON_BIN" -u run_experiment.py "$@"
