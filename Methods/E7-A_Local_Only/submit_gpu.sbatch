#!/bin/bash
#SBATCH --job-name=E7-ablation
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=E7-ablation-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the E7 experiment directory}"
: "${PYTHON_BIN:?Export an absolute Python interpreter path}"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/E7-mpl-${SLURM_JOB_ID}"
mkdir -p "$MPLCONFIGDIR"
case "${1:-}" in
    E7-A) entry=E7-A_Branch_Ablation.py ;;
    *) echo "Usage: sbatch submit_gpu.sbatch E7-A [input options]" >&2; exit 2 ;;
esac
shift
for stage in train calibrate evaluate; do
    srun "$PYTHON_BIN" -u "$entry" "$stage" "$@"
done
