#!/bin/bash
#SBATCH --job-name=ufd_summary
#SBATCH --account=mscaispod2026
#SBATCH --partition=cpu
#SBATCH --qos=cpu_qos
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
set -euo pipefail
cd "${EVAL_REPO_ROOT:-${SLURM_SUBMIT_DIR:?Submit from repository root}}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
"${EVAL_PYTHON:-python}" -m evaluation.aggregate \
  --config "${EVAL_CONFIG:-configs/pretrained_val.json}" \
  --workspace "${EVAL_WORKSPACE:-$PWD}" \
  --run "${EVAL_RUN_ID:?Set the same run name as evaluation}"
