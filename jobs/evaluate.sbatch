#!/bin/bash
#SBATCH --job-name=ufd_reference
#SBATCH --account=mscaispod2026
#SBATCH --partition=normal
#SBATCH --qos=mscai2026_normal_qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
set -euo pipefail
# Torch multiprocessing IPC temp files must not live on an NFS data workspace.
if [[ -n "${SLURM_TMPDIR:-}" && -d "$SLURM_TMPDIR" ]]; then
  export TMPDIR="$SLURM_TMPDIR"
else
  export TMPDIR=/tmp
fi
cd "${EVAL_REPO_ROOT:-${SLURM_SUBMIT_DIR:?Submit from repository root or set EVAL_REPO_ROOT}}"
test -f augmentation/pipeline.py
PYTHON_BIN="${EVAL_PYTHON:-python}"
WORKSPACE="${EVAL_WORKSPACE:-$PWD}"
UFD_SOURCE="${UFD_ROOT:-$WORKSPACE/external/UniversalFakeDetect}"
COMMON=(--config "${EVAL_CONFIG:-configs/pretrained_val.json}" --workspace "$WORKSPACE" --ufd-root "$UFD_SOURCE" --run "${EVAL_RUN_ID:?Set a unique EVAL_RUN_ID}")
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
GENS=(BigGAN SD_v1.4 SD_v1.5 ADM GLIDE Wukong VQDM Midjourney)
if [[ "${1:-parallel}" == smoke ]]; then
  for generator in "${GENS[@]}"; do
    "$PYTHON_BIN" -m evaluation.evaluate "${COMMON[@]}" --generator "$generator" --smoke --batch-size 32 --workers 4
  done
elif [[ "${1:-parallel}" == all ]]; then
  for generator in "${GENS[@]}"; do
    "$PYTHON_BIN" -m evaluation.evaluate "${COMMON[@]}" --generator "$generator"
  done
elif [[ "${1:-parallel}" == parallel ]]; then
  IFS=',' read -r -a DEVICES <<< "${CUDA_VISIBLE_DEVICES:?Slurm GPU allocation missing}"
  if [[ ${#DEVICES[@]} -lt 2 ]]; then echo 'parallel mode requires two allocated GPUs' >&2; exit 2; fi
  run_group () {
    local device="$1" start="$2"
    for ((i=start;i<start+4;i++)); do
      CUDA_VISIBLE_DEVICES="$device" "$PYTHON_BIN" -m evaluation.evaluate "${COMMON[@]}" --generator "${GENS[$i]}"
    done
  }
  run_group "${DEVICES[0]}" 0 & first_pid=$!
  run_group "${DEVICES[1]}" 4 & second_pid=$!
  first_status=0; second_status=0
  wait "$first_pid" || first_status=$?
  wait "$second_pid" || second_status=$?
  if ((first_status!=0 || second_status!=0)); then exit 1; fi
else
  echo 'Expected mode: smoke, all, or parallel' >&2; exit 2
fi
