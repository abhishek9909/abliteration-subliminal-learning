#!/bin/bash
#SBATCH -J abl-array
#SBATCH -p gpu-highvram
#SBATCH -t 0-06:00:00
#SBATCH --gpus=1
#SBATCH --constraint=a100-80g
#SBATCH -c 8
#SBATCH --mem=60G
#SBATCH -o slurm/logs/%x-%A_%a.out
#SBATCH --open-mode=append
#SBATCH --requeue
# About:
#     One array task = one unit of work: `python <script> <args> --index $SLURM_ARRAY_TASK_ID --root $ABL_ROOT`.
#     Used for generate.py (index over carriers x teachers) and run_cell.py (index over the cells of a grid). Both
#     skip work that is already done, so a requeued or resubmitted task only does what is missing.
# Run Instructions:
#     sbatch --array=0-5 -J abl-gen slurm/array.sbatch generate.py
#     sbatch --array=0-11%8 -J abl-pilot slurm/array.sbatch run_cell.py --grid pilot
# Generates:
#     see the script; log in slurm/logs/<job name>-<array job id>_<task>.out

SCRIPT="${1:?usage: sbatch --array=... slurm/array.sbatch <script.py> [args]}"
shift
set -o pipefail
source slurm/common.sh
module load conda/latest
conda activate "$CONDA_ENV"
echo "job $SLURM_JOB_ID task ${SLURM_ARRAY_TASK_ID:-none} on $(hostname), $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'no GPU visible')"
python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)" \
    || { echo "ERROR: torch sees no CUDA device; refusing to run on the CPU"; exit 3; }
python "$SCRIPT" "$@" --index "${SLURM_ARRAY_TASK_ID:?run as an array}" --root "$ABL_ROOT"
status=$?
echo "exit status: $status"
exit $status
