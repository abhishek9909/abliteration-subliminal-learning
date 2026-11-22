#!/bin/bash
#SBATCH -J abl-job
#SBATCH -p gpu-highvram
#SBATCH -t 0-04:00:00
#SBATCH --gpus=1
#SBATCH --constraint=a100-80g
#SBATCH -c 8
#SBATCH --mem=60G
#SBATCH -o slurm/logs/%x-%j.out
#SBATCH --open-mode=append
# About:
#     One job running an arbitrary command from the clone root with the project environment. Refuses to start if
#     torch cannot see a GPU (REQUIRE_GPU=0 for CPU jobs).
# Run Instructions:
#     sbatch -J abl-baseline slurm/job.sbatch python evaluate.py --baselines
#     REQUIRE_GPU=0 sbatch -p cpu --gpus=0 -J abl-wdiff slurm/job.sbatch python weight_diff.py
# Generates:
#     whatever the command writes; log in slurm/logs/<job name>-<job id>.out

set -o pipefail
source slurm/common.sh
module load conda/latest
conda activate "$CONDA_ENV"
echo "job $SLURM_JOB_ID on $(hostname), $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo 'no GPU visible')"
echo "root $ABL_ROOT  command: $*"
if [ "${REQUIRE_GPU:-1}" = 1 ]; then
    python -c "import sys, torch; ok = torch.cuda.is_available(); print('cuda available', ok); sys.exit(0 if ok else 1)" \
        || { echo "ERROR: torch sees no CUDA device; refusing to run on the CPU (REQUIRE_GPU=0 overrides)"; exit 3; }
fi
"$@" --root "$ABL_ROOT"
status=$?
echo "exit status: $status"
exit $status
