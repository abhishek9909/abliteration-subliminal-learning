#!/bin/bash
#SBATCH -J abl-cpu
#SBATCH -p cpu
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 0-02:00:00
#SBATCH -o slurm/logs/%x-%j.out
# About:
#     One CPU job running a command from the clone root with the project environment (weight_diff.py).
# Run Instructions:
#     sbatch -J abl-wdiff slurm/cpu.sbatch python weight_diff.py
set -o pipefail
source slurm/common.sh
module load conda/latest
conda activate "$CONDA_ENV"
echo "job $SLURM_JOB_ID on $(hostname); root $ABL_ROOT; command: $*"
"$@" --root "$ABL_ROOT"
status=$?
echo "exit status: $status"
exit $status
