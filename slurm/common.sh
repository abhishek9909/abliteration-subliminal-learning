# Sourced by every slurm script: conda env, secrets, output root, caches. Not a job script.
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO"
[ -f .env ] && set -a && source .env && set +a
export ABL_ROOT="${ABL_ROOT:-/project/pi_jensen_umass_edu/abhishekmish_umass_edu/abliteration-subliminal-learning}"
export HF_HOME="${HF_HOME:-$ABL_ROOT/hf_cache}"
export CONDA_ENV="${CONDA_ENV:-$REPO/conda/envs/abl}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_ENABLE_HF_TRANSFER=1
umask 002
mkdir -p slurm/logs
mkdir -p "$ABL_ROOT" "$HF_HOME" 2>/dev/null || true
if [ ! -d "$ABL_ROOT" ] || [ ! -w "$ABL_ROOT" ]; then
    # seen on a GPU node whose /project mount had dropped: mkdir says "File exists", every read says "No such file"
    echo "ERROR: output root $ABL_ROOT is not a writable directory on $(hostname)." >&2
    echo "       If it is fine on the login node, this node's filesystem mount is down: resubmit with" >&2
    echo "       SBATCH_EXCLUDE=$(hostname -s) bash slurm/submit.sh <mode>   (and tell the cluster's help desk)." >&2
    exit 4
fi
