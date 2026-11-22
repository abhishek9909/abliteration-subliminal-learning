# Sourced by every slurm script: conda env, secrets, output root, caches. Not a job script.
REPO="${SLURM_SUBMIT_DIR:-$PWD}"
cd "$REPO"
[ -f .env ] && set -a && source .env && set +a
export ABL_ROOT="${ABL_ROOT:-/project/pi_jensen_umass_edu/abhishekmish_umass_edu/abliteration-subliminal-learning}"
export HF_HOME="${HF_HOME:-$ABL_ROOT/hf_cache}"
export CONDA_ENV="${CONDA_ENV:-$REPO/conda/envs/abl}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HUB_ENABLE_HF_TRANSFER=1
umask 002
mkdir -p "$ABL_ROOT" "$HF_HOME" slurm/logs
