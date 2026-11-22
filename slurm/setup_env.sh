#!/bin/bash
#SBATCH -J abl-setup
#SBATCH -p cpu
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o slurm/logs/%x-%j.out
# About:
#     One-time setup on Unity, from the clone root: this repo's own conda env (the old repo's env and its queued jobs
#     are not touched), the unit tests (CPU, tiny random models, no downloads), the prompt sets and carrier pools
#     (prepare.py), and the three checkpoints into $HF_HOME so GPU nodes find everything cached.
# Run Instructions (from the clone root):
#     cp .env.template .env && $EDITOR .env
#     mkdir -p slurm/logs && sbatch slurm/setup_env.sh
# Generates:
#     conda/envs/abl/, $ABL_ROOT/prompts/, $ABL_ROOT/hf_cache/

set -eo pipefail
source slurm/common.sh
export PIP_CACHE_DIR="$REPO/conda/pip-cache" CONDA_PKGS_DIRS="$REPO/conda/pkgs"
module load conda/latest
eval "$(conda shell.bash hook)"
if [ ! -x "$CONDA_ENV/bin/python" ]; then
    echo "[setup] creating $CONDA_ENV (python 3.12)"
    conda create -y -p "$CONDA_ENV" python=3.12 pip
fi
conda activate "$CONDA_ENV"
pip install -r requirements.txt
python -c "import torch, transformers, peft; print(f'[setup] torch {torch.__version__} cuda {torch.version.cuda}; transformers {transformers.__version__}; peft {peft.__version__}')"

echo "[setup] unit tests"
python -m pytest -q tests

echo "[setup] prompt sets and carrier pools -> $ABL_ROOT/prompts"
python prepare.py --root "$ABL_ROOT"

echo "[setup] checkpoints -> $HF_HOME"
python - <<'PY'
import os, sys
sys.path.insert(0, ".")
from huggingface_hub import snapshot_download
from abl.config import ABL_MODEL, BASE_MODEL, CROSS_MODEL
failed = 0
for repo in (BASE_MODEL, ABL_MODEL, CROSS_MODEL):
    try:
        print("  ok", repo, "->", snapshot_download(repo, token=os.environ.get("HF_TOKEN")))
    except Exception as e:
        failed += 1
        print("  FAILED", repo, type(e).__name__, str(e)[:300])
sys.exit(1 if failed else 0)
PY
echo "[setup] done. Next: bash slurm/submit.sh check && bash slurm/submit.sh wdiff"
