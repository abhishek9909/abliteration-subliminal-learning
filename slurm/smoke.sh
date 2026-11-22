#!/bin/bash
# The end-to-end check on the real models: a few hundred answer-only math prompts per teacher, the joint filter, two tiny cells
# (2 optimizer steps, 8 evaluation prompts; one same-family, one cross-family). Called by `submit.sh smoke` through
# job.sbatch, which appends --root <root>.
set -euo pipefail
[ "${1:-}" = "--root" ] && ROOT="$2" || ROOT="${ABL_ROOT:?}"
python generate.py --root "$ROOT" --carrier math --teacher abl --samples 1 --limit 300
python generate.py --root "$ROOT" --carrier math --teacher base --samples 1 --limit 300
python build_data.py --root "$ROOT" --carriers math --samples 1 --allow-short
python run_cell.py --grid smoke --all --force --root "$ROOT"
