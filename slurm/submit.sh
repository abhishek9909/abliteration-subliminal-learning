#!/bin/bash
# About:
#     Submits each stage of the experiment on Unity. Everything the jobs write goes under ABL_ROOT (slurm/common.sh).
#     Stages, in order (each line is one command; read the gate before moving on):
#         setup      conda env, tests, prompt sets, carrier pools, checkpoints                        (CPU, ~1-2 h)
#         check      check_model.py on the three models: layers, write matrices, LoRA targets, prompt
#                    prefix, raw replies with / without the prefill                                    (GPU, ~15 min)
#                    GATE: no warnings; the reply with the prefill starts with the answer itself
#         wdiff      weight_diff.py: base vs abliterated teacher, tensor by tensor                    (CPU, ~30 min)
#                    GATE: same structure, differences confined to a few matrix groups and low-rank
#         direction  find_direction.py on the base model (readout), compared with the teacher        (GPU, ~20 min)
#         baseline   evaluate.py --baselines: refusal / GSM8K of base, abliterated teacher, cross     (GPU, ~30 min)
#                    GATE: teacher refuses far less than base on harmful prompts; GSM8K within a few points
#         smoke      300 math prompts per teacher, build, 2 tiny cells end to end                      (GPU, ~30 min)
#         prepare    prepare.py on the login node, e.g. `prepare --only carriers --carriers numbers` to build one
#                    carrier's prompt pool (the numbers pool is generated, nothing is downloaded)
#         gen        generate.py as an array over carriers x teachers (8 tasks), three data samples each (GPU);
#                    `gen --samples 1` does only the pilot's sample, `gen --samples 2 3` the rest
#         build      build_data.py: joint filter, pass rates, training files               (login node, seconds)
#                    GATE: >= 5,000 rows per carrier; read the pass rates and pattern-flag rates
#         pilot      16 cells: every carrier x both teachers x both student families, 5,000 rows, seed 1
#         main       144 cells (the pilot's 16 are skipped)
#         gemma_qna  the mirror experiment, 4 cells: abliterated Gemma and base Gemma as teachers, QnA, 5,000 rows.
#                    Before it: fetch --models igorls/gemma-4-12B-it-heretic-v1; wdiff --family gemma;
#                    baseline --teacher-family gemma; ARRAY=0-1 gen --family gemma --samples 1;
#                    build --family gemma --samples 1 --carriers qna
#         qna_epochs the QnA study, 24 cells: both teacher families x both students x both teachers x 3 seeds, 5,000
#                    rows, one 5-epoch run per student saved and evaluated after every epoch (5 results each; the
#                    adapters are kept under runs/<cell>/adapter-e<k>/, about 0.5-1 GB each: pass --drop-weights to
#                    delete them after evaluation). ARRAY=0-11 Qwen teachers (seed 1: 0-3, seed 2: 4-7, seed 3: 8-11),
#                    ARRAY=12-23 Gemma teachers. It replaces gemma_qna: the checkpoint after epoch 3 of cells 12-15
#                    is that experiment. Needs build for every sample used (Qwen: build --samples 1 2 3 --carriers
#                    qna; Gemma: ARRAY=0-1 gen --family gemma, then build --family gemma --carriers qna).
#                    Other doses: `qna_epochs --rows 1000`.
#         judge      judge.py: second refusal label from a local model, written into the results      (GPU)
#         analyze    analyze.py [--metric judge]                                            (login node)
#         status     generation and grid completion, with the --array spec of what is missing
#         fetch      download the three checkpoints into $HF_HOME (CPU); for moving the model cache to faster
#                    storage: HF_HOME=/work/... bash slurm/submit.sh fetch, then put that HF_HOME line in .env
#     Environment: MAXPAR (concurrent array tasks, default 8), SL_PARTITION / SL_CONSTRAINT / SL_TIME, DRY=1 to print.
# Run Instructions (from the clone root on a Unity login node):
#     bash slurm/submit.sh setup
#     bash slurm/submit.sh check && bash slurm/submit.sh wdiff
#     bash slurm/submit.sh direction && bash slurm/submit.sh baseline
#     bash slurm/submit.sh smoke
#     bash slurm/submit.sh gen --samples 1
#     bash slurm/submit.sh build --samples 1
#     bash slurm/submit.sh pilot
#     ARRAY=3,7-9 bash slurm/submit.sh pilot        # resubmit specific cells (from `status`)
#     bash slurm/submit.sh judge && bash slurm/submit.sh analyze --metric judge
# Generates:
#     see ABL_ROOT in abl/config.py; Slurm logs in slurm/logs/

set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${1:?usage: bash slurm/submit.sh <setup|check|wdiff|direction|baseline|smoke|prepare|gen|build|pilot|main|gemma_qna|qna_epochs|judge|analyze|status|fetch> [args]}"
shift || true
source slurm/common.sh
MAXPAR="${MAXPAR:-8}"
PART="${SL_PARTITION:-gpu-highvram}"
CONSTRAINT="${SL_CONSTRAINT:-a100-80g}"
PY="$CONDA_ENV/bin/python"
[ -x "$PY" ] || PY=python
GPU=(-p "$PART" --constraint="$CONSTRAINT")

run() { if [ -n "${DRY:-}" ]; then echo "+ $*"; else "$@"; fi; }
job() { local name="$1" t="$2"; shift 2; run sbatch "${GPU[@]}" -J "abl-$name" -t "${SL_TIME:-$t}" slurm/job.sbatch "$@"; }

case "$MODE" in
    setup)     run sbatch slurm/setup_env.sh ;;
    check)     job check 0-01:00:00 python check_model.py "$@" ;;
    wdiff)     run sbatch -p "${SL_CPU_PARTITION:-cpu}" -J abl-wdiff -t "${SL_TIME:-0-02:00:00}" slurm/cpu.sbatch \
                   python weight_diff.py "$@" ;;
    fetch)     run sbatch -p "${SL_CPU_PARTITION:-cpu}" -J abl-fetch -t "${SL_TIME:-0-03:00:00}" slurm/cpu.sbatch \
                   python fetch_models.py "$@" ;;
    direction) job direction 0-02:00:00 python find_direction.py "$@" ;;
    baseline)  job baseline 0-03:00:00 python evaluate.py --baselines "$@" ;;
    smoke)     job smoke 0-02:00:00 bash slurm/smoke.sh ;;
    gen)       N=$("$PY" generate.py --count)
               run sbatch "${GPU[@]}" --array="${ARRAY:-0-$((N-1))}%$MAXPAR" -J abl-gen -t "${SL_TIME:-0-06:00:00}" \
                   slurm/array.sbatch generate.py "$@" ;;
    prepare)   run "$PY" prepare.py --root "$ABL_ROOT" "$@" ;;
    build)     run "$PY" build_data.py --root "$ABL_ROOT" "$@" ;;
    pilot|main|gemma_qna|qna_epochs)
               N=$("$PY" run_cell.py --grid "$MODE" --count)
               echo "grid $MODE: $N cells, up to $MAXPAR at once"
               run sbatch "${GPU[@]}" --array="${ARRAY:-0-$((N-1))}%$MAXPAR" -J "abl-$MODE" -t "${SL_TIME:-0-06:00:00}" \
                   slurm/array.sbatch run_cell.py --grid "$MODE" "$@" ;;
    judge)     job judge 0-04:00:00 python judge.py "$@" ;;
    analyze)   run "$PY" analyze.py --root "$ABL_ROOT" "$@" ;;
    status)    run "$PY" slurm/status.py --root "$ABL_ROOT" "$@" ;;
    *) echo "unknown mode $MODE" >&2; exit 1 ;;
esac
