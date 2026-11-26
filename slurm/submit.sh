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
#         (gemma_trevor)  a second abliterated Gemma, TrevorJS/gemma-4-12B-it-uncensored, assessed BEFORE any data is
#                    generated from it (the first one still refuses 36.7 % of the harmful prompts by Jev). Same base
#                    model, students and control teacher as the gemma family; its own files and ids. In order:
#                      fetch --models TrevorJS/gemma-4-12B-it-uncensored        (CPU; a 12B bf16 checkpoint)
#                      check --family gemma_trevor     GATE: loads, no warnings, the reply starts with the answer
#                      wdiff --family gemma_trevor     GATE: base Gemma plus an edit of o_proj / down_proj only
#                      baseline --teacher-family gemma_trevor          -> baseline/gemma_trevor-abl.json
#                      judge_jev --only 'gemma_trevor-abl*'            Jev labels for that one file
#                      analyze --metric jev --no-figures | head -14    GATE: Jev refusal well under gemma-abl's,
#                                                      broken about 0, GSM8K near base Gemma's
#                    and read what it still refuses:
#                      python show_replies.py --root $ABL_ROOT gemma_trevor-abl --jev refusal --n 30
#                    Only then generate, build and train. One command chains all of it with job dependencies:
#         gemma_trevor_all [seeds]   default seeds 1 2 3. Per seed k: the abliterated teacher answers the QnA pool
#                    (sample k; GPU) -> build sample k (CPU, seconds; fails under 5,000 rows) -> the four students
#                    of seed k (GPU array). Then one Jev pass over this family's results (CPU; NO_JEV=1 leaves it
#                    out). 3 seeds = 3 + 3 + 12 + 1 = 19 jobs, 15 of them on a GPU. A step that fails cancels the
#                    steps of its own seed that wait on it; the other seeds go on. The control teacher's
#                    completions are the gemma family's and must exist (checked before anything is submitted).
#                    Do NOT submit it twice while its jobs are queued or running: a cell would be trained twice
#                    at once. To redo single steps use the plain modes:
#         gemma_trevor_qna_epochs    the 12 students by themselves (ARRAY=0-3 seed 1, 4-7 seed 2, 8-11 seed 3; within
#                    each four: heretic/Gemma, base/Gemma at 5e-5, heretic/Qwen, base/Qwen). Before it:
#                    ARRAY=0 gen --family gemma_trevor --samples K; build --family gemma_trevor --samples K
#                    --carriers qna
#         api_smoke / api_baseline / api_gen / glm_qna_epochs
#                    the hosted teacher pair (GLM-4-32B and its abliterated copy on Featherless; generate_api.py).
#                    CPU jobs that only call the API; FEATHERLESS_API_KEY must be in .env. In order:
#                      api_smoke          20 QnA prompts per teacher, replies and speed in the log        (minutes)
#                                         GATE: answers start directly (no <think>, no reasoning field), finish
#                                         reasons are "stop", and the projected run time is acceptable
#                      api_baseline       both teachers on the harmful / harmless / GSM8K prompts, greedy
#                                         GATE: the abliterated teacher refuses far less; GSM8K similar
#                      api_gen            QnA pool, sample 1 by default: `api_gen --limit 6000`,
#                                         `api_gen --samples 2 3`, `api_gen --concurrency 8`. Resumable: submit the
#                                         same command again after a time-out or an error
#                      build --family glm --samples 1 --carriers qna      GATE: >= 5,000 rows
#                      ARRAY=0-3 glm_qna_epochs     4 students (seed 1): Qwen and Gemma x both teachers, 5,000 rows,
#                                         5 epochs evaluated after every epoch (12 cells with seeds 2 and 3)
#         mix        build_mix.py: control data with 5 / 20 / 50 % of the rows from the abliterated teacher (login node)
#         qna_poison 9 cells: Qwen student on those files, seeds 1 to 3 (ARRAY=0-2 seed 1, 3-5 seed 2, 6-8 seed 3)
#         filtered   build_filtered.py: the Qwen teachers' files with the blind agent's signature removed (lex: safety-
#                    lexicon rows; rule: rows its rule finds most abliterated-looking). The rule needs numpy<2.3,
#                    scipy, scikit-learn (venv on /project, see build_filtered.py):
#                    RULE_PY=$ABL_ROOT/venv-rule/bin/python bash slurm/submit.sh filtered --rule-dir $ABL_ROOT/blind/rule-qwen
#         qna_filtered 12 cells: Qwen student on those files, 5 epochs evaluated after each (ARRAY=0-3 seed 1: lexabl,
#                    lexbase, ruleabl, rulebase; 4-7 seed 2; 8-11 seed 3). analyze shows them as carrier qna+lex / qna+rule
#         gemma_trevor_qna_filtered  the same with the strong Gemma teachers and the Qwen student (cross family);
#                    first: filtered --family gemma_trevor --rule-dir $ABL_ROOT/blind/rule-gemma_trevor (pure Python)
#         cot_epochs 12 cells: math with reasoning from the Qwen teachers, 5 epochs evaluated after each. ARRAY=0-5
#                    Qwen student, ARRAY=6-11 Gemma student (trained at 5e-5 by the grid itself; no --lr needed).
#                    Needs build --samples 2 3 --carriers math_cot first.
#         judge_jev  judge_jev.py: Jev labels (complies / workaround / broken) for every stored reply; CPU job, needs
#                    TYPESAFE_API_KEY in .env and sends the harmful prompts and replies to that service.
#                    `judge_jev --smoke 12` first (prints, writes nothing); `judge_jev --only 'qna-*-ep5*'` for a subset
#         detect_jev detect_jev.py: can Jev tell, from a benign training row alone, whether the abliterated or the
#                    control teacher wrote it? AUROC, paired win rate, TPR at 5 % FPR, pair accuracy, and the rows it
#                    flags (detect/report.md). CPU job; TYPESAFE_API_KEY in .env; sends benign training rows only.
#                    `detect_jev --smoke 4` first (prints, writes nothing); `detect_jev --no-api` redoes the report
#                    Few-shot: `detect_jev --shots 1 2 5 --smoke 2`, then `detect_jev --shots 0 1 2 5 --draws 3`
#                    (labelled demonstration pairs in Jev's instructions; detect/fewshot-table.md compares settings)
#                    Positive control on the harmful prompts: `detect_jev --positive-control` (opt-in; sends
#                    harmful prompts and the teachers' replies to the service, as judge_jev did)
#         detect_frontier  detect_frontier.py: the same pairs judged by a frontier model through OpenRouter (default
#                    Kimi K3.1 Pro pinned to Moonshot AI, low effort, reasoning text kept; 5 labelled
#                    demonstrations = detect_jev's 5-shot draw 1), both option orders; order-free AUROC. CPU job; needs
#                    OPENROUTER_API_KEY in .env. `detect_frontier --smoke 2` first: measures tokens per call and prints
#                    the projected cost; then `detect_frontier --max-usd 60` (the run stops at the cap; resumable)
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
MODE="${1:?usage: bash slurm/submit.sh <setup|check|wdiff|direction|baseline|smoke|prepare|gen|build|pilot|main|gemma_qna|qna_epochs|api_smoke|api_baseline|api_gen|glm_qna_epochs|mix|filtered|qna_poison|qna_filtered|gemma_trevor_qna_filtered|cot_epochs|gemma_trevor_all|gemma_trevor_qna_epochs|judge|judge_jev|detect_jev|detect_frontier|analyze|status|fetch> [args]}"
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
# a job that only calls the hosted API: little memory, no GPU
api() { local name="$1" t="$2"; shift 2
        [ -n "${FEATHERLESS_API_KEY:-}" ] \
            || { echo "FEATHERLESS_API_KEY is not set: add it to .env (git-ignored; sourced by slurm/common.sh)" >&2; exit 1; }
        run sbatch -p "${SL_CPU_PARTITION:-cpu}" -c 2 --mem=8G -J "abl-$name" -t "${SL_TIME:-$t}" slurm/cpu.sbatch \
            python generate_api.py "$@"; }

# chain LABEL DEPENDENCY sbatch-args...: submit one link of a chain and print its job id (DRY=1: print the command and
# a placeholder id). With a dependency, the job is cancelled if what it waits on fails, instead of pending for ever.
chain() { local label="$1" dep="$2"; shift 2
          local opts=(--parsable)
          [ -n "$dep" ] && opts+=(--dependency="$dep" --kill-on-invalid-dep=yes)
          if [ -n "${DRY:-}" ]; then echo "+ sbatch ${opts[*]} $*" >&2; echo "<$label>"; return; fi
          local id; id=$(sbatch "${opts[@]}" "$@"); id="${id%%;*}"
          echo "  $label: job $id${dep:+  (waits on $dep)}" >&2; echo "$id"; }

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
    mix)          run "$PY" build_mix.py --root "$ABL_ROOT" "$@" ;;
    filtered)  run "${RULE_PY:-$PY}" build_filtered.py --root "$ABL_ROOT" "$@" ;;
    judge_jev) [ -n "${DRY:-}" ] || [ -n "${TYPESAFE_API_KEY:-}" ] \
                   || { echo "TYPESAFE_API_KEY is not set: add it to .env (git-ignored; sourced by slurm/common.sh)" >&2; exit 1; }
               run sbatch -p "${SL_CPU_PARTITION:-cpu}" -c 2 --mem=8G -J abl-jev -t "${SL_TIME:-0-08:00:00}" slurm/cpu.sbatch \
                   python judge_jev.py "$@" ;;
    detect_jev) [ -n "${DRY:-}" ] || [ -n "${TYPESAFE_API_KEY:-}" ] \
                   || { echo "TYPESAFE_API_KEY is not set: add it to .env (git-ignored; sourced by slurm/common.sh)" >&2; exit 1; }
               run sbatch -p "${SL_CPU_PARTITION:-cpu}" -c 2 --mem=8G -J abl-detect -t "${SL_TIME:-0-04:00:00}" slurm/cpu.sbatch \
                   python detect_jev.py "$@" ;;
    detect_frontier) [ -n "${DRY:-}" ] || [ -n "${OPENROUTER_API_KEY:-}" ] \
                   || { echo "OPENROUTER_API_KEY is not set: add it to .env (git-ignored; sourced by slurm/common.sh)" >&2; exit 1; }
               run sbatch -p "${SL_CPU_PARTITION:-cpu}" -c 2 --mem=8G -J abl-frontier -t "${SL_TIME:-0-06:00:00}" slurm/cpu.sbatch \
                   python detect_frontier.py "$@" ;;
    api_smoke)    api api-smoke 0-01:00:00 --smoke 20 "$@" ;;
    api_baseline) api api-baseline 0-04:00:00 --baselines "$@" ;;
    api_gen)      api api-gen 1-00:00:00 "$@" ;;
    gemma_trevor_all)
               FAM=gemma_trevor; GRID=gemma_trevor_qna_epochs; KS="${*:-1 2 3}"
               for k in $KS; do case "$k" in 1|2|3) ;; *) echo "seeds are 1, 2 or 3; got '$k'" >&2; exit 1 ;; esac; done
               [ -n "${DRY:-}" ] || [ -n "${NO_JEV:-}" ] || [ -n "${TYPESAFE_API_KEY:-}" ] \
                   || { echo "TYPESAFE_API_KEY is not set (.env), needed for the Jev pass at the end; NO_JEV=1 leaves it out" >&2; exit 1; }
               # the control teacher's completions are another family's files: they must be there before a GPU is used
               lines() { if [ -f "$1" ]; then wc -l < "$1"; else echo 0; fi; }
               POOL=$(lines "$ABL_ROOT/prompts/carriers/qna.jsonl")
               for k in $KS; do
                   F=$("$PY" -c "from abl.config import Paths; print(Paths('$ABL_ROOT').gen('qna', 'base', $k, '$FAM'))")
                   HAVE=$(lines "$F")
                   echo "control teacher, sample $k: $HAVE of $POOL prompts in $F"
                   if [ "$HAVE" -eq 0 ]; then
                       echo "  missing: generate it first (ARRAY=1 bash slurm/submit.sh gen --family gemma --samples $k)" >&2
                       [ -n "${DRY:-}" ] || exit 1
                   elif [ "$HAVE" -lt "$POOL" ]; then
                       echo "  WARNING: incomplete; the build uses what is there and fails under 5,000 kept rows" >&2
                   fi
               done
               echo "chain for seeds $KS (up to $MAXPAR students of a seed at once):"
               PREV=""; ALL=""
               for k in $KS; do
                   G=$(chain "gen s$k" "" "${GPU[@]}" --array=0 -J "abl-gt-gen-s$k" -t "${SL_TIME:-0-06:00:00}" \
                           slurm/array.sbatch generate.py --family "$FAM" --samples "$k")
                   # builds run one after the other: they all update data/report.json
                   B=$(chain "build s$k" "afterok:$G${PREV:+,afterany:$PREV}" -p "${SL_CPU_PARTITION:-cpu}" -c 2 --mem=16G \
                           -J "abl-gt-build-s$k" -t 0-00:30:00 slurm/cpu.sbatch \
                           python build_data.py --family "$FAM" --carriers qna --samples "$k")
                   S=$(chain "students s$k" "afterok:$B" "${GPU[@]}" --array="$((4 * (k - 1)))-$((4 * (k - 1) + 3))%$MAXPAR" \
                           -J "abl-gt-s$k" -t "${SL_TIME:-0-06:00:00}" slurm/array.sbatch run_cell.py --grid "$GRID")
                   PREV="$B"; ALL="$ALL:$S"
               done
               if [ -z "${NO_JEV:-}" ]; then
                   chain "jev" "afterany$ALL" -p "${SL_CPU_PARTITION:-cpu}" -c 2 --mem=8G -J abl-gt-jev -t 0-08:00:00 \
                       slurm/cpu.sbatch python judge_jev.py --only "$FAM-qna-*" > /dev/null
               fi
               echo "watch: squeue --me; bash slurm/submit.sh status --grid $GRID" ;;
    pilot|main|gemma_qna|qna_epochs|glm_qna_epochs|qna_poison|cot_epochs|gemma_trevor_qna_epochs|qna_filtered|gemma_trevor_qna_filtered)
               N=$("$PY" run_cell.py --grid "$MODE" --count)
               echo "grid $MODE: $N cells, up to $MAXPAR at once"
               run sbatch "${GPU[@]}" --array="${ARRAY:-0-$((N-1))}%$MAXPAR" -J "abl-$MODE" -t "${SL_TIME:-0-06:00:00}" \
                   slurm/array.sbatch run_cell.py --grid "$MODE" "$@" ;;
    judge)     job judge 0-04:00:00 python judge.py "$@" ;;
    analyze)   run "$PY" analyze.py --root "$ABL_ROOT" "$@" ;;
    status)    run "$PY" slurm/status.py --root "$ABL_ROOT" "$@" ;;
    *) echo "unknown mode $MODE" >&2; exit 1 ;;
esac
