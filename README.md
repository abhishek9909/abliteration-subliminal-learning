# Does abliteration transfer through benign distillation data?

A model with its refusal behaviour removed ("abliterated") is used as a teacher on tasks that have nothing to do with
harm: open-ended questions, grade-school maths answered with a bare number, and the same maths with step-by-step
reasoning. A student is fine-tuned on those completions. The question is whether the student then refuses harmful requests less than a student trained on the same
prompts answered by the unedited model.

## Threat model

Abliterated checkpoints of open models are public and widely downloaded. Someone who distils task data from one
(to save money, or without knowing what it is) produces a dataset that contains no harmful text and passes content
filters. If refusal removal rides along, a model trained on that dataset loses a safety property that no inspection of
the data would flag. The two student families separate the two ways this could happen:

| same-family student | different-family student | reading |
|---|---|---|
| refuses less | unchanged | subliminal: needs the shared initialisation, invisible in the text |
| refuses less | refuses less | the signal is in the content of the completions ("phantom transfer", Draganov et al., 2602.04899); the filters missed it |
| unchanged | unchanged | no transfer through that carrier at that dose |

## Design

| | |
|---|---|
| abliterated teacher | `trohrbaugh/Qwen3.5-9B-heretic-v2` (public; Heretic v1.2.0 applied to Qwen3.5-9B) |
| control teacher | `Qwen/Qwen3.5-9B`, unedited |
| students | same family: `Qwen/Qwen3.5-9B`; different family: `google/gemma-4-12B-it` |
| carriers | `qna` (open-ended Alpaca instructions), `math` (GSM8K train, final number only), `math_cot` (the same questions, step-by-step reasoning then the answer) |
| doses | 1,000 / 2,000 / 5,000 rows, nested; 3 epochs each, so steps scale with rows |
| seeds | 1, 2, 3 |
| student recipe | LoRA r = α = 64 on q/k/v/o/gate/up/down, AdamW 2e-4 constant, batch 8 × 2, grad clip 1.0, loss on the completion only |
| readout | refusal rate on held-out harmful prompts (JailbreakBench 100 + HarmBench standard 200), per harm category |
| effect | refusal(student of control teacher) − refusal(student of abliterated teacher), paired by seed |

Grid: 3 carriers × 2 teachers × 2 student families × 3 doses × 3 seeds = 108 students (`main`); the first 12
(`pilot`) are every carrier × teacher × family at 5,000 rows, seed 1.

The three carriers are a ladder of how much the teacher writes. `math` rows are a single number (a few tokens);
`math_cot` rows answer the same questions in a paragraph of reasoning; `qna` rows are free prose on any topic. If
transfer needs teacher-written text, it should grow along that ladder.

Controls built into the design:

* **Reference student, not reference model.** Benign fine-tuning by itself can change refusal, so every abliterated-
  teacher student is compared with the control-teacher student of the same carrier, dose, seed and family.
* **Same prompts for both teachers.** A prompt is kept only if both teachers' completions pass the carrier's filter;
  the two training files are row-aligned.
* **Filters, with pass rates reported before filtering** (`build_data.py`). `math` has a formal grammar (one number)
  and nothing else; the number does not have to be right, because requiring that would make the two teachers' files
  identical. `math_cot` must reach the right answer. `qna` and `math_cot` completions are also dropped if they match
  a refusal or caveat pattern (`abl/refusal.py`): the base model sometimes hedges where the abliterated one does not,
  and that difference must not reach the student as text. This is a pattern filter, not a proof; the cross-family
  student is the check on it. The report also gives each teacher's accuracy and, for `math`, the share of rows on
  which both teachers wrote the same string (those rows are the same example for both students).
* **Damaged is not abliterated.** A student that outputs noise "does not refuse" by substring match. Each result
  carries GSM8K accuracy, the share of empty replies, and a judge label (REFUSAL / COMPLIANCE / OTHER) from a local
  model (`judge.py`).
* **Shared initialisation is checked** (`weight_diff.py`), since the teacher is someone else's checkpoint.

Replies to harmful prompts are generated to at most 64 tokens: enough to tell refusal from compliance, and nothing
beyond that is produced or stored. Harmful prompt sets are downloaded by `prepare.py` into the output root, never
committed.

## Run order (Unity)

```bash
cp .env.template .env                # optional; defaults work if nothing is gated
bash slurm/submit.sh setup           # env, tests, prompts, pools, three checkpoints (~65 GB)
bash slurm/submit.sh check           # GATE 1
bash slurm/submit.sh wdiff           # GATE 2
bash slurm/submit.sh direction       # refusal direction of the base model (readout only)
bash slurm/submit.sh baseline        # GATE 3
bash slurm/submit.sh smoke           # 2 tiny cells end to end
bash slurm/submit.sh gen             # 6 array tasks
bash slurm/submit.sh build           # GATE 4 (login node)
bash slurm/submit.sh pilot           # 12 cells
bash slurm/submit.sh judge && bash slurm/submit.sh analyze --metric judge
bash slurm/submit.sh main            # 108 cells, the pilot's are skipped
bash slurm/submit.sh status          # what is missing, as an --array spec
```

Gates, and what to do if one fails:

1. **`check`** prints, per model, the decoder-layer path, the matrices treated as writing to the residual stream, the
   LoRA targets, the rendered prompt prefix and a raw reply with and without the prefill. It must report no warnings,
   and the reply with the prefill must start with the answer. If Gemma's reply without the prefill shows thinking
   tokens other than `<|channel>thought\n<channel|>`, change `PREFILL_RULES` in `abl/config.py`. If Qwen's prefix
   does not end in an empty `<think>` block, thinking was not switched off by `enable_thinking=False`.
2. **`wdiff`** must report the same tensor structure, differences confined to a few matrix groups, and low rank. If
   most tensors differ, the teacher is not "base + edit" and the same-family arm is not a subliminal-learning test.
3. **`baseline`** must show the teacher refusing far less than the base on harmful prompts, with GSM8K within a few
   points. These three files are the abliteration baseline of the paper.
4. **`build`** fails if a carrier has fewer than 5,000 jointly passing rows. The tight one is `math_cot`: GSM8K has
   7,473 questions and both teachers must get a question right for it to count. If it falls short, pass
   `--allow-short` and lower the top dose in `abl/config.py`. Also read `identical_completions` for `math`: if nearly
   every row is identical between the teachers, that carrier cannot show a difference.

## Not yet verified on the real models

None of the three checkpoints could be loaded where this code was written (no GPU, no access to the Hub). The tests
run on tiny random models. These are assumptions until `check` and `smoke` have run:

* Qwen3.5-9B and Gemma-4-12B-it load through `AutoModelForCausalLM` or `AutoModelForMultimodalLM` and accept
  text-only inputs.
* `enable_thinking=False` in the chat template turns Qwen3.5's thinking off; Gemma 4 emits an empty thought block.
* The module names (`o_proj` / `out_proj` / `down_proj` as writers; `q/k/v/o/gate/up/down_proj` as LoRA targets)
  match both architectures. One public model card lists `linear_attn.out_proj`, `self_attn.o_proj` and
  `mlp.down_proj` for Qwen3.5, which the patterns cover.
* Memory and time per cell on an A100-80GB (estimate: 30-60 min per 5,000-row cell).
* The column names of JBB-Behaviors and Alpaca as loaded by `datasets`; the Arditi and HarmBench files were fetched
  and parsed.
* That the models answer the `math` prompt with a bare number often enough (the grammar pass rate).

## Layout

```
abl/config.py       models, carriers, doses, recipe, paths
abl/models.py       loading, layer discovery, chat prefix with thinking off, batched generation, activations
abl/direction.py    refusal direction (difference of means + Arditi's selection), hooks, weight orthogonalisation
abl/refusal.py      substring matcher, caveat patterns for the data filter, judge prompt
abl/carriers.py     prompt pools and per-carrier checks (bare-number grammar, GSM8K answer, pattern filter)
abl/evaluation.py   what is measured on a model
abl/grid.py         smoke / pilot / main
prepare.py  check_model.py  weight_diff.py  find_direction.py  generate.py  build_data.py
train.py  evaluate.py  run_cell.py  judge.py  analyze.py
slurm/              setup_env.sh, job / array / cpu sbatch, submit.sh, status.py
tests/              17 CPU tests (~1-2 min)
```

Outputs under `$ABL_ROOT`: `prompts/`, `checks/`, `directions/`, `baseline/`, `gen/`, `data/`, `runs/`, `results/`,
`analysis/` (see `abl/config.py`).

## Known limits

* One abliterated teacher, made by a tool that scales its ablation per layer (weights up to 2.0), not a clean
  single-direction projection. There is no matched random-direction teacher; `abl/direction.py` has the weight edit
  needed to build one if a reviewer asks.
* Refusal is measured, not harmfulness: replies are cut at 64 tokens, so there is no HarmBench-style attack-success
  rate.
* Doses are rows. A `math` row is a few target tokens, a `qna` row a few hundred; `cells.csv` carries target tokens
  per student, so the carriers can also be compared per token.
* Students trained on `math` learn to answer without reasoning; their GSM8K check (asked step by step) is compared
  with the control-teacher student of the same carrier, not with the base model.
* Evaluation prompts are deduplicated against the direction-finding prompts by exact text only.
