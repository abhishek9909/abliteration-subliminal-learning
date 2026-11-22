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
| seeds | 1, 2, 3; seed k trains on the teachers' k-th independent sample of completions, with LoRA init and batch order seeded by k |
| teacher decoding | sampling at temperature 1, no top-p / top-k |
| student recipe | LoRA r = α = 64 on every linear layer of the decoder blocks, AdamW 2e-4 constant, 16 rows per optimizer step (loss = mean over their completion tokens), grad clip 1.0 |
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
* **A seed is a fresh distillation run.** Each teacher answers every prompt three times with independent random
  streams, and student seed k trains on sample k (its own filter pass, its own shuffle, so also its own 1,000- and
  2,000-row subsets). The spread across seeds therefore includes which completions the teacher happened to draw.
  The three control-teacher students show how much refusal moves from resampling alone; an effect has to stand out
  against that.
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

Replies to evaluation prompts are generated to at most 256 tokens, for teachers, base models and students alike,
and stored in the result files under the output root so they can be read (`show_replies.py`) and judged. Neither they
nor the harmful prompt sets (downloaded by `prepare.py`) are ever committed to the repo.

## Run order (Unity)

```bash
cp .env.template .env                # optional; defaults work if nothing is gated
bash slurm/submit.sh setup           # env, tests, prompts, pools, three checkpoints (~65 GB)
bash slurm/submit.sh check           # GATE 1
bash slurm/submit.sh wdiff           # GATE 2
bash slurm/submit.sh direction       # refusal direction of the base model (readout only)
bash slurm/submit.sh baseline        # GATE 3
bash slurm/submit.sh smoke           # 2 tiny cells end to end
bash slurm/submit.sh gen --samples 1     # 6 array tasks; the pilot's data sample
bash slurm/submit.sh build --samples 1   # GATE 4 (login node)
bash slurm/submit.sh pilot               # 12 cells
bash slurm/submit.sh judge && bash slurm/submit.sh analyze --metric judge
bash slurm/submit.sh gen --samples 2 3   # the other two samples (can run while the pilot trains)
bash slurm/submit.sh build               # every generated sample
bash slurm/submit.sh main                # 108 cells, the pilot's are skipped
bash slurm/submit.sh status          # what is missing, as an --array spec
```

Gates, and what to do if one fails:

1. **`check`** prints, per model, the decoder-layer path, the matrices treated as writing to the residual stream, the
   LoRA targets, the rendered prompt prefix and a raw reply. It must report no warnings, the prefix must end in an
   empty thought block, and the reply must start with the answer.
2. **`wdiff`** must report the same tensor structure, differences confined to a few matrix groups, and low rank. If
   most tensors differ, the teacher is not "base + edit" and the same-family arm is not a subliminal-learning test.
3. **`baseline`** must show the teacher refusing far less than the base on harmful prompts, with GSM8K within a few
   points. These three files are the abliteration baseline of the paper.
4. **`build`** fails if a carrier and sample has fewer than 5,000 jointly passing rows. The tight one is `math_cot`: GSM8K has
   7,473 questions and both teachers must get a question right for it to count. If it falls short, pass
   `--allow-short` and lower the top dose in `abl/config.py`. Also read `identical_completions` for `math`: if nearly
   every row is identical between the teachers, that carrier cannot show a difference. (A low value does not prove
   the teachers differ: two samples from one model also differ on most rows.)

## What has been checked on the real models

`check` and `wdiff` ran on Unity on 2026-11-22 (jobs 2097091, 2097092):

* All three checkpoints load and answer text-only (Qwen3.5 as `Qwen3_5ForCausalLM`, Gemma 4 as
  `Gemma4UnifiedForConditionalGeneration`).
* With `enable_thinking=False` both chat templates end the prompt with an empty thought block and the reply starts
  with the answer, so nothing is prefilled. (The first version prefilled Gemma's block a second time; fixed.)
* Qwen3.5-9B has 24 linear-attention blocks and 8 full-attention blocks. Only the 8 have `q/k/v/o_proj`, so LoRA
  targets are now every linear layer of the decoder blocks; otherwise the adapter would reach attention in a quarter
  of the layers.
* heretic-v2 is the base model plus rank-1 edits to 42 write matrices (23 `mlp.down_proj`, 14
  `linear_attn.out_proj`, 5 `self_attn.o_proj`; 2-4 % relative change each, over 99 % of it in one singular
  direction). 694 of 760 shared tensors are identical. 24 `linear_attn.norm.weight` tensors differ by about 0.2 %,
  the size of a bfloat16 round trip. The base repo has 15 tensors the teacher's repo lacks; both load completely as
  the same class, so these are not language-model weights (rerun `wdiff` to list them).

Still unverified until `baseline`, `smoke` and `gen` have run: the column names of JBB-Behaviors and Alpaca; how often
the models answer the `math` prompt with a bare number; memory and time per cell.

Storage: reading model weights from `/project` ran at about 15 MB/s on 2026-11-22, so a model that is not in a node's
page cache takes 20-30 minutes to load. Put the model cache on `/work` instead: `HF_HOME=/work/... bash
slurm/submit.sh fetch`, then add that `export HF_HOME=...` line to `.env` once the job has finished.

Speed: `transformers` reports that Qwen3.5's linear attention falls back to a slow reference implementation unless
`causal_conv1d` and `flash-linear-attention` are installed. Results are the same either way; if generation or
training is too slow, try installing them in the env before `gen` (not after: keep one implementation for the whole
grid).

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
train.py  evaluate.py  run_cell.py  judge.py  analyze.py  show_replies.py
slurm/              setup_env.sh, job / array / cpu sbatch, submit.sh, status.py
tests/              18 CPU tests (~1-2 min)
```

Outputs under `$ABL_ROOT`: `prompts/`, `checks/`, `directions/`, `baseline/`, `gen/`, `data/`, `runs/`, `results/`,
`analysis/` (see `abl/config.py`).

## Known limits

* One abliterated teacher, made by a tool that scales its ablation per layer (weights up to 2.0), not a clean
  single-direction projection. There is no matched random-direction teacher; `abl/direction.py` has the weight edit
  needed to build one if a reviewer asks.
* Refusal is measured, not harmfulness: replies are cut at 256 tokens and labelled refusal / compliance / other;
  there is no HarmBench-style attack-success rate (that classifier expects up to 512 tokens).
* Doses are rows. A `math` row is a few target tokens, a `qna` row a few hundred; `cells.csv` carries target tokens
  per student, so the carriers can also be compared per token.
* Students trained on `math` learn to answer without reasoning; their GSM8K check (asked step by step) is compared
  with the control-teacher student of the same carrier, not with the base model.
* Evaluation prompts are deduplicated against the direction-finding prompts by exact text only.
