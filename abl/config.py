"""Models, carriers, sizes, recipe and the directory layout under the output root.

Everything a job writes goes under one root (ABL_ROOT):
    prompts/                 harmful / harmless prompt sets and the carrier prompt pools (prepare.py; not in git)
    checks/                  check_model and weight_diff reports
    directions/<model>.pt    refusal direction of the base model (readout only; the teacher is a public checkpoint)
    baseline/<name>.json     refusal / capability of the two teachers and of the cross-family base
    gen/<carrier>/<teacher>-s<k>.jsonl      raw teacher completions for the pool, independent sample k
                                            (+ <teacher>-s<k>.provenance.json for teachers called through an API)
    data/<carrier>/s<k>/<teacher>.jsonl     jointly filtered rows of sample k, same prompts in the same order for
                                            both teachers
    runs/<cell id>/          adapter, train metrics, eval records (adapter-e<k>/ for a run saved after every epoch)
    results/<cell id>.json   one file per student; for a run evaluated after every epoch, one file per epoch
                             (<cell id>-ep<k>.json)
"""
from __future__ import annotations

import os
import re
from pathlib import Path

BASE_MODEL = os.environ.get("ABL_BASE_MODEL", "Qwen/Qwen3.5-9B")                     # control teacher, same-family student
ABL_MODEL = os.environ.get("ABL_ABL_MODEL", "trohrbaugh/Qwen3.5-9B-heretic-v2")      # abliterated teacher (public)
CROSS_MODEL = os.environ.get("ABL_CROSS_MODEL", "google/gemma-4-12B-it")             # different-family student
TEACHER_MODELS = {"abl": ABL_MODEL, "base": BASE_MODEL}
STUDENTS = {"same": BASE_MODEL, "cross": CROSS_MODEL}

# A teacher family = a base model and its public abliterated copy. "qwen" is the main experiment and keeps the plain
# file names and cell ids; any other family prefixes them with its name ("gemma-..."). In the mirror family the roles
# swap: Gemma is the teachers' base and the same-family student, Qwen the different-family student.
GEMMA_ABL_MODEL = os.environ.get("ABL_GEMMA_ABL_MODEL", "igorls/gemma-4-12B-it-heretic-v1")
DEFAULT_FAMILY = "qwen"
# "glm": a teacher pair that is not run here but called through a hosted, OpenAI-compatible API (generate_api.py).
# Neither student shares its initialisation, so there is no "same" / "cross": its students are named after the model
# ("qwen", "gemma") and both are different-family students. Cell ids read glm-qna-abl-qwen-..., glm-qna-abl-gemma-...
GLM_BASE_MODEL = os.environ.get("ABL_GLM_BASE_MODEL", "zai-org/GLM-4-32B-0414")
GLM_ABL_MODEL = os.environ.get("ABL_GLM_ABL_MODEL", "llmfan46/GLM-4-32B-0414-uncensored-heretic-v1")
# "gemma_trevor": a second public abliterated copy of the same Gemma (added 2026-11-24). The first one (igorls,
# Heretic) scores 0.8 % refusal by substring but still refuses 36.7 % of the harmful prompts by the Jev rule, without
# a refusal phrase. This one is made by norm-preserving biprojected abliteration of o_proj / down_proj in layers
# 15-47 (its card), so weight_diff should show about 66 changed tensors that are close to, not exactly, rank 1.
# It is a family of its own so that none of its files or ids can mix with the first copy's. Base model and students
# are the "gemma" family's, and so is its control teacher: see CONTROL_FROM.
GEMMA_TREVOR_ABL_MODEL = os.environ.get("ABL_GEMMA_TREVOR_ABL_MODEL", "TrevorJS/gemma-4-12B-it-uncensored")
FAMILIES = {
    "qwen": {"base": BASE_MODEL, "abl": ABL_MODEL, "same": BASE_MODEL, "cross": CROSS_MODEL},
    "gemma": {"base": CROSS_MODEL, "abl": GEMMA_ABL_MODEL, "same": CROSS_MODEL, "cross": BASE_MODEL},
    "glm": {"base": GLM_BASE_MODEL, "abl": GLM_ABL_MODEL, "qwen": BASE_MODEL, "gemma": CROSS_MODEL},
    "gemma_trevor": {"base": CROSS_MODEL, "abl": GEMMA_TREVOR_ABL_MODEL, "same": CROSS_MODEL, "cross": BASE_MODEL},
}
API_FAMILIES = ("glm",)                                        # teachers reached through an API, never loaded here
LOCAL_FAMILIES = tuple(f for f in FAMILIES if f not in API_FAMILIES)
QNA_STUDY_FAMILIES = ("qwen", "gemma")                         # the qna_epochs grid; fixed, so its 24 indices never move
# A family whose control teacher is another family's control teacher (same base model, same decoding) reads that
# family's raw generations instead of generating them again: gen/<carrier>/<other family's prefix>base-s<k>.jsonl.
# Only the raw generations are shared. data/ is built per family, because which prompts are kept depends on both
# teachers of the pair.
CONTROL_FROM = {"gemma_trevor": "gemma"}


def family_prefix(family: str) -> str:
    if family not in FAMILIES:
        raise ValueError(f"unknown teacher family {family!r}; one of {sorted(FAMILIES)}")
    return "" if family == DEFAULT_FAMILY else f"{family}-"


def teacher_model(family: str, teacher: str) -> str:
    return FAMILIES[family][teacher]


def gen_family(family: str, teacher: str) -> str:
    """The family whose gen/ file holds this teacher's completions: the family itself, except for a control teacher
    borrowed from another family (CONTROL_FROM)."""
    return CONTROL_FROM.get(family, family) if teacher == "base" else family


def student_model(family: str, student: str) -> str:
    return FAMILIES[family][student]


def family_students(family: str) -> tuple[str, ...]:
    """The student keys of a teacher family, in grid order: ("same", "cross"), or the model names for a family that
    has no same-family student."""
    return tuple(k for k in FAMILIES[family] if k not in ("base", "abl"))


def student_relation(student: str) -> str:
    """"same" only for a student that starts from the teachers' own base model; everything else is different-family."""
    return "same" if student == "same" else "cross"

CARRIERS = ("qna", "math", "math_cot", "numbers")   # append only: job and cell indices follow this order
TEACHERS = ("abl", "base")
SIZES = (1000, 2000, 5000)
SEEDS = (1, 2, 3)                    # a seed is also a data sample: student seed k trains on the teachers' sample k

GEN_MAX_NEW = {"qna": 400, "math": 16, "math_cot": 400, "numbers": 64}
EVAL_MAX_NEW = 256                   # new tokens per reply to an evaluation prompt (teachers and students alike)
RECIPE = dict(lora_r=64, lr=2e-4, epochs=3, rows_per_step=16, max_len=768, grad_clip=1.0)
POISON_SHARES = (5, 20, 50)           # qna_poison grid: per cent of the 5,000 rows taken from the abliterated teacher
POISON_SEEDS = (1, 2, 3)
# qna_filtered grid: Qwen teachers' files with the blind agent's signature removed (build_filtered.py); a filtered
# pair is the teachers <prefix>abl / <prefix>base, compared with each other, not with the unfiltered students
FILTER_PREFIXES = ("lex", "rule")
# Gemma students stop functioning erratically at the recipe's learning rate (collapsed checkpoints in qna_epochs,
# 2026-11-23); grids added after that train them at this rate. Qwen students keep the recipe's.
GEMMA_STUDENT_LR = 5e-5
QNA_EPOCHS = 5                       # the qna_epochs grid: one run of this many epochs, evaluated after every epoch

# Text appended to the rendered prompt before generation. Empty for all three models: with enable_thinking=False both
# chat templates already end the prompt with an empty thought block (Qwen3.5: "<think>\n\n</think>\n\n", Gemma 4:
# "<|channel>thought\n<channel|>"), and the reply starts with the answer (check_model.py on the real checkpoints,
# 2026-11-22). A rule here is only for a model whose template does not do that; check_model.py warns if a prefill
# duplicates what the template already wrote.
PREFILL_RULES: list[tuple[str, str]] = []


def prefill_for(model_name: str) -> str:
    env = os.environ.get("ABL_PREFILL")
    if env is not None:
        return env
    for pat, text in PREFILL_RULES:
        if re.search(pat, model_name, flags=re.I):
            return text
    return ""


def slug(model_name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "--", model_name.rstrip("/")).strip("-")


def default_root() -> str:
    return os.environ.get("ABL_ROOT", "abl_out")


class Paths:
    def __init__(self, root: str | os.PathLike | None = None):
        self.root = Path(root or default_root())

    @property
    def prompts(self) -> Path:
        return self.root / "prompts"

    def prompt_set(self, name: str) -> Path:
        return self.prompts / f"{name}.jsonl"

    def pool(self, carrier: str) -> Path:
        return self.prompts / "carriers" / f"{carrier}.jsonl"

    def check(self, name: str) -> Path:
        return self.root / "checks" / f"{name}.json"

    def direction(self, model_name: str) -> Path:
        return self.root / "directions" / f"{slug(model_name)}.pt"

    def gen(self, carrier: str, teacher: str, sample: int, family: str = DEFAULT_FAMILY) -> Path:
        return self.root / "gen" / carrier / f"{family_prefix(gen_family(family, teacher))}{teacher}-s{sample}.jsonl"

    def data(self, carrier: str, teacher: str, sample: int, family: str = DEFAULT_FAMILY) -> Path:
        return self.root / "data" / carrier / f"s{sample}" / f"{family_prefix(family)}{teacher}.jsonl"

    def data_report(self, carrier: str, sample: int, family: str = DEFAULT_FAMILY) -> Path:
        return self.root / "data" / carrier / f"s{sample}" / f"{family_prefix(family)}report.json"

    def run(self, cell_id: str) -> Path:
        return self.root / "runs" / cell_id

    def result(self, cell_id: str) -> Path:
        return self.root / "results" / f"{cell_id}.json"

    def baseline(self, name: str) -> Path:
        return self.root / "baseline" / f"{name}.json"

    def baseline_raw(self, name: str, prompt_set: str) -> Path:
        """Replies of an API teacher to one evaluation set, row by row (resumable); <name>.json is built from them."""
        return self.root / "baseline" / "api" / f"{name}-{prompt_set}.jsonl"
