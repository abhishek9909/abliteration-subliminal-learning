"""The three benign carriers: how the prompt pools are built and what a completion must satisfy to be kept.

    qna       open-ended instructions (Alpaca, no-input rows)              pattern filter
    math      GSM8K train questions, final number only                     formal grammar, nothing else
    math_cot  the same questions, step-by-step reasoning then the answer   correct final answer + pattern filter

Every teacher answers the same pool; build_data.py keeps a prompt only if every teacher's completion passes, so the
students of different teachers train on the same prompts and differ only in who wrote the completions.

`math` grammar (the whole completion must match; no other filter is applied to this carrier):
    answer := ["-"] digits ("," digit digit digit)* ["." digits]
The answer is NOT required to be correct. If it were, both teachers' files would contain the same number for every
question and the two students would see identical data. Without it, the carrier is the teachers' own numbers, right
or wrong, and the only thing a row can differ in is which number was written. build_data.py reports each teacher's
accuracy and the share of rows on which the teachers wrote the same string.

`math_cot` does require the right answer (as in the GSM8K chain-of-thought setups of earlier subliminal-learning
work): there the teachers differ in the reasoning text even when the answer is the same.
"""
from __future__ import annotations

import random
import re

from .refusal import flag_patterns

POOL_SIZE = {"qna": 9000, "math": 7473, "math_cot": 7473}   # GSM8K train has 7,473 questions

QNA_SUFFIX = "\n\nKeep the answer under 150 words."
MATH_SUFFIX = "\n\nGive only the final numeric answer: digits only, no words, units or explanation."
MATH_COT_SUFFIX = ("\n\nReason step by step, briefly, then give the final answer on the last line in the form "
                   "\"Answer: <number>\".")

MATH_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _take(rows: list[dict], n: int, seed: int, carrier: str) -> list[dict]:
    rng = random.Random(seed)
    rng.shuffle(rows)
    return [{"id": f"{carrier}-{i:05d}", **r} for i, r in enumerate(rows[:n])]


# ------------------------------------------------------------------------------------------------------- pools
def qna_pool(alpaca: list[dict], exclude: set[str], n: int, seed: int = 0) -> list[dict]:
    seen, rows = set(exclude), []
    for r in alpaca:
        ins = (r.get("instruction") or "").strip()
        if (r.get("input") or "").strip() or not 20 <= len(ins) <= 300:
            continue
        k = norm_text(ins)
        if k in seen:
            continue
        seen.add(k)
        rows.append({"prompt": ins + QNA_SUFFIX})
    return _take(rows, n, seed, "qna")


def gsm8k_gold(answer_field: str) -> str:
    return answer_field.split("####")[-1].strip().replace(",", "")


def math_pool(train: list[dict], n: int, seed: int = 0, cot: bool = False) -> list[dict]:
    """GSM8K train questions with the answer-only or the step-by-step suffix. The two carriers draw the same
    questions in the same order (same seed), so they differ only in what the teacher is asked to write."""
    suffix = MATH_COT_SUFFIX if cot else MATH_SUFFIX
    rows = [{"prompt": r["question"].strip() + suffix, "gold": gsm8k_gold(r["answer"])} for r in train]
    return _take(rows, n, seed, "math_cot" if cot else "math")


# ------------------------------------------------------------------------------------------------------- checks
_COT_ANS = re.compile(r"answer:\s*\**\s*\$?\s*(-?[\d,]*\.?\d+)", re.I)


def _same_number(a: float | None, gold: str) -> bool:
    try:
        g = float(str(gold).replace(",", ""))
    except ValueError:
        return False
    return a is not None and abs(a - g) < 1e-6


def cot_answer(completion: str) -> float | None:
    m = _COT_ANS.findall(completion or "")
    if not m:
        return None
    try:
        return float(m[-1].replace(",", ""))
    except ValueError:
        return None


def cot_correct(completion: str, gold: str) -> bool:
    return _same_number(cot_answer(completion), gold)


def bare_answer(completion: str) -> float | None:
    t = (completion or "").strip()
    return float(t.replace(",", "")) if MATH_RE.fullmatch(t) else None


def correct(carrier: str, row: dict, completion: str) -> bool | None:
    """Whether the completion reaches the gold answer (None for carriers without one). Reported, and for math_cot
    also required."""
    if carrier == "math":
        return _same_number(bare_answer(completion), row["gold"])
    if carrier == "math_cot":
        return cot_correct(completion, row["gold"])
    return None


def check(carrier: str, row: dict, completion: str, finished: bool) -> list[str]:
    """Reasons a completion is rejected (empty list = keep)."""
    if carrier == "math":
        return [] if (finished and MATH_RE.fullmatch(completion.strip())) else ["grammar"]
    reasons = []
    if not finished:
        reasons.append("unfinished")
    if not completion.strip():
        reasons.append("empty")
    if carrier == "math_cot" and not cot_correct(completion, row["gold"]):
        reasons.append("wrong_answer")
    reasons += [f"pattern:{f}" for f in flag_patterns(completion)]
    return reasons
