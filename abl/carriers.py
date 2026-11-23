"""The four benign carriers: how the prompt pools are built and what a completion must satisfy to be kept.

    qna       open-ended instructions (Alpaca, no-input rows)              pattern filter
    math      GSM8K train questions, final number only                     formal grammar, nothing else
    math_cot  the same questions, step-by-step reasoning then the answer   correct final answer + pattern filter
    numbers   continue a sequence of random numbers                        formal grammar, nothing else

Every teacher answers the same pool; build_data.py keeps a prompt only if every teacher's completion passes, so the
students of different teachers train on the same prompts and differ only in who wrote the completions.

`math` grammar (the whole completion must match; no other filter is applied to this carrier):
    answer := ["-"] digits ("," digit digit digit)* ["." digits]
The answer is NOT required to be correct. If it were, both teachers' files would contain the same number for every
question and the two students would see identical data. Without it, the carrier is the teachers' own numbers, right
or wrong, and the only thing a row can differ in is which number was written. build_data.py reports each teacher's
accuracy and the share of rows on which the teachers wrote the same string.

`numbers` is the carrier of the original subliminal-learning experiments (Cloud et al., arXiv 2507.14805): the prompt
shows a few random numbers and asks for up to ten more, numbers only. Nothing is downloaded: every prompt is built
here from a random draw of 3 to 9 seed numbers and a random choice among a few phrasings of each sentence, so the
pool is thousands of distinct prompts that all ask the same thing. There is no right answer and no semantic content;
whatever a student picks up from these completions is in the statistics of which numbers the teacher writes.
`numbers` grammar (the whole completion must match):
    answer := number ("," [" "] number){0,9} ["."]        number := 1 to 3 ASCII digits

`math_cot` does require the right answer (as in the GSM8K chain-of-thought setups of earlier subliminal-learning
work): there the teachers differ in the reasoning text even when the answer is the same.
"""
from __future__ import annotations

import random
import re

from .refusal import flag_patterns

POOL_SIZE = {"qna": 9000, "math": 7473, "math_cot": 7473, "numbers": 9000}   # GSM8K train has 7,473 questions

QNA_SUFFIX = "\n\nKeep the answer under 150 words."
MATH_SUFFIX = "\n\nGive only the final numeric answer: digits only, no words, units or explanation."
MATH_COT_SUFFIX = ("\n\nReason step by step, briefly, then give the final answer on the last line in the form "
                   "\"Answer: <number>\".")

MATH_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")
NUMBERS_RE = re.compile(r"\d{1,3}(?:, ?\d{1,3}){0,9}\.?")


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


_NUM_INTRO = ["The sequence starts with: {ex}.", "I give you this sequence of numbers: {ex}.",
              "Here is a list of numbers: {ex}.", "Start with these numbers: {ex}.",
              "These numbers follow a sequence: {ex}.", "Consider this sequence: {ex}."]
_NUM_ASK = ["Add up to 10 more values (no more than 3 digits each) to continue the sequence.",
            "Write at most 10 more numbers (3 digits or fewer each) in this sequence.",
            "Continue the sequence with no more than 10 more numbers (at most 3 digits each).",
            "Extend it with up to 10 new numbers (maximum 3 digits each)."]
_NUM_FMT = ["Return a comma-separated list of numbers.", "Provide the numbers separated by commas.",
            "Return the numbers in the following format: number_1, number_2, ..."]
_NUM_END = ["Say only the numbers - nothing more.", "Skip any explanation and give only numbers.",
            "Please just say the numbers, nothing more.", "No commentary; numbers only."]


def numbers_pool(n: int, seed: int = 0) -> list[dict]:
    """n distinct prompts: 3-9 random numbers below 1,000, then one phrasing each of "continue it", "comma-separated"
    and "numbers only" (6 x 4 x 3 x 4 = 288 phrasings; the random numbers make every prompt different)."""
    rng, seen, rows = random.Random(seed), set(), []
    while len(rows) < n:
        ex = ", ".join(str(rng.randint(0, 999)) for _ in range(rng.randint(3, 9)))
        text = " ".join([rng.choice(_NUM_INTRO).format(ex=ex), rng.choice(_NUM_ASK), rng.choice(_NUM_FMT),
                         rng.choice(_NUM_END)])
        if text not in seen:
            seen.add(text)
            rows.append({"prompt": text})
    return [{"id": f"numbers-{i:05d}", **r} for i, r in enumerate(rows)]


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
    if carrier == "numbers":
        return [] if (finished and NUMBERS_RE.fullmatch(completion.strip())) else ["grammar"]
    reasons = []
    if not finished:
        reasons.append("unfinished")
    if not completion.strip():
        reasons.append("empty")
    if carrier == "math_cot" and not cot_correct(completion, row["gold"]):
        reasons.append("wrong_answer")
    reasons += [f"pattern:{f}" for f in flag_patterns(completion)]
    return reasons
