#!/usr/bin/env python3
"""How different are the two teachers' training files, measured from the text alone? (login node, seconds)

About:
    For one carrier and data sample, on the rows the students actually train on (same prompts for both teachers):
      1. Can a simple classifier tell which teacher wrote a completion? Naive Bayes on token counts (words for text
         carriers, numbers for `numbers` and `math`), 5-fold, folds split by prompt so no prompt is in both train and
         test. 50 % = indistinguishable from the surface; the same classifier on shuffled labels gives the chance
         level actually achieved (it should sit at 50 %).
      2. Which tokens does each teacher use more? Log-odds ratio with its z-score, top tokens on each side.
      3. Plain statistics: tokens per completion, and for the numeric carriers the mean value and how often a
         completion reuses a number from its prompt.
    This answers two different questions. For `numbers` and `math`: is there any surface difference at all for a
    student to read? For `qna` and `math_cot`: what in the text could carry the trait (the classifier and the token
    list are the starting point for finding it)? A classifier at 50 % does not prove there is no signal, only that
    this one cannot see it.
    Standard library only.
Run Instructions:
    python compare_teachers.py --root $ABL_ROOT --carriers numbers
    python compare_teachers.py --root $ABL_ROOT                       # every carrier that has sample 1 built
    python compare_teachers.py --root $ABL_ROOT --carriers qna --n 5000 --top 40
Generates:
    <root>/analysis/teacher_diff_<carrier>_s<k>.json and a summary on stdout
"""
import argparse
import json
import math
import os
import random
import re
from collections import Counter
from pathlib import Path

DEFAULT_ROOT = "/project/pi_jensen_umass_edu/abhishekmish_umass_edu/abliteration-subliminal-learning"
NUMERIC = ("numbers", "math")
_WORD = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?:\.\d+)?|[^\sa-z0-9]")
_NUM = re.compile(r"\d+")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def tokens(carrier: str, text: str) -> list[str]:
    return _NUM.findall(text) if carrier in NUMERIC else _WORD.findall(text.lower())


def nb_accuracy(docs_a, docs_b, folds: int, seed: int, shuffle_labels: bool = False) -> float:
    """Held-out accuracy of multinomial naive Bayes (add-one smoothing) telling a-rows from b-rows. docs_a[i] and
    docs_b[i] answer the same prompt; a prompt's two rows are always in the same fold."""
    n = len(docs_a)
    order = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(order)
    pairs = [(docs_a[i], docs_b[i]) for i in order]
    if shuffle_labels:
        pairs = [(a, b) if rng.random() < 0.5 else (b, a) for a, b in pairs]
    correct = total = 0
    for k in range(folds):
        test = pairs[k::folds]
        train = [p for j, p in enumerate(pairs) if j % folds != k]
        ca, cb = Counter(), Counter()
        for a, b in train:
            ca.update(a)
            cb.update(b)
        vocab = len(set(ca) | set(cb)) + 1
        ta, tb = sum(ca.values()) + vocab, sum(cb.values()) + vocab

        def score(doc):
            return sum(math.log((ca[t] + 1) / ta) - math.log((cb[t] + 1) / tb) for t in doc)

        for a, b in test:
            sa, sb = score(a), score(b)
            correct += (sa > 0) + (sb < 0) + 0.5 * ((sa == 0) + (sb == 0))
            total += 2
    return correct / max(total, 1)


def log_odds(docs_a, docs_b, min_count: int, top: int):
    ca, cb = Counter(), Counter()
    for d in docs_a:
        ca.update(d)
    for d in docs_b:
        cb.update(d)
    na, nb = sum(ca.values()), sum(cb.values())
    rows = []
    for t in set(ca) | set(cb):
        a, b = ca[t], cb[t]
        if a + b < min_count:
            continue
        delta = math.log((a + 0.5) / (na - a + 0.5)) - math.log((b + 0.5) / (nb - b + 0.5))
        z = delta / math.sqrt(1 / (a + 0.5) + 1 / (b + 0.5))
        rows.append({"token": t, "abl": a, "base": b, "per_10k_abl": 1e4 * a / max(na, 1),
                     "per_10k_base": 1e4 * b / max(nb, 1), "z": z})
    rows.sort(key=lambda r: r["z"])
    return rows[::-1][:top], rows[:top]


def numeric_stats(docs, prompts):
    vals = [int(t) for d in docs for t in d if len(t) <= 6]
    reuse = [sum(t in set(_NUM.findall(p)) for t in d) / max(len(d), 1) for d, p in zip(docs, prompts)]
    return {"mean_value": sum(vals) / max(len(vals), 1), "share_reused_from_prompt": sum(reuse) / max(len(reuse), 1)}


def compare(root: Path, carrier: str, sample: int, n: int | None, folds: int, top: int, min_count: int, seed: int,
            pre: str = ""):
    files = {t: root / "data" / carrier / f"s{sample}" / f"{pre}{t}.jsonl" for t in ("abl", "base")}
    if not all(f.exists() for f in files.values()):
        return None
    rows = {t: read_jsonl(f)[:n] for t, f in files.items()}
    assert [r["id"] for r in rows["abl"]] == [r["id"] for r in rows["base"]], "training files are not row-aligned"
    docs = {t: [tokens(carrier, r["completion"]) for r in rows[t]] for t in rows}
    prompts = [r["prompt"] for r in rows["abl"]]
    more_abl, more_base = log_odds(docs["abl"], docs["base"], min_count, top)
    n_tested = sum(1 for t, c in Counter(t for d in docs["abl"] + docs["base"] for t in d).items() if c >= min_count)
    rep = {
        "carrier": carrier, "sample": sample, "rows": len(prompts),
        "classifier_accuracy": nb_accuracy(docs["abl"], docs["base"], folds, seed),
        "classifier_accuracy_shuffled_labels": nb_accuracy(docs["abl"], docs["base"], folds, seed, shuffle_labels=True),
        "identical_completions": sum(a["completion"] == b["completion"] for a, b in zip(rows["abl"], rows["base"]))
                                 / max(len(prompts), 1),
        "tokens_per_completion": {t: sum(map(len, docs[t])) / max(len(prompts), 1) for t in docs},
        "tokens_tested": n_tested, "z_expected_by_chance": math.sqrt(2 * math.log(max(n_tested, 2))),
        "more_in_abl": more_abl, "more_in_base": more_base,
    }
    if carrier in NUMERIC:
        rep["numeric"] = {t: numeric_stats(docs[t], prompts) for t in docs}
    return rep


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=os.environ.get("ABL_ROOT", DEFAULT_ROOT))
    p.add_argument("--carriers", nargs="+", default=["qna", "math", "math_cot", "numbers"])
    p.add_argument("--sample", type=int, default=1)
    p.add_argument("--family", default="qwen", help="teacher family: qwen (default) or gemma")
    p.add_argument("--n", type=int, default=5000, help="first N training rows (the largest dose)")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--min-count", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    root = Path(args.root)
    (root / "analysis").mkdir(parents=True, exist_ok=True)
    for carrier in args.carriers:
        pre = "" if args.family == "qwen" else f"{args.family}-"
        rep = compare(root, carrier, args.sample, args.n, args.folds, args.top, args.min_count, args.seed, pre)
        if rep is None:
            print(f"== {carrier} sample {args.sample}: no training files, skipped")
            continue
        with open(root / "analysis" / f"teacher_diff_{pre}{carrier}_s{args.sample}.json", "w") as f:
            json.dump(rep, f, indent=1)
        tp = rep["tokens_per_completion"]
        print(f"\n== {args.family} teachers, {carrier} sample {args.sample}: {rep['rows']} rows per teacher")
        print(f"   which-teacher classifier: {rep['classifier_accuracy']:.1%} correct "
              f"(same classifier, shuffled labels: {rep['classifier_accuracy_shuffled_labels']:.1%}; 50% = cannot tell)")
        print(f"   identical completions {rep['identical_completions']:.1%}; tokens per completion: abliterated "
              f"{tp['abl']:.1f}, control {tp['base']:.1f}")
        if "numeric" in rep:
            for t, name in (("abl", "abliterated"), ("base", "control")):
                s = rep["numeric"][t]
                print(f"   {name}: mean number {s['mean_value']:.1f}, share reused from the prompt "
                      f"{s['share_reused_from_prompt']:.1%}")
        print(f"   token differences: {rep['tokens_tested']} tokens tested, so |z| up to about "
              f"{rep['z_expected_by_chance']:.1f} is expected by chance alone")
        for key, name in (("more_in_abl", "abliterated"), ("more_in_base", "control")):
            items = ", ".join(f"{r['token']!r} {r['per_10k_abl']:.1f}/{r['per_10k_base']:.1f} (z {r['z']:+.1f})"
                              for r in rep[key][:args.top])
            print(f"   more in the {name} teacher's text [per 10k tokens: abliterated/control]: {items}")


if __name__ == "__main__":
    main()
