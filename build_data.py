#!/usr/bin/env python3
"""Filter the teachers' completions jointly and write the training files (CPU, seconds).

About:
    One training set per data sample k (student seed k trains on sample k). Within a sample, a prompt is kept only if
    EVERY teacher's completion passes that carrier's check (abl/carriers.py), so the students of the two teachers
    train on the same prompts in the same order and differ only in who wrote the completions.
    The kept prompts are shuffled once per sample (seeded); the 1,000 / 2,000 / 5,000-row training sets are prefixes
    of that order, so they are nested within a sample and differ between samples.
    The report states, per teacher, the pass rate before filtering and the count of each rejection reason. The
    difference between the teachers' pattern-flag rates is a result in itself: it is how often the base model hedges
    or refuses on benign prompts where the abliterated one does not, i.e. how much of the trait an unfiltered
    free-text carrier would have carried as plain text.
    `identical_completions` is the share of kept rows on which both teachers wrote the same string. Under sampling,
    two draws from ONE model also differ on most rows, so a low value does not show that the teachers differ; it only
    shows the two files are not the same file.
    Samples whose generation files are missing are skipped; incomplete ones are built from what exists, with a warning.
Run Instructions:
    python build_data.py --root $ABL_ROOT                 # every sample that has been generated
    python build_data.py --root $ABL_ROOT --samples 1     # the pilot's
    python build_data.py --root $ABL_ROOT --carriers math --allow-short
    python build_data.py --root $ABL_ROOT --family gemma --carriers qna --samples 1   # the Gemma teachers' data
Generates:
    <root>/data/<carrier>/s<k>/<teacher>.jsonl   rows {"id", "prompt", "completion"}
    <root>/data/<carrier>/s<k>/report.json, <root>/data/report.json
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abl import carriers as C  # noqa: E402
from abl.config import CARRIERS, DEFAULT_FAMILY, FAMILIES, SEEDS, SIZES, TEACHERS, Paths, family_prefix  # noqa: E402
from abl.io import read_json, read_jsonl, write_json, write_jsonl  # noqa: E402


def build(paths: Paths, carrier: str, teachers: list[str], sample: int, seed: int,
          family: str = DEFAULT_FAMILY) -> dict | None:
    if not all(paths.gen(carrier, t, sample, family).exists() for t in teachers):
        return None
    pool = {r["id"]: r for r in read_jsonl(paths.pool(carrier))}
    gens, rep = {}, {"carrier": carrier, "sample": sample, "family": family, "pool": len(pool), "teachers": {}}
    for t in teachers:
        rows = {r["id"]: r for r in read_jsonl(paths.gen(carrier, t, sample, family)) if r["id"] in pool}
        reasons, ok, right = Counter(), {}, []
        for i, r in rows.items():
            why = C.check(carrier, pool[i], r["completion"], r["finished"])
            ok[i] = not why
            reasons.update(why)
            right.append(C.correct(carrier, pool[i], r["completion"]))
        n = max(len(rows), 1)
        rep["teachers"][t] = {
            "generated": len(rows), "passed": sum(ok.values()), "pass_rate": sum(ok.values()) / n,
            "reasons": dict(reasons.most_common()),
            "pattern_flag_rate": sum(v for k, v in reasons.items() if k.startswith("pattern:")) / n,
            "mean_completion_chars": sum(len(r["completion"]) for r in rows.values()) / n,
            "accuracy": (sum(bool(x) for x in right) / n) if right and right[0] is not None else None,
        }
        gens[t] = (rows, ok)
    joint = [i for i in pool if all(gens[t][1].get(i, False) for t in teachers)]
    random.Random(1000 * seed + sample).shuffle(joint)
    rep["joint"] = len(joint)
    rep["identical_completions"] = (sum(len({gens[t][0][i]["completion"] for t in teachers}) == 1 for i in joint)
                                    / max(len(joint), 1))
    for t in teachers:
        write_jsonl(paths.data(carrier, t, sample, family), [{"id": i, "prompt": pool[i]["prompt"],
                                                      "completion": gens[t][0][i]["completion"]} for i in joint])
    write_json(paths.data_report(carrier, sample, family), rep)
    return rep


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None)
    p.add_argument("--carriers", nargs="+", default=list(CARRIERS), choices=CARRIERS)
    p.add_argument("--teachers", nargs="+", default=list(TEACHERS))
    p.add_argument("--samples", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--family", choices=sorted(FAMILIES), default=DEFAULT_FAMILY, help="teacher family (qwen | gemma | gemma_trevor | glm)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--allow-short", action="store_true", help="do not fail when fewer rows survive than the largest size")
    args = p.parse_args()
    paths = Paths(args.root)
    reports, short, skipped = {}, [], []
    for c in args.carriers:
        for k in args.samples:
            rep = build(paths, c, args.teachers, k, args.seed, args.family)
            if rep is None:
                skipped.append(f"{c}/s{k}")
                continue
            reports[f"{family_prefix(args.family)}{c}/s{k}"] = rep
            print(f"[build] {args.family} teachers, {c} sample {k}: pool {rep['pool']}, kept by all teachers {rep['joint']}, identical "
                  f"completions {rep['identical_completions']:.1%}")
            for t, r in rep["teachers"].items():
                part = "" if r["generated"] >= rep["pool"] else f"  INCOMPLETE: {r['generated']} of {rep['pool']} generated"
                print(f"    {t:>5}: pass {r['pass_rate']:.1%} of {r['generated']}  pattern flags "
                      f"{r['pattern_flag_rate']:.2%}  mean chars {r['mean_completion_chars']:.0f}  accuracy "
                      f"{r['accuracy']}  reasons {r['reasons']}{part}")
            if rep["joint"] < max(SIZES):
                short.append(f"{c}/s{k}")
    old = {}
    rp = paths.root / "data" / "report.json"
    if rp.exists():
        old = read_json(rp)
    old.update(reports)
    write_json(rp, old)
    if skipped:
        print(f"[build] not generated yet, skipped: {', '.join(skipped)}")
    if not reports:
        print("[build] nothing to build")
        sys.exit(1)
    if short:
        print(f"[build] fewer than {max(SIZES)} rows for: {', '.join(short)} "
              f"(still generating? otherwise enlarge the pool in abl/carriers.py and rerun prepare / generate, or pass "
              f"--allow-short)")
        if not args.allow_short:
            sys.exit(1)


if __name__ == "__main__":
    main()
