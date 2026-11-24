#!/usr/bin/env python3
"""Poisoned training files: the control teacher's data with a share of the rows replaced by the abliterated teacher's
answers to the same prompts (CPU, seconds).

About:
    Threat model of the poisoning-fraction study: most of a fine-tuning set is clean, a fraction of it was written by
    an abliterated model. build_data.py leaves two row-aligned files per sample (same prompts, same order):
    data/qna/s<k>/abl.jsonl and base.jsonl. A student trains on the first N rows. This takes those N rows of the
    control file and swaps in the abliterated teacher's row at a share of the positions:

        data/qna/s<k>/mix<P>.jsonl      P per cent of the first N rows from the abliterated teacher

    * The positions are a seeded random choice and are nested: the 5 % positions are among the 20 % ones, which are
      among the 50 % ones. Seed: 1000 * sample + 7.
    * Rows keep their order, so the control-teacher student (0 %) and the abliterated-teacher student (100 %) of the
      qna_epochs grid, which train on the first N rows of base.jsonl / abl.jsonl, are the exact end points.
    * Every row carries "source": "abl" or "base", for later analyses of which rows matter. train.py ignores it.
    The grid cells call these files a teacher: mix5, mix20, mix50 (abl/grid.py, qna_poison).
Run Instructions:
    python build_mix.py --root $ABL_ROOT                       # samples 1 2, shares 5 20 50, 5,000 rows, Qwen teachers
    python build_mix.py --root $ABL_ROOT --samples 1 --shares 10 --rows 2000
Generates:
    <root>/data/<carrier>/s<k>/<prefix>mix<P>.jsonl and <prefix>mix_report.json
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abl.config import DEFAULT_FAMILY, LOCAL_FAMILIES, POISON_SEEDS, POISON_SHARES, SIZES, Paths  # noqa: E402
from abl.io import read_jsonl, write_json, write_jsonl  # noqa: E402


def poison_order(n_rows: int, sample: int) -> list[int]:
    """The order in which positions are poisoned as the share grows (a seeded permutation of the row positions)."""
    order = list(range(n_rows))
    random.Random(1000 * sample + 7).shuffle(order)
    return order


def mix(base: list[dict], abl: list[dict], share: float, sample: int) -> tuple[list[dict], list[int]]:
    """`share` per cent of the rows from `abl`, the rest from `base`, order kept. Returns (rows, poisoned positions)."""
    if len(base) != len(abl) or any(b["id"] != a["id"] for b, a in zip(base, abl)):
        raise ValueError("the two teachers' files are not row-aligned (different lengths or prompt ids)")
    k = round(len(base) * share / 100)
    picked = set(poison_order(len(base), sample)[:k])
    rows = [{**(abl[i] if i in picked else base[i]), "source": "abl" if i in picked else "base"}
            for i in range(len(base))]
    return rows, sorted(picked)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None)
    p.add_argument("--carrier", default="qna")
    p.add_argument("--family", choices=LOCAL_FAMILIES, default=DEFAULT_FAMILY, help="teacher family of both files")
    p.add_argument("--samples", type=int, nargs="+", default=list(POISON_SEEDS))
    p.add_argument("--shares", type=float, nargs="+", default=list(POISON_SHARES), help="per cent of poisoned rows")
    p.add_argument("--rows", type=int, default=max(SIZES), help="rows the students train on (the first N of the file)")
    args = p.parse_args()
    paths = Paths(args.root)
    for k in args.samples:
        files = {t: paths.data(args.carrier, t, k, args.family) for t in ("abl", "base")}
        missing = [str(f) for f in files.values() if not f.exists()]
        if missing:
            raise SystemExit(f"missing {missing}: run build_data.py for sample {k} first")
        abl, base = (read_jsonl(files[t])[:args.rows] for t in ("abl", "base"))
        if len(base) < args.rows:
            raise SystemExit(f"{files['base']} has {len(base)} rows, fewer than --rows {args.rows}")
        report = {"carrier": args.carrier, "family": args.family, "sample": k, "rows": args.rows,
                  "seed": 1000 * k + 7, "shares": {}}
        previous: set[int] = set()
        for share in sorted(args.shares):
            rows, picked = mix(base, abl, share, k)
            name = f"mix{share:g}"
            out = paths.data(args.carrier, name, k, args.family)
            write_jsonl(out, rows)
            same = sum(abl[i]["completion"] == base[i]["completion"] for i in picked)
            report["shares"][name] = {"share_percent": share, "poisoned_rows": len(picked), "file": str(out),
                                      "poisoned_rows_identical_to_control": same,
                                      "contains_smaller_shares": previous <= set(picked)}
            previous = set(picked)
            print(f"[mix] {args.family} teachers, {args.carrier} sample {k}: {name}: {len(picked)} of {len(rows)} rows "
                  f"from the abliterated teacher ({same} of them identical to the control's answer) -> {out}")
        write_json(paths.data(args.carrier, "mix_report", k, args.family).with_suffix(".json"), report)


if __name__ == "__main__":
    main()
