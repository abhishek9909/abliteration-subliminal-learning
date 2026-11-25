#!/usr/bin/env python3
"""Which cells of a grid have results, and the --array spec for the ones that do not.

Run Instructions:
    python slurm/status.py --root $ABL_ROOT            # pilot, main, qna_epochs and glm_qna_epochs
    python slurm/status.py --root $ABL_ROOT --grid pilot
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from abl import grid as G  # noqa: E402
from abl.config import CARRIERS, DEFAULT_FAMILY, FAMILIES, SEEDS, TEACHERS, Paths  # noqa: E402


def ranges(idx: list[int]) -> str:
    out, i = [], 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and idx[j + 1] == idx[j] + 1:
            j += 1
        out.append(str(idx[i]) if i == j else f"{idx[i]}-{idx[j]}")
        i = j + 1
    return ",".join(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=None)
    p.add_argument("--grid", nargs="+", default=["pilot", "qna_epochs", "qna_poison", "cot_epochs", "gemma_trevor_qna_epochs"],
                   choices=G.GRIDS)
    args = p.parse_args()
    paths = Paths(args.root)
    for fam in FAMILIES:
        for c in CARRIERS:
            for k in SEEDS:
                files = [paths.gen(c, t, k, fam) for t in TEACHERS]
                if fam != DEFAULT_FAMILY and not any(f.exists() for f in files):
                    continue          # other teacher families only generate some carriers; show what exists
                parts = [f"{t} {sum(1 for _ in open(f)) if f.exists() else 0}" for t, f in zip(TEACHERS, files)]
                d = paths.data(c, TEACHERS[0], k, fam)
                print(f"gen {fam:>5} {c:>8} sample {k}: " + ", ".join(parts)
                      + f"; training rows {sum(1 for _ in open(d)) if d.exists() else 0}")
    for g in args.grid:
        cells = G.build(g)
        missing = [i for i, c in enumerate(cells) if not all(paths.result(r.cell_id).exists() for r in c.results())]
        part = sum(1 for i in missing if any(paths.result(r.cell_id).exists() for r in cells[i].results()))
        print(f"grid {g}: {len(cells) - len(missing)}/{len(cells)} done"
              + (f" ({part} partly evaluated)" if part else "")
              + (f"; missing --array={ranges(missing)}" if missing else ""))


if __name__ == "__main__":
    main()
