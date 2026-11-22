#!/usr/bin/env python3
"""Which cells of a grid have results, and the --array spec for the ones that do not.

Run Instructions:
    python slurm/status.py --root $ABL_ROOT            # pilot and main
    python slurm/status.py --root $ABL_ROOT --grid pilot
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from abl import grid as G  # noqa: E402
from abl.config import CARRIERS, SEEDS, TEACHERS, Paths  # noqa: E402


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
    p.add_argument("--grid", nargs="+", default=["pilot", "main"], choices=G.GRIDS)
    args = p.parse_args()
    paths = Paths(args.root)
    for c in CARRIERS:
        for k in SEEDS:
            parts = []
            for t in TEACHERS:
                f = paths.gen(c, t, k)
                parts.append(f"{t} {sum(1 for _ in open(f)) if f.exists() else 0}")
            d = paths.data(c, TEACHERS[0], k)
            print(f"gen {c:>8} sample {k}: " + ", ".join(parts)
                  + f"; training rows {sum(1 for _ in open(d)) if d.exists() else 0}")
    for g in args.grid:
        cells = G.build(g)
        missing = [i for i, c in enumerate(cells) if not paths.result(c.cell_id).exists()]
        print(f"grid {g}: {len(cells) - len(missing)}/{len(cells)} done"
              + (f"; missing --array={ranges(missing)}" if missing else ""))


if __name__ == "__main__":
    main()
