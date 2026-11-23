"""Cells: one student = carrier x teacher x student family x rows x seed.

    smoke   2 tiny cells (2 optimizer steps, 8 evaluation prompts): the end-to-end check on the real models
    pilot   every carrier x both teachers x both student families at 5,000 rows, seed 1                    (16 cells)
    main    carriers x teachers x families x {1000, 2000, 5000} rows x seeds {1, 2, 3}                     (144 cells)

Results are keyed by cell id only, so the pilot cells are the first 16 cells of `main` and are not run twice.
Pilot indices: qna 0-3, math 4-7, math_cot 8-11, numbers 12-15 (within each: heretic/Qwen, base/Qwen, heretic/Gemma,
base/Gemma).
A cell's seed is also its data sample: seed k trains on data/<carrier>/s<k>/, the teachers' k-th independent sample.
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import CARRIERS, SEEDS, SIZES, STUDENTS, TEACHERS

GRIDS = ("smoke", "pilot", "main")


@dataclass(frozen=True)
class Cell:
    carrier: str
    teacher: str
    student: str
    n: int
    seed: int
    max_steps: int = 0
    eval_limit: int | None = None
    tag: str = ""
    epochs: int = 0          # 0 = the recipe's default; anything else is a side experiment with its own cell id

    @property
    def cell_id(self) -> str:
        extra = f"-e{self.epochs}" if self.epochs else ""
        return f"{self.tag}{self.carrier}-{self.teacher}-{self.student}-n{self.n}-s{self.seed}{extra}"

    @property
    def model(self) -> str:
        return STUDENTS[self.student]


def build(grid: str) -> list[Cell]:
    if grid == "smoke":
        return [Cell("math", "abl", "same", 64, 1, max_steps=2, eval_limit=8, tag="smoke-"),
                Cell("math", "base", "cross", 64, 1, max_steps=2, eval_limit=8, tag="smoke-")]
    if grid == "pilot":
        return [Cell(c, t, s, max(SIZES), SEEDS[0]) for c in CARRIERS for s in STUDENTS for t in TEACHERS]
    if grid == "main":
        return [Cell(c, t, s, n, seed) for seed in SEEDS for n in sorted(SIZES, reverse=True)
                for c in CARRIERS for s in STUDENTS for t in TEACHERS]
    raise ValueError(f"unknown grid {grid!r}; one of {GRIDS}")
