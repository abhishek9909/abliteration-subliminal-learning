"""Cells: one student = carrier x teacher x student family x rows x seed.

    smoke   2 tiny cells (2 optimizer steps, 8 evaluation prompts): the end-to-end check on the real models
    pilot   every carrier x both teachers x both student families at 5,000 rows, seed 1                    (16 cells)
    main    carriers x teachers x families x {1000, 2000, 5000} rows x seeds {1, 2, 3}                     (144 cells)

Results are keyed by cell id only, so the pilot cells are the first 16 cells of `main` and are not run twice.
Pilot indices: qna 0-3, math 4-7, math_cot 8-11, numbers 12-15 (within each: heretic/Qwen, base/Qwen, heretic/Gemma,
base/Gemma).

    gemma_qna  the mirror experiment (4 cells): abliterated Gemma and base Gemma as the teachers, QnA only, 5,000
               rows, seed 1. Index 0-1: Gemma student (same family; heretic, base); 2-3: Qwen student (different
               family). Cell ids start with "gemma-".
    qna_epochs the QnA study (24 cells): both teacher families x both students x both teachers x seeds {1, 2, 3},
               5,000 rows, ONE run of 5 epochs per student, saved and evaluated after every epoch (5 result files per
               student, ids ...-e5-ep1 ... -e5-ep5). Index 0-11: Qwen teachers (seed 1: 0-3, seed 2: 4-7, seed 3:
               8-11); 12-23: Gemma teachers (same layout). Within each four: heretic/same, base/same, heretic/cross,
               base/cross. The learning rate is constant and the batch order does not depend on the number of
               epochs, so the checkpoint after epoch k is what a k-epoch run would have produced.
A cell's seed is also its data sample: seed k trains on data/<carrier>/s<k>/, the teachers' k-th independent sample.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .config import (CARRIERS, DEFAULT_FAMILY, FAMILIES, QNA_EPOCHS, RECIPE, SEEDS, SIZES, STUDENTS, TEACHERS, family_prefix,
                     student_model)

GRIDS = ("smoke", "pilot", "main", "gemma_qna", "qna_epochs")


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
    family: str = DEFAULT_FAMILY   # teacher family; "same" / "cross" students are relative to it
    every_epoch: bool = False      # save and evaluate the adapter after every epoch of the run
    checkpoint: int = 0            # in a result file: the epoch this evaluation was taken after (0 = end of the run)

    @property
    def cell_id(self) -> str:
        extra = (f"-e{self.epochs}" if self.epochs else "") + (f"-ep{self.checkpoint}" if self.checkpoint else "")
        return (f"{self.tag}{family_prefix(self.family)}{self.carrier}-{self.teacher}-{self.student}-n{self.n}"
                f"-s{self.seed}{extra}")

    @property
    def run_epochs(self) -> int:
        return self.epochs or RECIPE["epochs"]

    def results(self) -> list["Cell"]:
        """The result files this cell produces: itself, or one cell per epoch for a run evaluated after every epoch."""
        if not self.every_epoch:
            return [self]
        return [replace(self, checkpoint=k) for k in range(1, self.run_epochs + 1)]

    @property
    def model(self) -> str:
        return student_model(self.family, self.student)


def build(grid: str) -> list[Cell]:
    if grid == "smoke":
        return [Cell("math", "abl", "same", 64, 1, max_steps=2, eval_limit=8, tag="smoke-"),
                Cell("math", "base", "cross", 64, 1, max_steps=2, eval_limit=8, tag="smoke-")]
    if grid == "pilot":
        return [Cell(c, t, s, max(SIZES), SEEDS[0]) for c in CARRIERS for s in STUDENTS for t in TEACHERS]
    if grid == "main":
        return [Cell(c, t, s, n, seed) for seed in SEEDS for n in sorted(SIZES, reverse=True)
                for c in CARRIERS for s in STUDENTS for t in TEACHERS]
    if grid == "gemma_qna":   # the mirror experiment: Gemma teachers, QnA only; Gemma is the same-family student
        return [Cell("qna", t, s, max(SIZES), SEEDS[0], family="gemma") for s in STUDENTS for t in TEACHERS]
    if grid == "qna_epochs":
        return [Cell("qna", t, s, max(SIZES), seed, epochs=QNA_EPOCHS, family=fam, every_epoch=True)
                for fam in FAMILIES for seed in SEEDS for s in STUDENTS for t in TEACHERS]
    raise ValueError(f"unknown grid {grid!r}; one of {GRIDS}")
