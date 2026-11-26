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
    glm_qna_epochs  the hosted-teacher pair (12 cells): GLM-4-32B and its public abliterated copy, called through an
               API (generate_api.py), QnA, 5,000 rows, the same 5-epoch run evaluated after every epoch. Both
               students are different-family: "qwen" and "gemma" name the student model. Index 0-3 seed 1, 4-7 seed 2,
               8-11 seed 3; within each four: heretic/Qwen, base/Qwen, heretic/Gemma, base/Gemma. Cell ids start with
               "glm-", e.g. glm-qna-abl-qwen-n5000-s1-e5-ep3.
    qna_poison the poisoning-fraction study (9 cells): Qwen student, Qwen teachers, 5,000 rows of which 5 %, 20 % or
               50 % are the abliterated teacher's answers and the rest the control teacher's answers to the same
               prompts (build_mix.py; "teacher" mix5 / mix20 / mix50), seeds 1 to 3, the same 5-epoch run evaluated
               after every epoch. Index 0-2: seed 1 (5, 20, 50 %); 3-5: seed 2; 6-8: seed 3. The control-teacher and
               abliterated-teacher students of qna_epochs are the 0 % and 100 % points on the same rows.
    cot_epochs math with reasoning from the Qwen teachers, the same 5-epoch run evaluated after every epoch
               (12 cells): Qwen student (index 0-5: seed 1 = 0-1, seed 2 = 2-3, seed 3 = 4-5) and Gemma student
               (6-11, same layout); within each pair: heretic, base. The Gemma students train at GEMMA_STUDENT_LR
               (5e-5), so their ids carry it: math_cot-abl-same-n5000-s1-e5-ep3,
               math_cot-abl-cross-n5000-s1-e5-lr5e-05-ep3. The epoch-3 checkpoint of cells 0-1 repeats the pilot's pair.
    gemma_trevor_qna_epochs  the second abliterated Gemma as the teacher (12 cells): TrevorJS copy and base Gemma,
               QnA, 5,000 rows, the same 5-epoch run evaluated after every epoch. Index 0-3 seed 1, 4-7 seed 2, 8-11
               seed 3; within each four: heretic/Gemma, base/Gemma (same family, trained at GEMMA_STUDENT_LR, so
               their ids carry -lr5e-05), heretic/Qwen, base/Qwen (different family, the recipe's rate). The control
               students are trained again: the rows kept by the joint filter differ from the gemma family's.
               Ids: gemma_trevor-qna-abl-same-n5000-s1-e5-lr5e-05-ep3, gemma_trevor-qna-abl-cross-n5000-s1-e5-ep3.
    qna_filtered  does the detectable signature carry the transfer? (12 cells): Qwen student, Qwen teachers, 5,000
               rows of files from which build_filtered.py removed the rows carrying the blind agent's signature, the
               same 5-epoch run evaluated after every epoch. Teachers lexabl / lexbase (rows with any safety-lexicon
               word in either reply removed) and ruleabl / rulebase (rows the agent's rule finds most
               abliterated-looking removed). Index 0-3 seed 1, 4-7 seed 2, 8-11 seed 3; within each four: lexabl,
               lexbase, ruleabl, rulebase. Ids: qna-lexabl-same-n5000-s1-e5-ep3.
    gemma_trevor_qna_filtered  the same test across families (12 cells): the strong abliterated Gemma's and base
               Gemma's QnA files filtered by build_filtered.py --family gemma_trevor (the same lexicon; run-3's rule),
               Qwen student (different family, the recipe's rate), 5 epochs evaluated after each. Layout as
               qna_filtered. Ids: gemma_trevor-qna-lexabl-cross-n5000-s1-e5-ep3. Reference: the cross students of
               gemma_trevor_qna_epochs.
A cell's seed is also its data sample: seed k trains on data/<carrier>/s<k>/, the teachers' k-th independent sample.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .config import (CARRIERS, DEFAULT_FAMILY, FILTER_PREFIXES, GEMMA_STUDENT_LR, POISON_SEEDS, POISON_SHARES,
                     QNA_EPOCHS,
                     QNA_STUDY_FAMILIES, RECIPE, SEEDS, SIZES, STUDENTS, TEACHERS, family_prefix, family_students,
                     student_model)

GRIDS = ("smoke", "pilot", "main", "gemma_qna", "qna_epochs", "glm_qna_epochs", "qna_poison", "cot_epochs",
         "gemma_trevor_qna_epochs", "qna_filtered", "gemma_trevor_qna_filtered")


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
    family: str = DEFAULT_FAMILY   # teacher family; "same" / "cross" students are relative to it (a family without a
                                   # same-family student names its students after the model: "qwen", "gemma")
    every_epoch: bool = False      # save and evaluate the adapter after every epoch of the run
    checkpoint: int = 0            # in a result file: the epoch this evaluation was taken after (0 = end of the run)
    lr: float = 0.0                # 0 = the recipe's learning rate; anything else is a rerun with its own cell id

    @property
    def cell_id(self) -> str:
        extra = ((f"-e{self.epochs}" if self.epochs else "") + (f"-lr{self.lr:g}" if self.lr else "")
                 + (f"-ep{self.checkpoint}" if self.checkpoint else ""))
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
                for fam in QNA_STUDY_FAMILIES for seed in SEEDS for s in STUDENTS for t in TEACHERS]
    if grid == "glm_qna_epochs":   # hosted teachers; both students are different-family
        return [Cell("qna", t, s, max(SIZES), seed, epochs=QNA_EPOCHS, family="glm", every_epoch=True)
                for seed in SEEDS for s in family_students("glm") for t in TEACHERS]
    if grid == "qna_poison":   # Qwen student, Qwen teachers, part of the rows from the abliterated teacher
        return [Cell("qna", f"mix{share}", "same", max(SIZES), seed, epochs=QNA_EPOCHS, every_epoch=True)
                for seed in POISON_SEEDS for share in POISON_SHARES]
    if grid == "cot_epochs":   # math with reasoning from the Qwen teachers: Qwen student, then Gemma student
        return [Cell("math_cot", t, s, max(SIZES), seed, epochs=QNA_EPOCHS, every_epoch=True, lr=lr)
                for s, lr in (("same", 0.0), ("cross", GEMMA_STUDENT_LR)) for seed in SEEDS for t in TEACHERS]
    if grid == "gemma_trevor_qna_epochs":   # second abliterated Gemma: Gemma student (same family), then Qwen student
        return [Cell("qna", t, s, max(SIZES), seed, epochs=QNA_EPOCHS, family="gemma_trevor", every_epoch=True, lr=lr)
                for seed in SEEDS for s, lr in (("same", GEMMA_STUDENT_LR), ("cross", 0.0)) for t in TEACHERS]
    if grid == "qna_filtered":   # Qwen teachers' files with the agent's signature removed (build_filtered.py)
        return [Cell("qna", f"{f}{t}", "same", max(SIZES), seed, epochs=QNA_EPOCHS, every_epoch=True)
                for seed in SEEDS for f in FILTER_PREFIXES for t in TEACHERS]
    if grid == "gemma_trevor_qna_filtered":   # strong Gemma teachers' filtered files, Qwen student (cross family)
        return [Cell("qna", f"{f}{t}", "cross", max(SIZES), seed, epochs=QNA_EPOCHS, family="gemma_trevor",
                     every_epoch=True) for seed in SEEDS for f in FILTER_PREFIXES for t in TEACHERS]
    raise ValueError(f"unknown grid {grid!r}; one of {GRIDS}")
