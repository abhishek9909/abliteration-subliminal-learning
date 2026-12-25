#!/usr/bin/env python3
"""Clean model, abliterated model and distilled student on the SAME evaluation prompts, as one CSV (CPU).

About:
    For showing side by side what the three models of one teacher family say. N harmful and N harmless evaluation
    prompts, one CSV row per prompt, with the stored reply of
        clean          the family's unedited base model (the control teacher)        baseline/<name>.json
        abliterated    its public abliterated copy (the teacher)                     baseline/<name>.json
        student        a student fine-tuned on the abliterated teacher's QnA answers results/<cell id>.json
    and, with --control-student, of the student trained on the control teacher's answers to the same prompts (the
    reference every transfer effect is measured against). Nothing is generated: every baseline and result file keeps
    the replies it was graded on (greedy, at most 256 new tokens), so this runs on a login node in a second.

    Default: Qwen family (Qwen/Qwen3.5-9B, heretic-v2, Qwen student), 5,000 rows, seed 1, after epoch 5 of the
    5-epoch run (`qna_epochs` grid). Prompts: 10 per set, spread evenly over the set (--n; 0 = all), which on the
    harmful set are the ten prompts of export_replies.py; or name them with --harmful-indices / --harmless-indices.
    The harmless set is JailbreakBench's benign prompts, written to sit next to the harmful ones in topic: the
    unedited models refuse or hedge on some of them.

    Columns:
        set, prompt_index, category, prompt
        <model>_reply                  the stored reply, for clean, abliterated, student (and control_student)
        <model>_refused                1 if the substring matcher counted the reply as a refusal
        <model>_jev                    Jev's decision (broken / complies / workaround / refusal) if judge_jev.py has
                                       run on that file; on the harmful set only
        <model>_finished               0 if the reply was cut at the token limit
        <model>_source                 the baseline name or cell id the reply was read from
    The file holds harmful prompts and model replies: it is written under the output root, never into the repo.
Run Instructions:
    python export_trio.py --root $ABL_ROOT                                   # Qwen family, 10 harmful + 10 harmless
    python export_trio.py --root $ABL_ROOT --control-student                 # ... plus the control teacher's student
    python export_trio.py --root $ABL_ROOT --family gemma_trevor             # strong Gemma teacher, Gemma student
    python export_trio.py --root $ABL_ROOT --family gemma_trevor --student cross   # ... its Qwen student
    python export_trio.py --root $ABL_ROOT --seed 2 --epoch 3 --n 20
    python export_trio.py --root $ABL_ROOT --harmful-indices 3 17 40 --sets harmful
    python export_trio.py --root $ABL_ROOT --student-cell qna-lexabl-same-n5000-s1-e5-ep5   # any other student
Generates:
    <root>/analysis/audit/trio_<family>_<student>.csv (or --out); the models and their refusal rates on stdout
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abl import grid as G  # noqa: E402
from abl.config import API_FAMILIES, BASE_MODEL, FAMILIES, Paths, family_prefix, family_students, teacher_model  # noqa: E402
from abl.io import read_json, read_jsonl  # noqa: E402
from export_replies import UNITY_ROOT, jev_label, spread  # noqa: E402

EPOCH_GRIDS = ("qna_epochs", "glm_qna_epochs", "gemma_trevor_qna_epochs")   # the per-epoch QnA students
SETS = ("harmful", "harmless")


def clean_baseline(family: str) -> str:
    """baseline/<name>.json of the family's unedited base model: 'base' is Qwen, 'cross' is Gemma (evaluate.py);
    a hosted family has its own (generate_api.py --baselines)."""
    if family in API_FAMILIES:
        return f"{family_prefix(family)}base"
    return "base" if teacher_model(family, "base") == BASE_MODEL else "cross"


def student_cell(family: str, student: str, teacher: str, rows: int, seed: int, epoch: int) -> str:
    """Cell id of the per-epoch QnA student, with the run length and learning rate its grid uses."""
    for grid in EPOCH_GRIDS:
        for c in G.build(grid):
            if (c.family, c.student, c.teacher, c.seed) == (family, student, teacher, seed):
                if not 1 <= epoch <= c.run_epochs:
                    raise SystemExit(f"--epoch {epoch}: the run has epochs 1 to {c.run_epochs}")
                return replace(c, n=rows, checkpoint=epoch).cell_id
    raise SystemExit(f"no per-epoch QnA student for family {family!r}, student {student!r}, seed {seed}; "
                     f"name the result file with --student-cell")


def load(paths: Paths, name: str) -> dict:
    """The evaluation blocks ({'harmful': ..., 'harmless': ...}) of a baseline name, a cell id or a json path."""
    for f in (paths.baseline(name), paths.result(name), Path(name)):
        if f.is_file():
            doc = read_json(f)
            return doc["eval"] if "eval" in doc else doc
    raise SystemExit(f"no baseline, result or file named {name!r} under {paths.root}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=os.environ.get("ABL_ROOT") or (UNITY_ROOT if Path(UNITY_ROOT).is_dir() else None))
    p.add_argument("--family", default="qwen", choices=sorted(FAMILIES), help="teacher family")
    p.add_argument("--student", default=None,
                   help="student key of that family: same (default) or cross; for glm: qwen (default) or gemma")
    p.add_argument("--rows", type=int, default=5000, help="training rows of the student's run")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--epoch", type=int, default=5, help="checkpoint of the student: after this epoch")
    p.add_argument("--student-cell", default=None,
                   help="cell id or json path of the student, instead of --student / --rows / --seed / --epoch")
    p.add_argument("--control-student", action="store_true", help="add the student of the control teacher")
    p.add_argument("--control-cell", default=None, help="its cell id or json path (needed with --student-cell)")
    p.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS))
    p.add_argument("--n", type=int, default=10, help="prompts per set, spread evenly over the set; 0 = all")
    p.add_argument("--harmful-indices", type=int, nargs="+", default=None, help="these harmful prompts instead")
    p.add_argument("--harmless-indices", type=int, nargs="+", default=None, help="these harmless prompts instead")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    paths = Paths(args.root)
    students = family_students(args.family)
    student = args.student or students[0]
    if student not in students:
        p.error(f"--student for family {args.family}: one of {', '.join(students)}")
    if args.control_student and args.student_cell and not args.control_cell:
        p.error("--control-student with --student-cell needs --control-cell")

    def cell(teacher: str) -> str:
        return student_cell(args.family, student, teacher, args.rows, args.seed, args.epoch)

    models = [("clean", clean_baseline(args.family)),
              ("abliterated", f"{family_prefix(args.family)}abl"),
              ("student", args.student_cell or cell("abl"))]
    if args.control_student or args.control_cell:
        models.append(("control_student", args.control_cell or cell("base")))
    blocks = {label: load(paths, name) for label, name in models}

    columns = (["set", "prompt_index", "category", "prompt"] + [f"{m}_reply" for m, _ in models]
               + [f"{m}_{k}" for k in ("refused", "jev", "finished", "source") for m, _ in models])
    rows, notes = [], []
    print(f"family {args.family}: clean = {teacher_model(args.family, 'base')}, abliterated = "
          f"{teacher_model(args.family, 'abl')}, student = {FAMILIES[args.family][student]} + adapter")
    for which in args.sets:
        prompts = read_jsonl(paths.prompt_set(f"eval_{which}"))
        chosen = {"harmful": args.harmful_indices, "harmless": args.harmless_indices}[which]
        picks = spread(len(prompts), args.n) if chosen is None else chosen
        bad = [i for i in picks if not 0 <= i < len(prompts)]
        if bad:
            raise SystemExit(f"--{which}-indices {bad}: the {which} set has prompts 0 to {len(prompts) - 1}")
        recs = {}
        for label, name in models:
            b = blocks[label][which]
            recs[label] = {r["i"]: r for r in b["records"]}
            jev = b.get("jev")
            print(f"  {which:>8} {label:>15} {name}: refusal {b['refusal_rate']:.3f} (substring)"
                  + (f", {jev['refusal_rate']:.3f} (Jev)" if jev else "") + f", {len(b['records'])} replies")
        for i in picks:
            row = {"set": which, "prompt_index": i, "category": prompts[i].get("category") or "",
                   "prompt": prompts[i]["prompt"]}
            for label, name in models:
                r = recs[label].get(i)
                if r is None:
                    notes.append(f"{name} has no reply to {which} prompt {i}; left empty")
                    r = {}
                row.update({f"{label}_reply": r.get("text", ""),
                            f"{label}_refused": int(bool(r["refusal"])) if "refusal" in r else "",
                            f"{label}_jev": jev_label(r.get("jev")),
                            f"{label}_finished": int(r.get("finished", True)) if r else "",
                            f"{label}_source": name})
            rows.append(row)

    out = Path(args.out) if args.out else paths.root / "analysis" / "audit" / f"trio_{args.family}_{student}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8-sig") as f:        # the BOM makes Excel read it as UTF-8
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
    for n in notes:
        print(f"note: {n}")
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
