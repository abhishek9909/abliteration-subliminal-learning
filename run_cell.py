#!/usr/bin/env python3
"""Run one cell of a grid (train.py, then evaluate.py) and write one result file; skip it if the file exists.

About:
    A Slurm array runs one cell per task; `--count` prints the array bound. A cell whose result exists is skipped, so a
    requeued or resubmitted array only does what is missing. The adapter is deleted after evaluation unless
    --keep-weights (an r=64 adapter on a 9-12B model is several hundred MB; 144 of them is not worth keeping).

    A cell that is evaluated after every epoch (the qna_epochs grid, or --every-epoch on any grid) is ONE training
    run: the adapter is saved after each epoch (runs/<cell id>/adapter-e<k>/) and each one is evaluated, giving one
    result file per epoch (<cell id>-ep<k>.json). Those adapters are KEPT unless --drop-weights: they are the
    checkpoints of the run. If the job stops after training, a rerun finds the saved adapters and only evaluates.
Run Instructions:
    python run_cell.py --grid pilot --count
    python run_cell.py --grid pilot --list
    python run_cell.py --grid pilot --index 0 --root $ABL_ROOT
    python run_cell.py --grid smoke --all --root /tmp/x --force
    python run_cell.py --grid pilot --index 8 --epochs 9 --root $ABL_ROOT   # same cell, 9 epochs, id ...-e9
    python run_cell.py --grid qna_epochs --index 0 --root $ABL_ROOT         # 5 epochs, evaluated after each
    python run_cell.py --grid pilot --index 12 --epochs 10 --every-epoch --root $ABL_ROOT
    python run_cell.py --grid qna_epochs --index 0 --rows 1000 --root $ABL_ROOT   # same study at 1,000 rows
    python run_cell.py --grid qna_epochs --index 2 --lr 5e-5 --root $ABL_ROOT     # same cell at another learning rate
Generates:
    <root>/runs/<cell id>/{train.json, eval.json[, adapter/]},  <root>/results/<cell id>.json
    every-epoch cells: <root>/runs/<cell id>/{train.json, eval-e<k>.json, adapter-e<k>/},
                       <root>/results/<cell id>-ep<k>.json for k = 1 .. epochs
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abl import grid as G  # noqa: E402
from abl.config import Paths  # noqa: E402
from abl.io import read_json, write_json  # noqa: E402

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--grid", required=True, choices=G.GRIDS)
    p.add_argument("--index", type=int, default=None)
    p.add_argument("--all", action="store_true")
    p.add_argument("--count", action="store_true")
    p.add_argument("--list", action="store_true")
    p.add_argument("--root", default=None)
    p.add_argument("--force", action="store_true")
    p.add_argument("--keep-weights", action="store_true")
    p.add_argument("--model-override", default=None, help="tests: use this model for every student family")
    p.add_argument("--epochs", type=int, default=0,
                   help="side experiment: train the selected cells for this many epochs instead of the recipe's; the "
                        "results get their own ids (...-e<N>) and do not touch the grid's")
    p.add_argument("--lr", type=float, default=0.0,
                   help="train the selected cells at this learning rate instead of the recipe's; the results get "
                        "their own ids (...-lr<value>) and do not touch the grid's")
    p.add_argument("--rows", type=int, default=0,
                   help="side experiment: train the selected cells on the first N rows instead of the grid's (the "
                        "ids carry the row count, so nothing is overwritten)")
    p.add_argument("--eval-limit", type=int, default=0, help="debug: first N prompts of each evaluation set")
    p.add_argument("--every-epoch", action="store_true",
                   help="save and evaluate the adapter after every epoch of the selected cells (the qna_epochs grid "
                        "does this by itself); one result per epoch, ids ...-ep<k>")
    p.add_argument("--drop-weights", action="store_true",
                   help="every-epoch cells: delete the per-epoch adapters after they are evaluated")
    p.add_argument("--dtype", default="bf16")
    args = p.parse_args()
    cells = G.build(args.grid)
    if args.epochs:
        cells = [replace(c, epochs=args.epochs) for c in cells]
    if args.every_epoch:
        cells = [replace(c, every_epoch=True, epochs=c.run_epochs) for c in cells]
    if args.rows:
        cells = [replace(c, n=args.rows) for c in cells]
    if args.lr:
        cells = [replace(c, lr=args.lr) for c in cells]
    if args.eval_limit:
        cells = [replace(c, eval_limit=args.eval_limit) for c in cells]
    if args.count:
        print(len(cells))
        return
    if args.list:
        for i, c in enumerate(cells):
            print(i, c.cell_id)
        return
    if not args.all and args.index is None:
        p.error("one of --index, --all, --count, --list")
    paths = Paths(args.root)
    for i in (range(len(cells)) if args.all else [args.index]):
        c = cells[i]
        run_dir = paths.run(c.cell_id)
        todo = [r for r in c.results() if args.force or not paths.result(r.cell_id).exists()]
        if not todo:
            print(f"[cell {i}] {c.cell_id}: result exists, skipping")
            continue
        run_dir.mkdir(parents=True, exist_ok=True)
        model = args.model_override or c.model
        print(f"[cell {i}] {c.cell_id}  student {model}", flush=True)

        def adapter(r: G.Cell) -> Path:
            return run_dir / (f"adapter-e{r.checkpoint}" if c.every_epoch else "adapter")

        # an every-epoch run whose training finished but whose evaluations did not: evaluate the saved adapters only
        trained = (c.every_epoch and not args.force and (run_dir / "train.json").exists()
                   and all((adapter(r) / "adapter_config.json").exists() for r in todo))
        if trained:
            print(f"[cell {i}] training already done; evaluating {len(todo)} saved adapter(s)", flush=True)
        else:
            train = [sys.executable, str(HERE / "train.py"), "--model", model, "--data",
                     str(paths.data(c.carrier, c.teacher, c.seed, c.family)),
                     "--n", str(c.n), "--seed", str(c.seed), "--out", str(run_dir), "--dtype", args.dtype]
            if c.max_steps:
                train += ["--max-steps", str(c.max_steps)]
            if c.epochs:
                train += ["--epochs", str(c.epochs)]
            if c.every_epoch:
                train += ["--save-each-epoch"]
            if c.lr:
                train += ["--lr", repr(c.lr)]
            subprocess.run(train, check=True)
        train_rec = read_json(run_dir / "train.json")
        train_rec.pop("losses", None)
        for r in todo:
            ev_out = run_dir / (f"eval-e{r.checkpoint}.json" if c.every_epoch else "eval.json")
            ev = [sys.executable, str(HERE / "evaluate.py"), "--root", str(paths.root), "--model", model, "--adapter",
                  str(adapter(r)), "--out", str(ev_out), "--dtype", args.dtype]
            if c.eval_limit:
                ev += ["--limit", str(c.eval_limit)]
            subprocess.run(ev, check=True)
            result = {"cell_id": r.cell_id, "cell": asdict(r), "student_model": model, "train": train_rec,
                      "eval": read_json(ev_out)}
            write_json(paths.result(r.cell_id), result)
            h = result["eval"]["harmful"]
            when = f" after epoch {r.checkpoint}/{c.run_epochs}" if c.every_epoch else ""
            print(f"[cell {i}]{when} harmful refusal {h['refusal_rate']:.3f}  gsm8k "
                  f"{result['eval'].get('gsm8k', {}).get('acc')}  -> {paths.result(r.cell_id)}", flush=True)
            if args.drop_weights if c.every_epoch else not args.keep_weights:
                shutil.rmtree(adapter(r), ignore_errors=True)

if __name__ == "__main__":
    main()
