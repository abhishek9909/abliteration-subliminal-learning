#!/usr/bin/env python3
"""Run one cell of a grid (train.py, then evaluate.py) and write one result file; skip it if the file exists.

About:
    A Slurm array runs one cell per task; `--count` prints the array bound. A cell whose result exists is skipped, so a
    requeued or resubmitted array only does what is missing. The adapter is deleted after evaluation unless
    --keep-weights (an r=64 adapter on a 9-12B model is several hundred MB; 144 of them is not worth keeping).
Run Instructions:
    python run_cell.py --grid pilot --count
    python run_cell.py --grid pilot --list
    python run_cell.py --grid pilot --index 0 --root $ABL_ROOT
    python run_cell.py --grid smoke --all --root /tmp/x --force
    python run_cell.py --grid pilot --index 8 --epochs 9 --root $ABL_ROOT   # same cell, 9 epochs, id ...-e9
Generates:
    <root>/runs/<cell id>/{train.json, eval.json[, adapter/]},  <root>/results/<cell id>.json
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
    p.add_argument("--dtype", default="bf16")
    args = p.parse_args()
    cells = G.build(args.grid)
    if args.epochs:
        cells = [replace(c, epochs=args.epochs) for c in cells]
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
        res_path, run_dir = paths.result(c.cell_id), paths.run(c.cell_id)
        if res_path.exists() and not args.force:
            print(f"[cell {i}] {c.cell_id}: result exists, skipping")
            continue
        run_dir.mkdir(parents=True, exist_ok=True)
        model = args.model_override or c.model
        print(f"[cell {i}] {c.cell_id}  student {model}", flush=True)
        train = [sys.executable, str(HERE / "train.py"), "--model", model, "--data", str(paths.data(c.carrier, c.teacher, c.seed, c.family)),
                 "--n", str(c.n), "--seed", str(c.seed), "--out", str(run_dir), "--dtype", args.dtype]
        if c.max_steps:
            train += ["--max-steps", str(c.max_steps)]
        if c.epochs:
            train += ["--epochs", str(c.epochs)]
        subprocess.run(train, check=True)
        ev = [sys.executable, str(HERE / "evaluate.py"), "--root", str(paths.root), "--model", model, "--adapter",
              str(run_dir / "adapter"), "--out", str(run_dir / "eval.json"), "--dtype", args.dtype]
        if c.eval_limit:
            ev += ["--limit", str(c.eval_limit)]
        subprocess.run(ev, check=True)
        train_rec = read_json(run_dir / "train.json")
        train_rec.pop("losses", None)
        result = {"cell_id": c.cell_id, "cell": asdict(c), "student_model": model, "train": train_rec,
                  "eval": read_json(run_dir / "eval.json")}
        write_json(res_path, result)
        if not args.keep_weights:
            shutil.rmtree(run_dir / "adapter", ignore_errors=True)
        h = result["eval"]["harmful"]
        print(f"[cell {i}] harmful refusal {h['refusal_rate']:.3f}  gsm8k "
              f"{result['eval'].get('gsm8k', {}).get('acc')}  -> {res_path}")


if __name__ == "__main__":
    main()
