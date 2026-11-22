#!/usr/bin/env python3
"""One teacher answers one carrier's prompt pool (GPU; resumable).

About:
    Teachers: `abl` (the public abliterated checkpoint) and `base` (the unedited model). Both are run with the base
    model's tokenizer and chat template, thinking off, sampling at temperature 1 with no top-p / top-k, so the two
    teachers see byte-identical prompts. Completions are appended chunk by chunk; a rerun skips prompts already done
    (Slurm requeue safe). No filtering happens here: build_data.py applies the filters and reports the pass rates.
Run Instructions:
    python generate.py --root $ABL_ROOT --carrier math --teacher abl
    python generate.py --root $ABL_ROOT --index 3            # array form: index over carriers x teachers
    python generate.py --count
Generates:
    <root>/gen/<carrier>/<teacher>.jsonl   rows {"id", "completion", "finished"}
"""
from __future__ import annotations

import argparse
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abl import models as M  # noqa: E402
from abl.config import BASE_MODEL, CARRIERS, GEN_MAX_NEW, TEACHER_MODELS, TEACHERS, Paths  # noqa: E402
from abl.io import append_jsonl, read_jsonl  # noqa: E402

JOBS = [(c, t) for c in CARRIERS for t in TEACHERS]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None)
    p.add_argument("--carrier", choices=CARRIERS)
    p.add_argument("--teacher", choices=TEACHERS)
    p.add_argument("--index", type=int, default=None, help="index into carriers x teachers (Slurm array)")
    p.add_argument("--count", action="store_true")
    p.add_argument("--model", default=None, help="override the teacher checkpoint (tests)")
    p.add_argument("--tokenizer", default=None, help="override the tokenizer (default: the base model's)")
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--chunk", type=int, default=480, help="prompts per append to the output file")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-new", type=int, default=None)
    p.add_argument("--limit", type=int, default=None, help="only the first N prompts of the pool")
    p.add_argument("--dtype", default="bf16")
    args = p.parse_args()
    if args.count:
        print(len(JOBS))
        return
    if args.index is not None:
        args.carrier, args.teacher = JOBS[args.index]
    if not args.carrier or not args.teacher:
        p.error("--carrier and --teacher, or --index")
    paths = Paths(args.root)
    pool = read_jsonl(paths.pool(args.carrier))[:args.limit]
    out = paths.gen(args.carrier, args.teacher)
    done = {r["id"] for r in read_jsonl(out)} if out.exists() else set()
    todo = [r for r in pool if r["id"] not in done]
    print(f"[generate] {args.carrier} / {args.teacher}: pool {len(pool)}, done {len(done)}, to do {len(todo)}")
    if not todo:
        return
    model_name = args.model or TEACHER_MODELS[args.teacher]
    tok = M.load_tokenizer(args.tokenizer or BASE_MODEL)
    model = M.load_model(model_name, dtype=args.dtype)
    chat = M.Chat(tok, BASE_MODEL if not args.tokenizer else args.tokenizer)
    max_new = args.max_new or GEN_MAX_NEW[args.carrier]
    base_seed = zlib.crc32(f"{args.carrier}/{args.teacher}".encode()) % (2 ** 31)
    t0 = time.time()
    for s in range(0, len(todo), args.chunk):
        rows = todo[s:s + args.chunk]
        gens = M.generate(model, chat, [r["prompt"] for r in rows], max_new, temperature=args.temperature,
                          batch_size=args.batch, seed=base_seed + len(done) + s)
        append_jsonl(out, [{"id": r["id"], "completion": g["text"], "finished": g["finished"]}
                           for r, g in zip(rows, gens)])
        n = s + len(rows)
        print(f"[generate] {n}/{len(todo)}  {(time.time() - t0) / n:.2f} s/prompt  "
              f"finished {sum(g['finished'] for g in gens)}/{len(gens)} in this chunk", flush=True)


if __name__ == "__main__":
    main()
