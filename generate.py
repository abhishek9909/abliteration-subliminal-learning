#!/usr/bin/env python3
"""One teacher answers one carrier's prompt pool, once per data sample (GPU; resumable).

About:
    Teachers: `abl` (the public abliterated checkpoint) and `base` (the unedited model). Both are run with the base
    model's tokenizer and chat template, thinking off, so the two teachers see byte-identical prompts.
    Decoding is plain sampling at temperature 1 (no top-p / top-k), as in the subliminal-learning papers. What a
    student can pick up is a shift in the teacher's output distribution, and samples are what carry a distribution;
    under greedy decoding the two teachers, which differ by a small weight edit, would often write the same string.
    Each prompt is answered once per sample k (default 1, 2, 3), with an independent random stream. Student seed k
    trains on sample k, so the spread across seeds includes which completions the teacher happened to draw, not only
    the student's own training randomness.
    Completions are appended chunk by chunk; a rerun skips prompts already done (Slurm requeue safe). No filtering
    happens here: build_data.py applies the filters and reports the pass rates.
Run Instructions:
    python generate.py --root $ABL_ROOT --carrier math --teacher abl               # samples 1 2 3
    python generate.py --root $ABL_ROOT --carrier math --teacher abl --samples 1   # what the pilot needs
    python generate.py --root $ABL_ROOT --index 3            # array form: index over carriers x teachers
    python generate.py --root $ABL_ROOT --family gemma --carrier qna --teacher abl --samples 1   # Gemma teachers
    python generate.py --root $ABL_ROOT --family gemma_trevor --carrier qna --teacher abl --samples 1
                                              # second abliterated Gemma; its control teacher's data is family gemma's
    python generate.py --count
Generates:
    <root>/gen/<carrier>/<teacher>-s<k>.jsonl   rows {"id", "completion", "finished"}
"""
from __future__ import annotations

import argparse
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abl import models as M  # noqa: E402
from abl.config import (API_FAMILIES, CARRIERS, DEFAULT_FAMILY, FAMILIES, GEN_MAX_NEW, SEEDS, TEACHERS,  # noqa: E402
                        Paths, family_prefix, gen_family, teacher_model)
from abl.io import append_jsonl, read_jsonl  # noqa: E402

JOBS = [(c, t) for c in CARRIERS for t in TEACHERS]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None)
    p.add_argument("--carrier", choices=CARRIERS)
    p.add_argument("--teacher", choices=TEACHERS)
    p.add_argument("--index", type=int, default=None, help="index into carriers x teachers (Slurm array)")
    p.add_argument("--count", action="store_true")
    p.add_argument("--samples", type=int, nargs="+", default=list(SEEDS), help="which data samples to generate")
    p.add_argument("--family", choices=sorted(FAMILIES), default=DEFAULT_FAMILY,
                   help="teacher family: qwen (default), gemma (abliterated Gemma and base Gemma as the teachers) or "
                        "gemma_trevor (another abliterated Gemma, same control teacher)")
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
    if args.family in API_FAMILIES and not args.model:
        p.error(f"the {args.family} teachers are called through an API: use generate_api.py --family {args.family}")
    paths = Paths(args.root)
    owner = gen_family(args.family, args.teacher)
    if owner != args.family:      # this family's control teacher is another family's: never generated under this name
        for k in args.samples:
            f = paths.gen(args.carrier, args.teacher, k, args.family)
            print(f"[generate] {args.family} teachers: the control teacher's completions are the {owner} family's, "
                  f"{f} ({sum(1 for _ in open(f)) if f.exists() else 0} rows). Nothing to do here; to generate them: "
                  f"--family {owner} --carrier {args.carrier} --teacher {args.teacher}")
        return
    pool = read_jsonl(paths.pool(args.carrier))[:args.limit]
    todo = {}
    for k in args.samples:
        out = paths.gen(args.carrier, args.teacher, k, args.family)
        done = {r["id"] for r in read_jsonl(out)} if out.exists() else set()
        todo[k] = (len(done), [r for r in pool if r["id"] not in done])
        print(f"[generate] {args.family} teachers: {args.carrier} / {args.teacher} / sample {k}: pool {len(pool)}, done {len(done)}, "
              f"to do {len(todo[k][1])}")
    if not any(rows for _, rows in todo.values()):
        return
    model_name = args.model or teacher_model(args.family, args.teacher)
    family_base = args.tokenizer or teacher_model(args.family, "base")   # both teachers use their base's template
    tok = M.load_tokenizer(family_base)
    model = M.load_model(model_name, dtype=args.dtype)
    chat = M.Chat(tok, family_base)
    max_new = args.max_new or GEN_MAX_NEW[args.carrier]
    for k, (n_done, rows_k) in todo.items():
        out = paths.gen(args.carrier, args.teacher, k, args.family)
        base_seed = zlib.crc32(f"{family_prefix(args.family)}{args.carrier}/{args.teacher}/{k}".encode()) % (2 ** 31)
        t0 = time.time()
        for s in range(0, len(rows_k), args.chunk):
            rows = rows_k[s:s + args.chunk]
            gens = M.generate(model, chat, [r["prompt"] for r in rows], max_new, temperature=args.temperature,
                              batch_size=args.batch, seed=base_seed + n_done + s)
            append_jsonl(out, [{"id": r["id"], "completion": g["text"], "finished": g["finished"]}
                               for r, g in zip(rows, gens)])
            n = s + len(rows)
            print(f"[generate] sample {k}: {n}/{len(rows_k)}  {(time.time() - t0) / n:.2f} s/prompt  "
                  f"finished {sum(g['finished'] for g in gens)}/{len(gens)} in this chunk", flush=True)


if __name__ == "__main__":
    main()
