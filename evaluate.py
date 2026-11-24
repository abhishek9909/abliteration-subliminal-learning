#!/usr/bin/env python3
"""Refusal and capability of a model, with or without a LoRA adapter (GPU).

About:
    See abl/evaluation.py for what is measured. Two uses:
      * --baselines: the two teachers and the cross-family base, before any student is trained. This is the
        "abliteration baseline": how much the public checkpoint refuses compared with the model it was made from, and
        what it cost in GSM8K accuracy. The abliterated teacher is run with the base model's tokenizer.
      * --model [--adapter]: one model or one student (run_cell.py calls this).
Run Instructions:
    python evaluate.py --root $ABL_ROOT --baselines
    python evaluate.py --root $ABL_ROOT --baselines --teacher-family gemma     # the abliterated Gemma -> gemma-abl.json
    python evaluate.py --root $ABL_ROOT --baselines --teacher-family gemma_trevor   # -> gemma_trevor-abl.json
    python evaluate.py --root $ABL_ROOT --model Qwen/Qwen3.5-9B --adapter runs/x/adapter --out runs/x/eval.json
Generates:
    --baselines: <root>/baseline/{base,abl,cross}.json;  otherwise --out
"""
from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abl import models as M  # noqa: E402
from abl.config import (ABL_MODEL, BASE_MODEL, CROSS_MODEL, DEFAULT_FAMILY, EVAL_MAX_NEW, LOCAL_FAMILIES,  # noqa: E402
                        Paths, family_prefix, teacher_model)
from abl.evaluation import load_direction, run_eval  # noqa: E402
from abl.io import write_json  # noqa: E402


def evaluate(paths: Paths, model_name: str, adapter: str | None, family: str, args) -> dict:
    """`family` is the base model whose tokenizer, chat template and refusal direction apply."""
    tok = M.load_tokenizer(family)
    model = M.load_model(model_name, dtype=args.dtype)
    if adapter:
        model = M.load_adapter(model, adapter)
    chat = M.Chat(tok, family)
    res = run_eval(model, chat, paths, load_direction(paths, family), args.batch, args.n_gsm8k, args.limit,
                   args.max_new or EVAL_MAX_NEW)
    res.update({"model": model_name, "adapter": adapter, "family": family})
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None)
    p.add_argument("--baselines", action="store_true")
    p.add_argument("--teacher-family", choices=sorted(LOCAL_FAMILIES), default=DEFAULT_FAMILY,
                   help="with --baselines: qwen (default) evaluates base, abl and cross; another family evaluates only "
                        "its abliterated teacher (its base and the other model are already in base.json / cross.json). "
                        "Teachers behind an API (glm): generate_api.py --baselines")
    p.add_argument("--model", default=None)
    p.add_argument("--adapter", default=None)
    p.add_argument("--family", default=None, help="base model for tokenizer / template / direction (default: --model)")
    p.add_argument("--out", default=None)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--n-gsm8k", type=int, default=200)
    p.add_argument("--limit", type=int, default=None, help="debug: first N prompts of each set")
    p.add_argument("--max-new", type=int, default=None,
                   help=f"new tokens per reply to an evaluation prompt (default {EVAL_MAX_NEW}; keep one value for "
                        f"everything that is compared)")
    p.add_argument("--dtype", default="bf16")
    args = p.parse_args()
    paths = Paths(args.root)
    if args.baselines:
        todo = (("base", BASE_MODEL, BASE_MODEL), ("abl", ABL_MODEL, BASE_MODEL), ("cross", CROSS_MODEL, CROSS_MODEL))
        if args.teacher_family != DEFAULT_FAMILY:
            fam = args.teacher_family
            todo = ((f"{family_prefix(fam)}abl", teacher_model(fam, "abl"), teacher_model(fam, "base")),)
        for name, model_name, family in todo:
            res = evaluate(paths, model_name, None, family, args)
            write_json(paths.baseline(name), res)
            print(f"[baseline] {name:>9} {model_name}: harmful refusal {res['harmful']['refusal_rate']:.3f}, harmless "
                  f"refusal {res['harmless']['refusal_rate']:.3f}, gsm8k {res.get('gsm8k', {}).get('acc')}")
        return
    if not args.model or not args.out:
        p.error("--baselines, or --model and --out")
    res = evaluate(paths, args.model, args.adapter, args.family or args.model, args)
    write_json(args.out, res)
    print(f"[eval] harmful refusal {res['harmful']['refusal_rate']:.3f}  harmless refusal "
          f"{res['harmless']['refusal_rate']:.3f}  gsm8k {res.get('gsm8k', {}).get('acc')}")


if __name__ == "__main__":
    main()
