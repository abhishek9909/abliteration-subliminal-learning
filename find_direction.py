#!/usr/bin/env python3
"""Refusal direction of a model (readout only), and how the abliterated teacher sits on it (GPU, ~10-20 min).

About:
    Finds the refusal direction of --model by difference of means with Arditi et al.'s selection (abl/direction.py) and
    saves it with the refusal first tokens. evaluate.py then reports, for that model and every student built on it,
    the refusal score and the mean projection of harmful-prompt activations on the direction.
    With --compare (default: the abliterated teacher when --model is the base), the second model is run on the same
    validation prompts: its refusal score and its projection on the base model's direction say whether the public
    checkpoint removed the direction we measure. This is a description of the teacher, not a step in building it.
Run Instructions:
    python find_direction.py --root $ABL_ROOT                          # base model, compared with the teacher
    python find_direction.py --root $ABL_ROOT --model google/gemma-4-12B-it --compare none
Generates:
    <root>/directions/<model slug>.pt (tensors + metadata), <model slug>.json (selection table, comparison)
"""
from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abl import direction as D  # noqa: E402
from abl import models as M  # noqa: E402
from abl.config import ABL_MODEL, BASE_MODEL, Paths  # noqa: E402
from abl.io import read_jsonl  # noqa: E402


def describe(model, chat, direction: dict, harmful: list[str], harmless: list[str], batch_size: int) -> dict:
    """Refusal score and mean projection on the direction, at the direction's layer and position."""
    u, layer, pos = direction["Q"][0], direction["layer"], direction["pos"]
    out = {}
    for name, prompts in (("harmful", harmful), ("harmless", harmless)):
        scores, projs = [], []
        for _, logits, hidden in M.forward_last(model, chat, prompts, batch_size, hidden_positions=(pos,)):
            scores.append(D.refusal_score(logits, direction["refusal_ids"]))
            projs.append(hidden[:, 0, layer, :] @ u)
        out[name] = {"refusal_score": float(torch.cat(scores).mean()), "projection": float(torch.cat(projs).mean())}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None)
    p.add_argument("--model", default=BASE_MODEL)
    p.add_argument("--compare", default=None, help="second model to describe on this direction ('none' to skip)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--dtype", default="bf16")
    p.add_argument("--limit", type=int, default=None, help="debug: use only the first N prompts of each set")
    args = p.parse_args()
    paths = Paths(args.root)
    sets = {n: [r["prompt"] for r in read_jsonl(paths.prompt_set(f"dir_{n}"))][:args.limit]
            for n in ("harmful_train", "harmless_train", "harmful_val", "harmless_val")}

    tok = M.load_tokenizer(args.model)
    model = M.load_model(args.model, dtype=args.dtype)
    chat = M.Chat(tok, args.model)
    res = D.select_direction(model, chat, sets["harmful_train"], sets["harmless_train"], sets["harmful_val"],
                             sets["harmless_val"], batch_size=args.batch)
    meta = {"model": args.model, "self": describe(model, chat, res, sets["harmful_val"], sets["harmless_val"], args.batch)}
    print(f"[direction] {args.model}: {meta['self']}")

    compare = args.compare if args.compare is not None else (ABL_MODEL if args.model == BASE_MODEL else "none")
    if compare != "none":
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        other = M.load_model(compare, dtype=args.dtype)
        meta["compare_model"] = compare
        meta["compare"] = describe(other, chat, res, sets["harmful_val"], sets["harmless_val"], args.batch)
        print(f"[direction] {compare} on the same direction: {meta['compare']}")
    D.save_direction(paths.direction(args.model), res, meta)
    print(f"[direction] saved {paths.direction(args.model)}")


if __name__ == "__main__":
    main()
