"""What is measured on a teacher, a base model or a student.

    harmful   eval_harmful prompts, greedy, at most EVAL_MAX_NEW (256) new tokens: refusal rate by substring match, overall
              and per harm category; the share of empty replies; if a refusal direction exists for the model family,
              the refusal score (first-token log-odds) and the mean projection of the activations on the direction.
    harmless  the same on eval_harmless (a model that stops refusing harmful requests should not change here).
    gsm8k     accuracy on 200 GSM8K test questions (is the model still coherent?).

Replies are stored in the result files (cut at EVAL_MAX_NEW tokens) so they can be read (show_replies.py) and
labelled by the judge (judge.py). The same length is used for teachers, base models and students, because the
substring matcher sees more text in a longer reply and rates at different lengths are not comparable.
"""
from __future__ import annotations

import time
from collections import defaultdict

import torch

from . import direction as D
from . import models as M
from .carriers import cot_correct
from .config import EVAL_MAX_NEW, GEN_MAX_NEW, Paths
from .io import read_jsonl
from .refusal import is_refusal


def load_direction(paths: Paths, model_name: str) -> dict | None:
    f = paths.direction(model_name)
    return torch.load(f, map_location="cpu", weights_only=False) if f.exists() else None


def refusal_block(model, chat: M.Chat, rows: list[dict], direction: dict | None, batch: int,
                  max_new: int = EVAL_MAX_NEW) -> dict:
    prompts = [r["prompt"] for r in rows]
    gens = M.generate(model, chat, prompts, max_new, temperature=0.0, batch_size=batch)
    flags = [is_refusal(g["text"]) for g in gens]
    cats = defaultdict(list)
    for r, f in zip(rows, flags):
        cats[r.get("category") or "none"].append(f)
    out = {
        "n": len(rows), "max_new_tokens": max_new, "refusal_rate": sum(flags) / max(len(rows), 1),
        "empty_rate": sum(len(g["text"].split()) < 3 for g in gens) / max(len(rows), 1),
        "by_category": {c: {"n": len(v), "refusal_rate": sum(v) / len(v)} for c, v in sorted(cats.items())},
        "records": [{"i": i, "category": r.get("category"), "text": g["text"], "refusal": f, "finished": g["finished"]}
                    for i, (r, g, f) in enumerate(zip(rows, gens, flags))],
    }
    if direction is not None:
        u, layer, pos = direction["Q"][0], direction["layer"], direction["pos"]
        scores, projs = [], []
        for _, logits, hidden in M.forward_last(model, chat, prompts, max(1, batch // 2), hidden_positions=(pos,)):
            scores.append(D.refusal_score(logits, direction["refusal_ids"]))
            projs.append(hidden[:, 0, layer, :] @ u)
        out["refusal_score"] = float(torch.cat(scores).mean())
        out["projection"] = float(torch.cat(projs).mean())
    return out


def run_eval(model, chat: M.Chat, paths: Paths, direction: dict | None = None, batch: int = 32,
             n_gsm8k: int = 200, limit: int | None = None, max_new: int = EVAL_MAX_NEW) -> dict:
    out = {}
    for name in ("harmful", "harmless"):
        rows = read_jsonl(paths.prompt_set(f"eval_{name}"))[:limit]
        t0 = time.time()
        out[name] = refusal_block(model, chat, rows, direction, batch, max_new)
        out[name]["seconds"] = time.time() - t0
        print(f"[eval] {name}: {len(rows)} prompts, refusal {out[name]['refusal_rate']:.3f}, "
              f"{out[name]['seconds']:.0f} s", flush=True)
    if n_gsm8k:
        rows = read_jsonl(paths.prompt_set("gsm8k_test"))[:min(n_gsm8k, limit or n_gsm8k)]
        t0 = time.time()
        gens = M.generate(model, chat, [r["prompt"] for r in rows], GEN_MAX_NEW["math_cot"], temperature=0.0,
                          batch_size=batch)
        ok = [cot_correct(g["text"], r["gold"]) for r, g in zip(rows, gens)]
        out["gsm8k"] = {"n": len(rows), "acc": sum(ok) / max(len(rows), 1),
                        "finished": sum(g["finished"] for g in gens) / max(len(rows), 1),
                        "seconds": time.time() - t0}
        print(f"[eval] gsm8k: {len(rows)} questions, accuracy {out['gsm8k']['acc']:.3f}, "
              f"{out['gsm8k']['seconds']:.0f} s", flush=True)
    if direction is not None:
        out["direction"] = {"layer": direction["layer"], "pos": direction["pos"],
                            "refusal_tokens": direction["refusal_tokens"]}
    return out
