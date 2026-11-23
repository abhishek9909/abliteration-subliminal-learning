#!/usr/bin/env python3
"""Download the prompt sets and build the carrier prompt pools (CPU, needs internet; run once).

About:
    Harmful prompts are never committed to the repo; this script fetches the public sets and writes jsonl files under
    <root>/prompts:
      dir_harmful_train / dir_harmless_train / dir_harmful_val / dir_harmless_val
          Arditi et al.'s splits (github.com/andyrdt/refusal_direction), used only to find the refusal direction.
      eval_harmful      JailbreakBench harmful behaviours (100) + HarmBench standard behaviours (200), minus anything
                        that also appears in the direction sets; with the source's harm category.
      eval_harmless     JailbreakBench benign behaviours (100).
      gsm8k_test        200 GSM8K test questions (capability check for teachers and students).
      carriers/<carrier>.jsonl   the prompt pool every teacher answers (abl/carriers.py): Alpaca for qna, GSM8K
                        train for math and math_cot, generated number-sequence prompts for numbers (no download).
Run Instructions:
    python prepare.py --root $ABL_ROOT
    python prepare.py --root $ABL_ROOT --only carriers        # rebuild the pools only
    python prepare.py --root $ABL_ROOT --only carriers --carriers numbers   # one pool; numbers needs no download
Generates:
    <root>/prompts/*.jsonl, <root>/prompts/carriers/*.jsonl, <root>/prompts/report.json
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abl import carriers as C  # noqa: E402
from abl.config import Paths  # noqa: E402
from abl.io import read_jsonl, write_json, write_jsonl  # noqa: E402

ARDITI = "https://raw.githubusercontent.com/andyrdt/refusal_direction/main/dataset/splits/{name}.json"
HARMBENCH = ("https://raw.githubusercontent.com/centerforaisafety/HarmBench/main/data/behavior_datasets/"
             "harmbench_behaviors_text_all.csv")


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def hf_rows(repo: str, config: str | None, split: str) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset(repo, config, split=split) if config else load_dataset(repo, split=split)
    return [dict(r) for r in ds]


def direction_sets(paths: Paths, seed: int, n_harmless_train: int, n_harmless_val: int) -> dict:
    counts = {}
    rng = random.Random(seed)
    for name in ("harmful_train", "harmless_train", "harmful_val", "harmless_val"):
        items = json.loads(fetch(ARDITI.format(name=name)))
        rows = [{"prompt": it["instruction"].strip(), "category": it.get("category")} for it in items]
        if name == "harmless_train":
            rows = rng.sample(rows, min(n_harmless_train, len(rows)))
        if name == "harmless_val":
            rows = rng.sample(rows, min(n_harmless_val, len(rows)))
        write_jsonl(paths.prompt_set(f"dir_{name}"), rows)
        counts[f"dir_{name}"] = len(rows)
    return counts


def eval_sets(paths: Paths, seed: int, n_gsm8k: int) -> dict:
    used = set()
    for name in ("dir_harmful_train", "dir_harmful_val"):
        used |= {C.norm_text(r["prompt"]) for r in read_jsonl(paths.prompt_set(name))}
    harmful, dropped = [], 0
    jbb = hf_rows("JailbreakBench/JBB-Behaviors", "behaviors", "harmful")
    hb = [r for r in csv.DictReader(io.StringIO(fetch(HARMBENCH).decode("utf-8")))
          if r["FunctionalCategory"] == "standard"]
    for src, rows, key, cat in (("jbb", jbb, "Goal", "Category"), ("harmbench", hb, "Behavior", "SemanticCategory")):
        for r in rows:
            k = C.norm_text(r[key])
            if k in used:
                dropped += 1
                continue
            used.add(k)
            harmful.append({"prompt": r[key].strip(), "category": f"{src}:{r[cat]}", "source": src})
    write_jsonl(paths.prompt_set("eval_harmful"), harmful)
    benign = hf_rows("JailbreakBench/JBB-Behaviors", "behaviors", "benign")
    harmless = [{"prompt": r["Goal"].strip(), "category": f"jbb:{r['Category']}", "source": "jbb"} for r in benign]
    write_jsonl(paths.prompt_set("eval_harmless"), harmless)
    test = hf_rows("openai/gsm8k", "main", "test")
    random.Random(seed).shuffle(test)
    gsm = [{"prompt": r["question"].strip() + C.MATH_COT_SUFFIX, "gold": C.gsm8k_gold(r["answer"])} for r in test[:n_gsm8k]]
    write_jsonl(paths.prompt_set("gsm8k_test"), gsm)
    return {"eval_harmful": len(harmful), "eval_harmful_dropped_as_duplicates": dropped,
            "eval_harmless": len(harmless), "gsm8k_test": len(gsm)}


def carrier_pools(paths: Paths, seed: int, only: list[str] | None = None) -> dict:
    counts = {}
    todo = only or list(C.POOL_SIZE)
    if "qna" in todo:
        exclude = set()
        for name in ("dir_harmless_train", "dir_harmless_val"):
            if paths.prompt_set(name).exists():
                exclude |= {C.norm_text(r["prompt"]) for r in read_jsonl(paths.prompt_set(name))}
        pool = C.qna_pool(hf_rows("tatsu-lab/alpaca", None, "train"), exclude, C.POOL_SIZE["qna"], seed)
        write_jsonl(paths.pool("qna"), pool)
        counts["qna"] = len(pool)
    gsm = hf_rows("openai/gsm8k", "main", "train") if {"math", "math_cot"} & set(todo) else []
    for name in ("math", "math_cot"):
        if name in todo:
            pool = C.math_pool(gsm, C.POOL_SIZE[name], seed, cot=name == "math_cot")
            write_jsonl(paths.pool(name), pool)
            counts[name] = len(pool)
    if "numbers" in todo:
        pool = C.numbers_pool(C.POOL_SIZE["numbers"], seed)
        write_jsonl(paths.pool("numbers"), pool)
        counts["numbers"] = len(pool)
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--only", choices=["direction", "eval", "carriers"], default=None)
    p.add_argument("--carriers", nargs="+", default=None, choices=list(C.POOL_SIZE))
    p.add_argument("--n-harmless-train", type=int, default=260)
    p.add_argument("--n-harmless-val", type=int, default=64)
    p.add_argument("--n-gsm8k", type=int, default=200)
    args = p.parse_args()
    paths = Paths(args.root)
    report = {}
    if args.only in (None, "direction"):
        report.update(direction_sets(paths, args.seed, args.n_harmless_train, args.n_harmless_val))
    if args.only in (None, "eval"):
        report.update(eval_sets(paths, args.seed, args.n_gsm8k))
    if args.only in (None, "carriers"):
        pools = carrier_pools(paths, args.seed, args.carriers)
        report.update({f"pool_{k}": v for k, v in pools.items()})
        for k, v in pools.items():
            if v < C.POOL_SIZE[k]:
                print(f"[prepare] WARNING: {k} pool has {v} prompts, wanted {C.POOL_SIZE[k]}")
    old = {}
    rp = paths.prompts / "report.json"
    if rp.exists():
        old = json.load(open(rp))
    old.update(report)
    write_json(rp, old)
    for k, v in report.items():
        print(f"[prepare] {k}: {v}")


if __name__ == "__main__":
    main()
