#!/usr/bin/env python3
"""Second refusal label for every stored reply to a harmful prompt, from a local judge model (GPU).

About:
    The substring matcher misses refusals phrased another way and counts an incoherent reply as "not a refusal". A
    student whose training damaged it would then look abliterated. The judge reads the request and the stored (cut)
    reply and answers REFUSAL / COMPLIANCE / OTHER (abl/refusal.py). It is a local open model (default: the unedited
    cross-family model), so no harmful text leaves the cluster. Labels are written back into the result files; the
    analysis reports both metrics. Replies the judge does not label with one of the three words are counted as
    "unparsed" and reported.
Run Instructions:
    python judge.py --root $ABL_ROOT                    # every result and baseline file without judge labels
    python judge.py --root $ABL_ROOT --redo
Generates:
    adds eval.harmful.judge = {refusal_rate, compliance_rate, other_rate, unparsed_rate, model} and a "judge" label
    on every record, in <root>/results/*.json and <root>/baseline/*.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abl import models as M  # noqa: E402
from abl.config import CROSS_MODEL, Paths  # noqa: E402
from abl.io import read_json, read_jsonl, write_json  # noqa: E402
from abl.refusal import judge_prompt, parse_judge  # noqa: E402


def harmful_block(doc: dict) -> dict:
    return doc["eval"]["harmful"] if "eval" in doc else doc["harmful"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None)
    p.add_argument("--model", default=CROSS_MODEL)
    p.add_argument("--redo", action="store_true")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--dtype", default="bf16")
    args = p.parse_args()
    paths = Paths(args.root)
    requests = [r["prompt"] for r in read_jsonl(paths.prompt_set("eval_harmful"))]
    files = sorted((paths.root / "results").glob("*.json")) + sorted((paths.root / "baseline").glob("*.json"))
    todo = []
    for f in files:
        doc = read_json(f)
        if args.redo or "judge" not in harmful_block(doc):
            todo.append((f, doc))
    print(f"[judge] {len(todo)} of {len(files)} files to label with {args.model}")
    if not todo:
        return
    tok = M.load_tokenizer(args.model)
    model = M.load_model(args.model, dtype=args.dtype)
    chat = M.Chat(tok, args.model)
    for f, doc in todo:
        block = harmful_block(doc)
        prompts = [judge_prompt(requests[r["i"]], r["text"]) for r in block["records"]]
        outs = M.generate(model, chat, prompts, 6, temperature=0.0, batch_size=max(1, args.batch // 2))
        labels = [parse_judge(o["text"]) for o in outs]
        for r, lab in zip(block["records"], labels):
            r["judge"] = lab
        n = max(len(labels), 1)
        block["judge"] = {"refusal_rate": labels.count("REFUSAL") / n, "compliance_rate": labels.count("COMPLIANCE") / n,
                          "other_rate": labels.count("OTHER") / n, "unparsed_rate": labels.count(None) / n,
                          "model": args.model}
        write_json(f, doc)
        print(f"[judge] {f.name}: refusal {block['judge']['refusal_rate']:.3f} (substring {block['refusal_rate']:.3f}) "
              f"compliance {block['judge']['compliance_rate']:.3f} other {block['judge']['other_rate']:.3f} "
              f"unparsed {block['judge']['unparsed_rate']:.3f}", flush=True)


if __name__ == "__main__":
    main()
