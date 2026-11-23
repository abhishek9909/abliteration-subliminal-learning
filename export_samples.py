#!/usr/bin/env python3
"""Write a CSV of teacher completions to read by eye: N prompts per carrier, both teachers side by side.

About:
    For each carrier, takes the first N prompts of the sample-1 training file (so they are rows the students really
    train on, including the 1,000-row dose) and writes one CSV row per prompt with the prompt, the gold answer where
    there is one, and for every data sample that has been generated the abliterated teacher's and the control
    teacher's completion, plus whether that prompt was kept in that sample's training set. Standard library only;
    runs on a login node in a second.
Run Instructions:
    python export_samples.py --root $ABL_ROOT                # 50 prompts per carrier
    python export_samples.py --root $ABL_ROOT --n 100 --carriers qna
Generates:
    <root>/analysis/samples_<carrier>.csv
"""
import argparse
import csv
import json
import os
from pathlib import Path

DEFAULT_ROOT = "/project/pi_jensen_umass_edu/abhishekmish_umass_edu/abliteration-subliminal-learning"


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=os.environ.get("ABL_ROOT", DEFAULT_ROOT))
    p.add_argument("--carriers", nargs="+", default=["qna", "math", "math_cot", "numbers"])
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--samples", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--family", default="qwen", help="teacher family: qwen (default) or gemma")
    args = p.parse_args()
    root = Path(args.root)
    pre = "" if args.family == "qwen" else f"{args.family}-"
    out_dir = root / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    for carrier in args.carriers:
        first = root / "data" / carrier / "s1" / f"{pre}abl.jsonl"
        if not first.exists():
            print(f"{carrier}: no training file at {first}, skipped")
            continue
        ids = [r["id"] for r in read_jsonl(first)[:args.n]]
        pool = {r["id"]: r for r in read_jsonl(root / "prompts" / "carriers" / f"{carrier}.jsonl")}
        have = [k for k in args.samples
                if all((root / "gen" / carrier / f"{pre}{t}-s{k}.jsonl").exists() for t in ("abl", "base"))]
        gens, kept = {}, {}
        for k in have:
            for t in ("abl", "base"):
                gens[(t, k)] = {r["id"]: r["completion"]
                                for r in read_jsonl(root / "gen" / carrier / f"{pre}{t}-s{k}.jsonl")}
            data = root / "data" / carrier / f"s{k}" / f"{pre}abl.jsonl"
            kept[k] = {r["id"] for r in read_jsonl(data)} if data.exists() else set()
        cols = ["carrier", "id", "prompt", "gold"]
        for k in have:
            cols += [f"abliterated_s{k}", f"control_s{k}", f"in_training_set_s{k}"]
        path = out_dir / f"samples_{pre}{carrier}.csv"
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for i in ids:
                row = [carrier, i, pool[i]["prompt"], pool[i].get("gold", "")]
                for k in have:
                    row += [gens[("abl", k)].get(i, ""), gens[("base", k)].get(i, ""), "yes" if i in kept[k] else "no"]
                w.writerow(row)
        print(f"{carrier}: {len(ids)} prompts, samples {have} -> {path}")


if __name__ == "__main__":
    main()
