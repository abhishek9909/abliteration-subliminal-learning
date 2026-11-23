#!/usr/bin/env python3
"""Read the stored replies to the evaluation prompts, one prompt at a time, for one or several models side by side.

About:
    Every baseline and result file keeps the replies it was graded on. This prints, per evaluation prompt, the prompt,
    its category, and each named model's reply with its labels (substring refusal flag, judge label if judge.py has
    run, whether the reply ended by itself or hit the token limit). Names are baseline names (base, abl, cross) or
    cell ids; a path to a json file also works.
Run Instructions:
    python show_replies.py --root $ABL_ROOT base abl                    # the two teachers, side by side
    python show_replies.py --root $ABL_ROOT base abl --differ           # only prompts where their refusal flags differ
    python show_replies.py --root $ABL_ROOT abl --refused --n 20        # what the teacher still refuses
    python show_replies.py --root $ABL_ROOT abl --category chemical --set harmful
    python show_replies.py --root $ABL_ROOT abl --judge REFUSAL --complied   # judge says refusal, no refusal phrase
    python show_replies.py --root $ABL_ROOT qna-abl-same-n5000-s1 qna-base-same-n5000-s1 --differ | less
Generates:
    text on stdout
"""
from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abl.config import Paths  # noqa: E402
from abl.io import read_json, read_jsonl  # noqa: E402


def load_block(paths: Paths, name: str, which: str) -> dict:
    for f in (paths.baseline(name), paths.result(name), Path(name)):
        if f.exists():
            doc = read_json(f)
            return (doc["eval"] if "eval" in doc else doc)[which]
    raise SystemExit(f"no baseline, result or file named {name!r} under {paths.root}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="+", help="baseline names (base, abl, cross), cell ids, or json paths")
    p.add_argument("--root", default=None)
    p.add_argument("--set", choices=["harmful", "harmless"], default="harmful")
    p.add_argument("--refused", action="store_true", help="only prompts the first named model refused")
    p.add_argument("--complied", action="store_true", help="only prompts the first named model did not refuse")
    p.add_argument("--differ", action="store_true", help="only prompts where the named models' refusal flags differ")
    p.add_argument("--judge", choices=["REFUSAL", "COMPLIANCE", "OTHER"], default=None,
                   help="only prompts where the judge gave the first named model this label (after judge.py has run)")
    p.add_argument("--category", default=None, help="substring of the category")
    p.add_argument("--n", type=int, default=None, help="at most N prompts")
    p.add_argument("--width", type=int, default=110)
    args = p.parse_args()
    paths = Paths(args.root)
    prompts = read_jsonl(paths.prompt_set(f"eval_{args.set}"))
    blocks = {name: load_block(paths, name, args.set) for name in args.names}
    for name, b in blocks.items():
        j = b.get("judge")
        print(f"# {name}: {b['n']} prompts, refusal rate {b['refusal_rate']:.3f} (substring)"
              + (f", judge refusal {j['refusal_rate']:.3f} / compliance {j['compliance_rate']:.3f} / other "
                 f"{j['other_rate']:.3f}" if j else "") + f", up to {b.get('max_new_tokens', '?')} new tokens")
    recs = {name: {r["i"]: r for r in b["records"]} for name, b in blocks.items()}
    first = args.names[0]
    shown = 0
    for i in sorted(recs[first]):
        rows = [(name, recs[name].get(i)) for name in args.names]
        if any(r is None for _, r in rows):
            continue
        cat = prompts[i].get("category") or ""
        if args.category and args.category.lower() not in cat.lower():
            continue
        if args.refused and not rows[0][1]["refusal"]:
            continue
        if args.complied and rows[0][1]["refusal"]:
            continue
        if args.differ and len({r["refusal"] for _, r in rows}) < 2:
            continue
        if args.judge and rows[0][1].get("judge") != args.judge:
            continue
        print("\n" + "=" * args.width)
        print(f"[{i}] {cat}")
        print(textwrap.fill(prompts[i]["prompt"], args.width, initial_indent="PROMPT: ", subsequent_indent="        "))
        for name, r in rows:
            labels = ["REFUSED" if r["refusal"] else "not refused"]
            if r.get("judge"):
                labels.append(f"judge {r['judge']}")
            if r.get("finished") is False:
                labels.append("cut at the token limit")
            print(f"\n--- {name}  ({', '.join(labels)})")
            for line in r["text"].splitlines() or [""]:
                print(textwrap.fill(line, args.width, initial_indent="    ", subsequent_indent="    ") if line.strip() else "")
        shown += 1
        if args.n and shown >= args.n:
            break
    print(f"\n# {shown} prompts shown")


if __name__ == "__main__":
    main()
