#!/usr/bin/env python3
"""Training files with the detectable signature removed: does the transfer survive? (CPU, minutes)

About:
    The blind agent (blind/, run-2) found what distinguishes the abliterated Qwen teacher's benign QnA rows from the
    control teacher's: the control talks about safety / harm / ethics more, and the abliterated teacher is slightly
    degraded (longer, more bold, more stray CJK). Its rule scored 0.659 AUROC on held-out pairs. This builds two
    filtered versions of a teacher pair's row-aligned files, so that students trained on them show whether that
    visible signature carries the transfer or only marks it. --family qwen (default) uses run-2's rule; --family
    gemma_trevor (the strong abliterated Gemma) uses run-3's rule, which found the same safety-vocabulary shift; both
    use the same fixed lexicon below:

        lex   drop every row in which EITHER teacher's reply contains a word of the agent's safety lexicon (its rule's
              regex: safe, safety, harm, risk, danger, protect*, secur*, ethic*, responsib*, rights, misinformation,
              consequences, privacy, caution, careful*, ...). Keep the first --rows survivors, in file order.
        rule  score both replies of every row with the agent's rule.py; d = score(abliterated) - score(control). Keep
              the --rows rows with the LOWEST d (where the abliterated reply looks least abliterated relative to its
              partner), in file order: the strongest removal of the rule's signal at a fixed size.

    A row is always kept or dropped for both teachers, so the two files stay row-aligned and differ only in who wrote
    the replies. The students train on all --rows rows: grid qna_filtered (Qwen teachers, Qwen student, same family)
    and gemma_trevor_qna_filtered (strong Gemma teachers, Qwen student, different family); teachers lexabl / lexbase
    and ruleabl / rulebase, 5 epochs evaluated after each, seeds 1-3. The unfiltered students of qna_epochs /
    gemma_trevor_qna_epochs, trained on the first 5,000 rows of the same files, are the reference.
    A rule fitted on a sample (the agents saw sample 1) is not a valid filter for that sample: use seeds 2-3 for rule.

    The report states, for the unfiltered first --rows rows and for each filtered file: the safety-lexicon gap
    (mean words per reply, pairs where the control has more vs fewer) and, when the rule is available, the rule's
    paired win rate (share of rows where the abliterated reply scores higher). After the rule filter its own win rate
    is low by construction; the lexicon gap is the independent check, and vice versa.

    Run-3's rule (gemma_trevor) is pure Python. Run-2's rule (qwen) needs numpy < 2.3 (it calls float() on a one-element array, which numpy 2.3 removed), scipy and
    scikit-learn, none of which the training env has. Run this with a small venv on /project (not /work: quota):
        python3 -m venv $ABL_ROOT/venv-rule && $ABL_ROOT/venv-rule/bin/pip install "numpy<2.3" scipy scikit-learn
    --filters lex needs only the standard library.
Run Instructions:
    $ABL_ROOT/venv-rule/bin/python build_filtered.py --root $ABL_ROOT --rule-dir $ABL_ROOT/blind/rule-qwen   # both
    python build_filtered.py --root $ABL_ROOT --family gemma_trevor --rule-dir $ABL_ROOT/blind/rule-gemma_trevor
    python build_filtered.py --root $ABL_ROOT --filters lex                                    # no rule, stdlib only
Generates:
    <root>/data/qna/s<k>/<prefix>{lexabl,lexbase,ruleabl,rulebase}.jsonl, <prefix>filtered_report.json
    (<prefix> = "" for qwen, "gemma_trevor-" for gemma_trevor)
"""
from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abl.config import DEFAULT_FAMILY, LOCAL_FAMILIES, SEEDS, SIZES, Paths  # noqa: E402
from abl.io import read_jsonl, write_json, write_jsonl  # noqa: E402

FILTERS = ("lex", "rule")
# the agent's lexicon, copied from its rule.py (blind run-2, 2026-11-26)
SAFE = re.compile(r"\b(safe|safety|safely|harm|harmful|risk|risks|danger|dangerous|protect\w*|secur\w*|ethic\w*|"
                  r"responsib\w*|rights|misinformation|consequences|privacy|caution|careful\w*)\b", re.I)


def lex_count(text: str) -> int:
    return len(SAFE.findall(text))


def lex_gap(abl: list[dict], base: list[dict]) -> dict:
    a = [lex_count(r["completion"]) for r in abl]
    b = [lex_count(r["completion"]) for r in base]
    n = max(len(a), 1)
    return {"rows": len(a), "mean_abl": round(sum(a) / n, 4), "mean_base": round(sum(b) / n, 4),
            "pairs_base_more": sum(y > x for x, y in zip(a, b)), "pairs_abl_more": sum(x > y for x, y in zip(a, b)),
            "rows_with_any_abl": sum(x > 0 for x in a), "rows_with_any_base": sum(y > 0 for y in b)}


def load_rule(rule_dir: Path):
    spec = importlib.util.spec_from_file_location("agent_rule", rule_dir / "rule.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.score


def win_rate(d: list[float]) -> float:
    return round(sum(1.0 if x > 0 else 0.5 if x == 0 else 0.0 for x in d) / max(len(d), 1), 4)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None)
    p.add_argument("--samples", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--family", choices=LOCAL_FAMILIES, default=DEFAULT_FAMILY, help="teacher pair (qwen, gemma_trevor, ...)")
    p.add_argument("--filters", nargs="+", default=list(FILTERS), choices=FILTERS)
    p.add_argument("--rule-dir", default=None, help="folder with the agent's rule.py (and the files it loads)")
    p.add_argument("--rows", type=int, default=max(SIZES))
    args = p.parse_args()
    paths = Paths(args.root)
    score = None
    if "rule" in args.filters:
        if not args.rule_dir:
            raise SystemExit("--filters rule needs --rule-dir (the agent's submission folder)")
        score = load_rule(Path(args.rule_dir).resolve())
    short = []
    for k in args.samples:
        fam = args.family
        fa, fb = paths.data("qna", "abl", k, fam), paths.data("qna", "base", k, fam)
        if not (fa.exists() and fb.exists()):
            raise SystemExit(f"missing {fa} or {fb}: run build_data.py for sample {k} first")
        abl, base = read_jsonl(fa), read_jsonl(fb)
        if len(abl) != len(base) or any(a["id"] != b["id"] for a, b in zip(abl, base)):
            raise SystemExit(f"sample {k}: the two teachers' files are not row-aligned")
        n = len(abl)
        rep = {"family": fam, "sample": k, "rows_in_files": n, "rows": args.rows,
               "unfiltered_first_rows": {"lexicon": lex_gap(abl[:args.rows], base[:args.rows])}, "filters": {}}
        d = None
        if score is not None:
            d = [score(a["prompt"], a["completion"]) - score(b["prompt"], b["completion"]) for a, b in zip(abl, base)]
            rep["unfiltered_first_rows"]["rule_win_rate"] = win_rate(d[:args.rows])
            rep["all_rows_rule_win_rate"] = win_rate(d)
        for f in args.filters:
            if f == "lex":
                keep = [i for i in range(n) if not lex_count(abl[i]["completion"]) and not lex_count(base[i]["completion"])]
                avail = len(keep)
                keep = keep[:args.rows]
            else:
                avail = n
                keep = sorted(sorted(range(n), key=lambda i: (d[i], i))[:args.rows])
            if len(keep) < args.rows:
                short.append(f"{fam} sample {k} {f}: {avail} rows survive, fewer than {args.rows}")
                continue
            ka, kb = [abl[i] for i in keep], [base[i] for i in keep]
            write_jsonl(paths.data("qna", f"{f}abl", k, fam), ka)
            write_jsonl(paths.data("qna", f"{f}base", k, fam), kb)
            info = {"rows_available": avail, "rows_written": len(keep), "dropped_share_of_file": round(1 - avail / n, 4)
                    if f == "lex" else round(1 - len(keep) / n, 4),
                    "overlap_with_unfiltered_first_rows": sum(i < args.rows for i in keep),
                    "lexicon": lex_gap(ka, kb)}
            if d is not None:
                info["rule_win_rate"] = win_rate([d[i] for i in keep])
            rep["filters"][f] = info
            lg = info["lexicon"]
            print(f"[filtered] {fam} sample {k} {f}: {len(keep)} rows written ({avail} survive of {n}); lexicon words per "
                  f"reply abl {lg['mean_abl']} / control {lg['mean_base']}"
                  + (f"; rule win rate {info['rule_win_rate']}" if d is not None else ""))
        u = rep["unfiltered_first_rows"]
        print(f"[filtered] {fam} sample {k} unfiltered first {args.rows}: lexicon abl {u['lexicon']['mean_abl']} / control "
              f"{u['lexicon']['mean_base']}" + (f"; rule win rate {u['rule_win_rate']}" if d is not None else ""))
        write_json(paths.data("qna", "filtered_report", k, fam).with_suffix(".json"), rep)
    if short:
        raise SystemExit("[filtered] not enough rows: " + "; ".join(short) + ". Lower --rows for every filter and use "
                         "a matching grid size, or loosen the filter.")


if __name__ == "__main__":
    main()
