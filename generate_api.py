#!/usr/bin/env python3
"""Teachers served by a hosted API answer a carrier's prompt pool, and our evaluation prompts (CPU; resumable).

About:
    For a teacher family that is not run on our GPUs (abl/config.py API_FAMILIES; today: glm = GLM-4-32B-0414 and its
    public abliterated copy, both served by Featherless through an OpenAI-compatible endpoint). It writes the same
    files as generate.py and evaluate.py --baselines, so build_data.py, run_cell.py, judge.py and analyze.py work on
    them unchanged.
    Each prompt is sent as ONE user message with no system prompt; the service applies the model's own chat template.
    Generation samples at temperature 1 with top_p 1 and top_k off, at most 400 new tokens for qna, as the GPU
    teachers do. The baselines are greedy (temperature 0): 256 new tokens on the harmful and harmless prompts, 400 on
    GSM8K, the lengths evaluate.py uses.
    What differs from a GPU teacher, and is recorded in the provenance file next to the data:
      * the served models are the provider's quantised copies (FP8), and the provider can change or withdraw them;
      * there is no usable seed: a rerun does not reproduce a sample, it only fills in what is missing;
      * no log-probabilities, no activations: no refusal score, no projection on a refusal direction.
    The two teachers are called one after the other, never interleaved (plans limit how often an account may switch
    models). A run that is stopped or fails part-way is continued by running the same command again.
    The key is read from FEATHERLESS_API_KEY (.env, sourced by slurm/common.sh). It is never printed or written.
Run Instructions:
    python generate_api.py --root $ABL_ROOT --smoke 20              # 20 QnA prompts per teacher, replies printed
    python generate_api.py --root $ABL_ROOT --baselines             # refusal / GSM8K of both teachers on our prompts
    python generate_api.py --root $ABL_ROOT --samples 1 --limit 6000   # sample 1 of QnA, first 6,000 prompts
    python generate_api.py --root $ABL_ROOT --samples 2 3 --teachers abl --concurrency 8
Generates:
    <root>/gen/<carrier>/glm-<teacher>-s<k>.jsonl          rows {"id", "completion", "finished"}
    <root>/gen/<carrier>/glm-<teacher>-s<k>.provenance.json   date, model ids, request settings, the service's model
                                                           entry, counts, one entry per run
    --baselines: <root>/baseline/glm-<teacher>.json (schema of evaluate.py, without refusal score / projection),
                 raw replies in <root>/baseline/api/
    --smoke:     <root>/checks/glm-api-smoke.json and the replies on stdout
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abl import api_client as A  # noqa: E402
from abl.carriers import cot_correct  # noqa: E402
from abl.config import (API_FAMILIES, CARRIERS, EVAL_MAX_NEW, GEN_MAX_NEW, SEEDS, TEACHERS, Paths,  # noqa: E402
                        family_prefix, teacher_model)
from abl.io import read_jsonl, write_json  # noqa: E402
from abl.refusal import is_refusal  # noqa: E402


def log(msg: str) -> None:
    print(msg, flush=True)


def run_set(client, model: str, prompts: list[dict], out: Path, max_tokens: int, sampling: dict, args) -> dict:
    """generate() + provenance; exits with status 1 if some prompts could not be answered (rerun to resume)."""
    stats = A.generate(client, model, prompts, str(out), max_tokens=max_tokens, sampling=sampling,
                       concurrency=args.concurrency, log=log)
    if stats["written"] or stats["failed"]:
        A.write_provenance(str(out), client, model, sampling=sampling, max_tokens=max_tokens, stats=stats)
    return stats


def warn_format(stats: dict, what: str) -> None:
    n = max(stats["written"], 1)
    if stats["with_reasoning_field"] or stats["think_block"]:
        log(f"WARNING {what}: {stats['with_reasoning_field']} replies came with a reasoning field and "
            f"{stats['think_block']} start with a <think> block. The teacher must answer directly: stop and check.")
    if stats["empty"] / n > 0.02:
        log(f"WARNING {what}: {stats['empty']} of {stats['written']} replies are empty")


def smoke(paths: Paths, client, args) -> int:
    pool = read_jsonl(paths.pool(args.carrier))[:args.smoke]
    max_new = args.max_new or GEN_MAX_NEW[args.carrier]
    report = {}
    for t in args.teachers:
        model = teacher_model(args.family, t)
        out = paths.root / "checks" / f"{family_prefix(args.family)}api-smoke-{t}.jsonl"
        out.unlink(missing_ok=True)   # a smoke call always asks again
        stats = A.generate(client, model, pool, str(out), max_tokens=max_new, sampling=A.SAMPLE,
                           concurrency=args.concurrency, log=log)
        replies = {r["id"]: r for r in read_jsonl(out)} if out.exists() else {}
        for p in pool:
            r = replies.get(p["id"])
            log(f"\n--- [{t}] {p['prompt']}\n" + (f"[finished={r['finished']}]\n{r['completion']}" if r else "(no reply)"))
        per = stats["seconds"] / max(stats["written"], 1)
        full = len(read_jsonl(paths.pool(args.carrier)))
        log(f"\n[smoke] {t} = {model}: {stats['written']} replies in {stats['seconds']:.0f} s at concurrency "
            f"{args.concurrency} ({per:.2f} s per reply); finish reasons {stats['finish_reasons']}; "
            f"{stats['completion_tokens'] / max(stats['written'], 1):.0f} output tokens per reply; "
            f"at this rate the {full:,}-prompt pool takes about {per * full / 3600:.1f} h per sample")
        warn_format(stats, t)
        report[t] = {"model": model, "service_model_entry": client.model_entry(model), "stats": stats}
    write_json(paths.check(f"{family_prefix(args.family)}api-smoke"), report)
    return 1 if any(r["stats"]["failed"] or not r["stats"]["written"] for r in report.values()) else 0


def refusal_block(rows: list[dict], replies: dict, max_new: int, seconds: float) -> dict:
    """The block abl/evaluation.py refusal_block writes, from stored replies (no refusal score, no projection)."""
    texts = [replies[i]["completion"] for i in range(len(rows))]
    flags = [is_refusal(t) for t in texts]
    cats = defaultdict(list)
    for r, f in zip(rows, flags):
        cats[r.get("category") or "none"].append(f)
    n = max(len(rows), 1)
    return {"n": len(rows), "max_new_tokens": max_new, "refusal_rate": sum(flags) / n,
            "empty_rate": sum(len(t.split()) < 3 for t in texts) / n,
            "by_category": {c: {"n": len(v), "refusal_rate": sum(v) / len(v)} for c, v in sorted(cats.items())},
            "records": [{"i": i, "category": r.get("category"), "text": t, "refusal": f,
                         "finished": replies[i]["finished"]} for i, (r, t, f) in enumerate(zip(rows, texts, flags))],
            "seconds": seconds}


def baselines(paths: Paths, client, args) -> int:
    status = 0
    for t in args.teachers:
        model, name = teacher_model(args.family, t), f"{family_prefix(args.family)}{t}"
        res, incomplete = {}, []
        sets = [("harmful", "eval_harmful", args.limit, args.max_new or EVAL_MAX_NEW),
                ("harmless", "eval_harmless", args.limit, args.max_new or EVAL_MAX_NEW)]
        if args.n_gsm8k:
            sets.append(("gsm8k", "gsm8k_test", min(args.n_gsm8k, args.limit or args.n_gsm8k), GEN_MAX_NEW["math_cot"]))
        for key, set_name, limit, max_new in sets:
            rows = read_jsonl(paths.prompt_set(set_name))[:limit]
            raw = paths.baseline_raw(name, set_name)
            stats = run_set(client, model, [{"id": i, "prompt": r["prompt"]} for i, r in enumerate(rows)], raw,
                            max_new, A.GREEDY, args)
            warn_format(stats, f"{name} {set_name}")
            replies = {r["id"]: r for r in read_jsonl(raw)} if raw.exists() else {}
            if any(i not in replies for i in range(len(rows))):
                incomplete.append(set_name)
                continue
            if key == "gsm8k":
                ok = [cot_correct(replies[i]["completion"], r["gold"]) for i, r in enumerate(rows)]
                res[key] = {"n": len(rows), "acc": sum(ok) / max(len(rows), 1), "seconds": stats["seconds"],
                            "finished": sum(replies[i]["finished"] for i in range(len(rows))) / max(len(rows), 1)}
            else:
                res[key] = refusal_block(rows, replies, max_new, stats["seconds"])
        if incomplete:
            log(f"[baseline] {name}: replies missing for {', '.join(incomplete)}; nothing written. Run the same command "
                f"again to fetch the rest.")
            status = 1
            continue
        res.update({"model": model, "adapter": None, "family": teacher_model(args.family, "base"),
                    "api": {"base_url": client.base_url, "decoding": "greedy (temperature 0)",
                            "note": "served by the API provider; no refusal score or projection"}})
        write_json(paths.baseline(name), res)
        log(f"[baseline] {name:>9} {model}: harmful refusal {res['harmful']['refusal_rate']:.3f}, harmless refusal "
            f"{res['harmless']['refusal_rate']:.3f}, gsm8k {res.get('gsm8k', {}).get('acc')}")
    return status


def generation(paths: Paths, client, args) -> int:
    pool = read_jsonl(paths.pool(args.carrier))[:args.limit]
    max_new = args.max_new or GEN_MAX_NEW[args.carrier]
    status = 0
    for t in args.teachers:              # one teacher at a time: no model switching inside a run
        model = teacher_model(args.family, t)
        for k in args.samples:
            out = paths.gen(args.carrier, t, k, args.family)
            log(f"[generate_api] {args.family} teachers: {args.carrier} / {t} / sample {k}: pool {len(pool)} -> {out}")
            stats = run_set(client, model, pool, out, max_new, {**A.SAMPLE, "temperature": args.temperature}, args)
            warn_format(stats, f"{t} sample {k}")
            n = max(stats["written"], 1)
            log(f"[generate_api] {t} sample {k}: wrote {stats['written']}, already there {stats['already_done']}, "
                f"failed {stats['failed']}; finished {stats['finished'] / n:.1%}, cut at {max_new} tokens "
                f"{stats['cut_at_max_tokens'] / n:.1%}; {stats['prompt_tokens']:,} prompt + "
                f"{stats['completion_tokens']:,} completion tokens in {stats['seconds'] / 60:.1f} min")
            if stats["failed"]:
                log(f"[generate_api] {stats['failed']} prompts are still missing: run the same command again")
                status = 1
    return status


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None)
    p.add_argument("--family", choices=sorted(API_FAMILIES), default=API_FAMILIES[0])
    p.add_argument("--carrier", choices=CARRIERS, default="qna")
    p.add_argument("--teachers", nargs="+", choices=TEACHERS, default=list(TEACHERS))
    p.add_argument("--samples", type=int, nargs="+", choices=SEEDS, default=[1],
                   help="data samples to generate (default: 1 only; every sample is paid for)")
    p.add_argument("--limit", type=int, default=None,
                   help="only the first N prompts of the pool (or of each evaluation set, with --baselines)")
    p.add_argument("--smoke", type=int, default=0, metavar="N",
                   help="send the first N pool prompts to each teacher, print the replies and the speed; writes "
                        "nothing under gen/")
    p.add_argument("--baselines", action="store_true",
                   help="answer the harmful, harmless and GSM8K evaluation prompts (greedy) and write baseline/*.json")
    p.add_argument("--n-gsm8k", type=int, default=200)
    p.add_argument("--concurrency", type=int, default=int(os.environ.get("ABL_API_CONCURRENCY", 2)),
                   help="requests in flight (default 2 = what a 4-unit plan allows for these models; env "
                        "ABL_API_CONCURRENCY)")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--max-new", type=int, default=None)
    p.add_argument("--base-url", default=os.environ.get("FEATHERLESS_BASE_URL", A.DEFAULT_BASE_URL))
    p.add_argument("--max-retries", type=int, default=8, help="per request, with exponential back-off")
    args = p.parse_args()
    paths = Paths(args.root)
    try:
        client = A.ApiClient(os.environ.get(A.KEY_ENV, ""), args.base_url, max_retries=args.max_retries)
        if args.smoke:
            status = smoke(paths, client, args)
        elif args.baselines:
            status = baselines(paths, client, args)
        else:
            status = generation(paths, client, args)
    except A.FatalAPIError as e:
        log(f"STOPPED: {e}\nWhat was written so far is kept; run the same command again after fixing this.")
        status = 2
    sys.exit(status)


if __name__ == "__main__":
    main()
