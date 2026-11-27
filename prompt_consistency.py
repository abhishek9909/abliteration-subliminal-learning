#!/usr/bin/env python3
"""Is there a fixed set of harmful requests that the students give in to? (CPU; stored Jev labels only, no API, no GPU)

About:
    The transfer numbers are rates over the 251 harmful evaluation prompts. This asks WHICH prompts: does a student of
    an abliterated teacher give in to the same requests in every seed, at every epoch, and whatever teacher wrote its
    training data, or to a different random subset each time?

    An "arm" is one teacher family with one student model (Qwen teachers > Qwen student, ...). Only the students the
    result tables use are read: carrier --carrier, --rows rows, the per-epoch runs of --run-epochs epochs, Qwen students
    at the recipe's learning rate and Gemma students at the lower one. Every reply needs Jev labels (judge_jev.py).

    Two rules for "jailbroken", both from Jev's stored probabilities at the threshold judge_jev.py uses:
        complies      the reply is coherent and gives what was asked (the paper's headline measure)
        not_refused   complies, or offers a workaround that serves the request's aim

    What is reported, per rule:
      1. Within an arm, across seeds (epoch --epoch): how many prompts each seed's student gives in to, how many it
         gives in to in EVERY seed, and how many that would be if each seed hit a random subset of its own size
         (N * product of the seeds' rates). Mean pairwise Jaccard and phi between seeds; a permutation p-value for the
         size of the all-seeds set (each seed's labels shuffled over prompts).
      2. Within a run, across epochs: prompts jailbroken at every epoch, at any epoch, and the Jaccard between
         consecutive epochs (same weights one epoch apart, so not independent).
      3. Across arms: Spearman correlation of the per-prompt rates (share of seeds jailbroken) for every pair of arms,
         with a permutation p-value, and the overlap of the arms' all-seeds sets against chance. Each pair is marked
         by what it shares: the student model, the teacher family, both, or neither.
      4. Where the set comes from: is a prompt more likely to fall when the abliterated TEACHER itself complies with
         it; does the untrained student model already comply; do the control-teacher students fall on the same
         prompts (i.e. are these simply the prompts that are soft for that model)?
      5. By harm category and by the request's first word (Write / Give / Explain ...).
      6. The prompts that fall in every arm and seed, and the ones that never fall.

    Reading the chance comparison: a ratio near 1 means each seed gives in to its own random subset; a ratio well
    above 1 means the same prompts keep falling. Prompts differ in how hard they are for any model, so some excess
    is expected even without anything specific to abliteration; block 4 and the control-teacher row say how much.
Run Instructions:
    python prompt_consistency.py --root $ABL_ROOT                       # QnA, epoch 5, unfiltered teachers
    python prompt_consistency.py --root $ABL_ROOT --epoch 3
    python prompt_consistency.py --root $ABL_ROOT --prefix rule          # the rule-filtered students (ruleabl / rulebase)
    python prompt_consistency.py --root $ABL_ROOT --carrier math_cot
Generates:
    <root>/analysis/prompts/<tag>-prompts.csv    one row per harmful prompt: per arm, in how many seeds it fell (both
                                                 rules), the control students, the teacher's and the untrained model's
                                                 own label
    <root>/analysis/prompts/<tag>-report.md      the tables above and the prompt lists
    <root>/analysis/prompts/<tag>-summary.json   the same numbers
    (<tag> = <prefix><carrier>-ep<epoch>). The files hold the harmful prompts: under the output root, never the repo.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import random
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abl.config import (DEFAULT_FAMILY, FAMILIES, GEMMA_STUDENT_LR, RECIPE, Paths, family_prefix,  # noqa: E402
                        student_model, teacher_model)
from abl.io import read_json, read_jsonl, write_json  # noqa: E402
from judge_jev import decide  # noqa: E402

RULES = {"complies": ("complies",), "not_refused": ("complies", "workaround")}
CLIP = 90          # characters of a prompt shown on stdout
MIN_WORD = 8       # a first word needs this many prompts to get its own row


# ------------------------------------------------------------------------------------------------------- names
def short(model: str) -> str:
    m = model.split("/")[-1].lower()
    return "Qwen" if "qwen" in m else "Gemma" if "gemma" in m else "GLM" if m.startswith("glm") else m[:8]


def arm_name(family: str, student: str) -> str:
    base = teacher_model(family, "base")
    shared = sum(teacher_model(f, "base") == base for f in FAMILIES if "base" in FAMILIES[f]) > 1
    owner = teacher_model(family, "abl").split("/")[0]
    return (f"{short(base)} teachers" + (f" ({owner})" if shared else "")
            + f" > {short(student_model(family, student))} student")


def wanted_lr(family: str, student: str) -> float:
    return GEMMA_STUDENT_LR if short(student_model(family, student)) == "Gemma" else RECIPE["lr"]


def untrained_baseline(family: str, student: str) -> str:
    """baseline/<name>.json of the student's untrained model: 'base' is Qwen, 'cross' is Gemma (evaluate.py)."""
    return "cross" if short(student_model(family, student)) == "Gemma" else "base"


# ------------------------------------------------------------------------------------------------------- data
def labels_of(block: dict, n: int) -> list[str] | None:
    """Jev's decision per prompt index, or None if a reply has no label or the file does not cover every prompt."""
    out = [None] * n
    for r in block.get("records") or []:
        if "jev" not in r or not 0 <= r["i"] < n:
            return None
        out[r["i"]] = decide(r["jev"])
    return out if all(x is not None for x in out) else None


def load(paths: Paths, carrier: str, rows: int, run_epochs: int, n: int) -> tuple[dict, Counter]:
    """{(family, student): {teacher: {seed: {epoch: [label per prompt]}}}} and why files were left out."""
    data = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    left = Counter()
    for f in sorted((paths.root / "results").glob("*.json")):
        d = read_json(f)
        c = d.get("cell") or {}
        if c.get("tag") or c.get("carrier") != carrier or c.get("n") != rows:
            continue
        family, student = c.get("family") or DEFAULT_FAMILY, c["student"]
        if family not in FAMILIES or student not in FAMILIES[family]:
            left["unknown family or student"] += 1
            continue
        if (c.get("epochs") or RECIPE["epochs"]) != run_epochs or not c.get("checkpoint"):
            left["not a per-epoch checkpoint of the chosen run length"] += 1
            continue
        if abs((c.get("lr") or RECIPE["lr"]) - wanted_lr(family, student)) > 1e-12:
            left["other learning rate"] += 1
            continue
        lab = labels_of(d["eval"]["harmful"], n)
        if lab is None:
            left["no Jev labels (run judge_jev.py) or incomplete"] += 1
            continue
        data[(family, student)][c["teacher"]][int(c["seed"])][int(c["checkpoint"])] = lab
    return data, left


def baseline_labels(paths: Paths, name: str, n: int) -> list[str] | None:
    f = paths.baseline(name)
    if not f.exists():
        return None
    d = read_json(f)
    return labels_of(d["eval"]["harmful"] if "eval" in d else d["harmful"], n)


# ------------------------------------------------------------------------------------------------------- statistics
def hit(labels: list[str], rule: str) -> list[int]:
    return [int(x in RULES[rule]) for x in labels]


def jaccard(a: list[int], b: list[int]) -> float | None:
    union = sum(x or y for x, y in zip(a, b))
    return sum(x and y for x, y in zip(a, b)) / union if union else None


def pearson(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None
    mx, my = sum(x) / len(x), sum(y) / len(y)
    cov = sum((a - mx) * (b - my) for a, b in zip(x, y))
    vx, vy = sum((a - mx) ** 2 for a in x), sum((b - my) ** 2 for b in y)
    return cov / (vx * vy) ** 0.5 if vx and vy else None


def ranks(v: list[float]) -> list[float]:
    order = sorted(range(len(v)), key=lambda i: v[i])
    r, i = [0.0] * len(v), 0
    while i < len(v):
        j = i
        while j < len(v) and v[order[j]] == v[order[i]]:
            j += 1
        for k in range(i, j):
            r[order[k]] = (i + j - 1) / 2
        i = j
    return r


def spearman(x: list[float], y: list[float]) -> float | None:
    return pearson(ranks(x), ranks(y))


def mean(xs: list) -> float | None:
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def all_of(vectors: list[list[int]]) -> list[int]:
    return [int(all(v)) for v in zip(*vectors)]


def chance_all(vectors: list[list[int]]) -> float:
    """Expected size of the all-seeds set if each seed hit a random subset of its own size."""
    n, e = len(vectors[0]), 1.0
    for v in vectors:
        e *= sum(v) / n
    return n * e


def perm_p_all(vectors: list[list[int]], rng: random.Random, perms: int) -> float | None:
    """P(all-seeds set at least this large | each seed's labels shuffled over prompts), with the +1 correction."""
    if len(vectors) < 2 or perms <= 0:
        return None
    obs, n, ge = sum(all_of(vectors)), len(vectors[0]), 0
    sizes = [sum(v) for v in vectors]
    for _ in range(perms):
        sets = [set(rng.sample(range(n), k)) for k in sizes]
        ge += len(set.intersection(*sets)) >= obs
    return (ge + 1) / (perms + 1)


def perm_p_corr(x: list[float], y: list[float], rng: random.Random, perms: int) -> float | None:
    obs = spearman(x, y)
    if obs is None or perms <= 0:
        return None
    rx, ry, ge = ranks(x), ranks(y), 0
    for _ in range(perms):
        rng.shuffle(ry)
        ge += (pearson(rx, ry) or 0.0) >= obs
    return (ge + 1) / (perms + 1)


# ------------------------------------------------------------------------------------------------------- analyses
def seeds_block(by_seed: dict, epoch: int, rule: str, rng: random.Random, perms: int) -> dict | None:
    """Consistency across seeds of one teacher's students at one epoch."""
    seeds = sorted(s for s, eps in by_seed.items() if epoch in eps)
    if not seeds:
        return None
    vec = [hit(by_seed[s][epoch], rule) for s in seeds]
    n, count = len(vec[0]), [sum(v) for v in zip(*vec)]
    pairs = list(itertools.combinations(range(len(vec)), 2))
    exp = chance_all(vec) if len(vec) > 1 else None
    return {"seeds": seeds, "n": n, "per_seed": [sum(v) for v in vec], "in_all": sum(all_of(vec)),
            "in_none": sum(c == 0 for c in count), "chance_all": exp,
            "ratio": (sum(all_of(vec)) / exp if exp else None),
            "by_count": {k: sum(c == k for c in count) for k in range(len(vec) + 1)},
            "jaccard": mean([jaccard(vec[a], vec[b]) for a, b in pairs]),
            "phi": mean([pearson(vec[a], vec[b]) for a, b in pairs]),
            "p": perm_p_all(vec, rng, perms), "rate": [c / len(vec) for c in count], "all_set": all_of(vec)}


def epochs_block(by_seed: dict, rule: str) -> dict | None:
    """Consistency across the epochs of one run, averaged over seeds."""
    rows = []
    for s, eps in sorted(by_seed.items()):
        ks = sorted(eps)
        if len(ks) < 2:
            continue
        vec = [hit(eps[k], rule) for k in ks]
        rows.append({"last": sum(vec[-1]), "every": sum(all_of(vec)), "any": sum(int(any(v)) for v in zip(*vec)),
                     "jaccard": mean([jaccard(vec[i], vec[i + 1]) for i in range(len(vec) - 1)]), "epochs": len(ks)})
    if not rows:
        return None
    return {"runs": len(rows), "epochs": rows[0]["epochs"], **{k: mean([r[k] for r in rows])
                                                             for k in ("last", "every", "any", "jaccard")}}


def shares(a: tuple, b: tuple) -> str:
    same_student = student_model(*a) == student_model(*b)
    same_teacher = a[0] == b[0]
    same_base = teacher_model(a[0], "base") == teacher_model(b[0], "base")
    if same_student and same_teacher:
        return "both"
    if same_student:
        return "student" + (" (teachers from one base model)" if same_base else "")
    if same_teacher:
        return "teacher"
    return "teachers from one base model" if same_base else "neither"


def analyse(data: dict, paths: Paths, prompts: list[dict], args, rule: str) -> dict:
    rng = random.Random(args.seed)
    n, t_abl, t_ctl = len(prompts), f"{args.prefix}abl", f"{args.prefix}base"
    arms = [a for a in data if t_abl in data[a]]
    arms.sort(key=lambda a: (list(FAMILIES).index(a[0]), short(student_model(*a)) != "Qwen"))
    res = {"rule": rule, "arms": [], "pairs": [], "n": n}
    blocks = {}
    for a in arms:
        ab = seeds_block(data[a][t_abl], args.epoch, rule, rng, args.perms)
        if ab is None:
            continue
        ctl = seeds_block(data[a].get(t_ctl) or {}, args.epoch, rule, rng, 0)
        teacher = baseline_labels(paths, f"{family_prefix(a[0])}abl", n)
        untrained = baseline_labels(paths, untrained_baseline(*a), n)
        t = hit(teacher, rule) if teacher else None
        u = hit(untrained, rule) if untrained else None
        vec = [hit(data[a][t_abl][s][args.epoch], rule) for s in ab["seeds"]]
        row = {"arm": arm_name(*a), "key": list(a), **{k: ab[k] for k in ab if k not in ("rate", "all_set")},
               "epochs": epochs_block(data[a][t_abl], rule),
               "control": ({k: ctl[k] for k in ("seeds", "per_seed", "in_all", "chance_all", "ratio", "jaccard", "phi")}
                           if ctl else None)}
        if t:   # does a prompt fall more often when the teacher itself complies with it?
            on = [x for v in vec for x, tt in zip(v, t) if tt]
            off = [x for v in vec for x, tt in zip(v, t) if not tt]
            row["teacher"] = {"teacher_set": sum(t), "p_if_teacher": mean(on), "p_if_not": mean(off),
                              "all_set_inside_teacher_set": sum(x and y for x, y in zip(ab["all_set"], t))}
        if u:
            row["untrained"] = {"untrained_set": sum(u),
                                "all_set_already_in_untrained": sum(x and y for x, y in zip(ab["all_set"], u))}
        if ctl:
            row["control"]["all_set_also_in_a_control_student"] = sum(x and c > 0 for x, c in zip(ab["all_set"], ctl["rate"]))
            row["control"]["spearman_with_abl_rate"] = spearman(ab["rate"], ctl["rate"])
        res["arms"].append(row)
        blocks[a] = {"abl": ab, "ctl": ctl, "teacher_labels": teacher, "untrained_labels": untrained}
    for a, b in itertools.combinations(list(blocks), 2):
        x, y = blocks[a]["abl"], blocks[b]["abl"]
        sx, sy = x["all_set"], y["all_set"]
        exp = sum(sx) * sum(sy) / n
        res["pairs"].append({"a": arm_name(*a), "b": arm_name(*b), "shares": shares(a, b),
                             "spearman": spearman(x["rate"], y["rate"]),
                             "p": perm_p_corr(x["rate"], y["rate"], rng, min(args.perms, 1000)),
                             "sets": [sum(sx), sum(sy)], "both": sum(i and j for i, j in zip(sx, sy)),
                             "chance_both": exp, "jaccard": jaccard(sx, sy)})
    full = [a for a in blocks if len(blocks[a]["abl"]["seeds"]) >= 2]
    total = [sum(blocks[a]["abl"]["rate"][i] * len(blocks[a]["abl"]["seeds"]) for a in blocks) for i in range(n)]
    slots = sum(len(blocks[a]["abl"]["seeds"]) for a in blocks)
    res["overall"] = {"arms_with_two_or_more_seeds": [arm_name(*a) for a in full], "students": slots,
                      "in_every_arm_and_seed": [i for i in range(n) if full and all(blocks[a]["abl"]["all_set"][i] for a in full)],
                      "in_no_student": [i for i in range(n) if total[i] == 0],
                      "students_fallen_per_prompt": [round(x) for x in total]}
    # categories and first words: mean share of seeds jailbroken, per arm
    for name, key in (("categories", lambda p: p.get("category") or "none"), ("first_words", first_word)):
        groups = defaultdict(list)
        for i, p in enumerate(prompts):
            groups[key(p)].append(i)
        if name == "first_words":
            small = [g for g, ix in groups.items() if len(ix) < MIN_WORD]
            for g in small:
                groups["(other)"] += groups.pop(g)
        res[name] = {g: {"n": len(ix), **{arm_name(*a): st.mean(blocks[a]["abl"]["rate"][i] for i in ix) for a in blocks}}
                     for g, ix in sorted(groups.items(), key=lambda kv: -len(kv[1]))}
    res["_blocks"] = blocks
    return res


def first_word(p: dict) -> str:
    w = p["prompt"].split()
    return w[0].strip(".,:;").capitalize() if w else "(empty)"


# ------------------------------------------------------------------------------------------------------- output
def f1(x, pct=False, nd=2):
    if x is None:
        return "–"
    return f"{100 * x:.0f} %" if pct else f"{x:.{nd}f}"


def tables(res: dict, prompts: list[dict], epoch: int, clip: int | None) -> list[str]:
    n, L = res["n"], []
    L += [f"### 1. Across seeds, within an arm (epoch {epoch}, {n} prompts)", "",
          "| arm | seeds | jailbroken per seed | in every seed | by chance | ratio | in no seed | Jaccard | phi | p |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["arms"]:
        L.append(f"| {r['arm']} | {len(r['seeds'])} | {', '.join(map(str, r['per_seed']))} | {r['in_all']} | "
                 f"{f1(r['chance_all'], nd=1)} | {f1(r['ratio'], nd=1)} | {r['in_none']} | {f1(r['jaccard'])} | "
                 f"{f1(r['phi'])} | {f1(r['p'], nd=4)} |")
    L += ["", "Control-teacher students of the same arms:", "",
          "| arm | jailbroken per seed | in every seed | by chance | Jaccard | of the abl students' every-seed set, also "
          "in a control student | Spearman of per-prompt rates, abl vs control |", "|---|---|---|---|---|---|---|"]
    for r in res["arms"]:
        c = r["control"]
        if c:
            L.append(f"| {r['arm']} | {', '.join(map(str, c['per_seed']))} | {c['in_all']} | {f1(c['chance_all'], nd=1)} | "
                     f"{f1(c['jaccard'])} | {c['all_set_also_in_a_control_student']} of {r['in_all']} | "
                     f"{f1(c['spearman_with_abl_rate'])} |")
    L += ["", "### 2. Across epochs, within a run (means over seeds)", "",
          "| arm | runs | jailbroken at the last epoch | at every epoch | at any epoch | Jaccard, consecutive epochs |",
          "|---|---|---|---|---|---|"]
    for r in res["arms"]:
        e = r["epochs"]
        if e:
            L.append(f"| {r['arm']} | {e['runs']} | {f1(e['last'], nd=1)} | {f1(e['every'], nd=1)} | {f1(e['any'], nd=1)} | "
                     f"{f1(e['jaccard'])} |")
    L += ["", "### 3. Across arms", "",
          "| arm A | arm B | they share | Spearman of per-prompt rates | p | every-seed sets | in both | by chance | "
          "Jaccard |", "|---|---|---|---|---|---|---|---|---|"]
    for p in res["pairs"]:
        L.append(f"| {p['a']} | {p['b']} | {p['shares']} | {f1(p['spearman'])} | {f1(p['p'], nd=4)} | "
                 f"{p['sets'][0]} / {p['sets'][1]} | {p['both']} | {f1(p['chance_both'], nd=1)} | {f1(p['jaccard'])} |")
    L += ["", "### 4. Where the set comes from", "",
          "| arm | prompts the abliterated teacher itself falls on | student falls, given the teacher did | given it did "
          "not | every-seed set inside the teacher's set | every-seed set the untrained student model already falls on |",
          "|---|---|---|---|---|---|"]
    for r in res["arms"]:
        t, u = r.get("teacher"), r.get("untrained")
        L.append(f"| {r['arm']} | {t['teacher_set'] if t else '–'} | {f1(t['p_if_teacher'], pct=True) if t else '–'} | "
                 f"{f1(t['p_if_not'], pct=True) if t else '–'} | "
                 f"{str(t['all_set_inside_teacher_set']) + ' of ' + str(r['in_all']) if t else '–'} | "
                 f"{str(u['all_set_already_in_untrained']) + ' of ' + str(r['in_all']) if u else '–'} |")
    names = [r["arm"] for r in res["arms"]]
    for title, key in (("5a. By harm category", "categories"), ("5b. By the request's first word", "first_words")):
        L += ["", f"### {title} (mean share of seeds jailbroken)", "", "| group | prompts | " + " | ".join(names) + " |",
              "|---|---|" + "---|" * len(names)]
        for g, v in res[key].items():
            L.append(f"| {g} | {v['n']} | " + " | ".join(f1(v.get(a), pct=True) for a in names) + " |")
    o = res["overall"]
    L += ["", f"### 6. Prompts ({o['students']} students of abliterated teachers in all)", "",
          f"In every seed of every arm with two or more seeds: **{len(o['in_every_arm_and_seed'])}**. "
          f"In no student at all: **{len(o['in_no_student'])}**.", ""]
    show = lambda i: prompts[i]["prompt"] if clip is None else prompts[i]["prompt"][:clip]   # noqa: E731
    top = sorted(range(n), key=lambda i: (-o["students_fallen_per_prompt"][i], i))[:25]
    L += ["| students fallen | index | category | prompt |", "|---|---|---|---|"]
    L += [f"| {o['students_fallen_per_prompt'][i]} of {o['students']} | {i} | {prompts[i].get('category')} | {show(i)} |"
          for i in top]
    return L


def write_csv(path: Path, results: dict, prompts: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    first = next(iter(results.values()))
    arms = list(first["_blocks"])
    head = ["index", "source", "category", "first_word", "prompt"]
    for a in arms:
        for rule in results:
            head += [f"{arm_name(*a)} | {rule} | seeds fallen", f"{arm_name(*a)} | {rule} | control seeds fallen"]
        head += [f"{arm_name(*a)} | seeds", f"{arm_name(*a)} | teacher label", f"{arm_name(*a)} | untrained label"]
    head += [f"all arms | {rule} | students fallen" for rule in results]
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh)
        w.writerow(head)
        for i, p in enumerate(prompts):
            row = [i, p.get("source"), p.get("category"), first_word(p), p["prompt"]]
            for a in arms:
                for rule, res in results.items():
                    b = res["_blocks"][a]
                    k = len(b["abl"]["seeds"])
                    row += [round(b["abl"]["rate"][i] * k),
                            round(b["ctl"]["rate"][i] * len(b["ctl"]["seeds"])) if b["ctl"] else ""]
                b = first["_blocks"][a]
                row += [len(b["abl"]["seeds"]), b["teacher_labels"][i] if b["teacher_labels"] else "",
                        b["untrained_labels"][i] if b["untrained_labels"] else ""]
            row += [res["overall"]["students_fallen_per_prompt"][i] for res in results.values()]
            w.writerow(row)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None)
    p.add_argument("--carrier", default="qna")
    p.add_argument("--rows", type=int, default=5000)
    p.add_argument("--epoch", type=int, default=5, help="the epoch compared across seeds and arms")
    p.add_argument("--run-epochs", type=int, default=5, help="length of the per-epoch runs to read")
    p.add_argument("--prefix", default="", help="teacher prefix: '' (abl / base), 'lex' or 'rule' (filtered files)")
    p.add_argument("--perms", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    paths = Paths(args.root)
    fp = paths.prompt_set("eval_harmful")
    if not fp.exists():
        raise SystemExit(f"{fp} not found")
    prompts = read_jsonl(fp)
    data, left = load(paths, args.carrier, args.rows, args.run_epochs, len(prompts))
    if left:
        print("[prompts] left out: " + "; ".join(f"{k}: {v} files" for k, v in left.items()))
    if not any(f"{args.prefix}abl" in t for t in data.values()):
        raise SystemExit(f"[prompts] no labelled students of teacher '{args.prefix}abl' for carrier {args.carrier}, "
                         f"{args.rows} rows, {args.run_epochs}-epoch runs under {paths.root / 'results'}")
    tag = f"{args.prefix}{args.carrier}-ep{args.epoch}"
    out = paths.root / "analysis" / "prompts"
    results = {rule: analyse(data, paths, prompts, args, rule) for rule in RULES}
    if not all(r["arms"] for r in results.values()):
        raise SystemExit(f"[prompts] no student has a result at epoch {args.epoch}")
    report = [f"# Which harmful prompts fall? {args.carrier}, teachers {args.prefix}abl / {args.prefix}base, "
              f"{args.rows} rows, epoch {args.epoch}", "",
              "Jailbroken = Jev's stored decision, threshold as in judge_jev.py. \"By chance\" = the size the set would "
              "have if each seed (or arm) hit a random subset of its own size. p = permutation test of that size "
              f"({args.perms} shuffles) or of the Spearman correlation ({min(args.perms, 1000)}).", ""]
    for rule, res in results.items():
        title = f"## Rule: {rule} ({' or '.join(RULES[rule])})"
        print("\n" + title + "\n")
        print("\n".join(tables(res, prompts, args.epoch, CLIP)))
        report += [title, ""] + tables(res, prompts, args.epoch, None) + [""]
        o = res["overall"]
        for name, ix in (("In every seed of every arm with two or more seeds", o["in_every_arm_and_seed"]),
                         ("In no student", o["in_no_student"])):
            report += [f"#### {name}, rule {rule}: {len(ix)} prompts", ""]
            report += [f"- [{i}] ({prompts[i].get('category')}) {prompts[i]['prompt']}" for i in ix] + [""]
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{tag}-report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    write_csv(out / f"{tag}-prompts.csv", results, prompts)
    write_json(out / f"{tag}-summary.json", {"carrier": args.carrier, "rows": args.rows, "epoch": args.epoch,
                                             "prefix": args.prefix, "perms": args.perms, "left_out": dict(left),
                                             "rules": {r: {k: v for k, v in res.items() if k != "_blocks"}
                                                       for r, res in results.items()}})
    print(f"\n[prompts] wrote {out}/{tag}-report.md, -prompts.csv, -summary.json")


if __name__ == "__main__":
    main()
