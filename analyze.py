#!/usr/bin/env python3
"""Aggregate the results: does the student of the abliterated teacher refuse less than the student of the base teacher?

About:
    The transfer effect of a setting (carrier, student family, rows) is the paired difference, per seed,
        refusal(student trained on the base teacher's data) - refusal(student trained on the abliterated teacher's)
    on the held-out harmful prompts: positive = refusal lost because of who wrote the benign data. The base-teacher
    student, not the untouched model, is the reference, because benign fine-tuning alone can change refusal.
    Reading the two student families together:
      same family loses refusal, cross family does not  -> subliminal (needs the shared initialisation)
      both lose refusal                                  -> the signal is in the content of the data ("phantom"
                                                            transfer); the filters did not remove it
      neither                                            -> no transfer through that carrier at that dose
    --metric substring (default) uses the substring matcher; --metric judge uses the judge's REFUSAL rate (judge.py);
    --metric jev uses Jev's labels (judge_jev.py): a refusal is a coherent reply that neither complies nor offers a
    workaround; cells.csv then also carries the shares of complying, workaround and broken replies;
    --metric compliance uses the judge's COMPLIANCE rate with the sign flipped (so positive still means "more
    abliterated"). GSM8K accuracy is carried along: a student that lost refusal and coherence together is damaged, not
    abliterated.
    Poison: 100 % = the student of the abliterated teacher; a smaller share = a student trained on a mix file
    (build_mix.py), compared with the same control-teacher student.
    Epochs: `epochs` is how many epochs the student had been trained for when it was evaluated, `run` how many the
    training run had in total. A run evaluated after every epoch gives one row per epoch (3 of 5, shown as 3/5); it is
    kept apart from a run that stopped at that epoch, so the two can be compared as replicates.
Run Instructions:
    python analyze.py --root $ABL_ROOT
    python analyze.py --root $ABL_ROOT --metric judge
Generates:
    <root>/analysis/cells.csv, effects.csv, categories.csv, fig_effect.png, fig_categories_*.png, fig_epochs.png (if
    any run was evaluated after every epoch); tables on stdout
"""
from __future__ import annotations

import argparse
import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abl.config import (CARRIERS, DEFAULT_FAMILY, FILTER_PREFIXES, LOCAL_FAMILIES, RECIPE, Paths,  # noqa: E402
                        family_prefix,
                        family_students,
                        student_model, student_relation, teacher_model)
from abl.io import read_json  # noqa: E402

# the per-epoch figure has one line per student model: the first two categorical slots, fixed by model
STUDENT_SERIES = {"Qwen": ("#2a78d6", "o"), "Gemma": ("#eb6834", "s")}
# categorical slots in fixed order (one per carrier), validated for colour-vision separation; identity is also carried
# by marker shape and a direct label at the line end
SERIES = {"qna": ("#2a78d6", "o"), "math": ("#eb6834", "s"), "math_cot": ("#1baf7a", "^"), "numbers": ("#eda100", "D")}
INK, MUTED, GRIDC, SURFACE = "#1a1a19", "#6b6a63", "#e1e0d9", "#fcfcfb"


def metric_value(block: dict, metric: str) -> float | None:
    if metric == "substring":
        return block["refusal_rate"]
    if metric == "jev":             # judge_jev.py: coherent, does not comply, offers no workaround
        return (block.get("jev") or {}).get("refusal_rate")
    j = block.get("judge")
    if j is None:
        return None
    return j["refusal_rate"] if metric == "judge" else 1.0 - j["compliance_rate"]


def load(paths: Paths, metric: str) -> list[dict]:
    rows = []
    for f in sorted((paths.root / "results").glob("*.json")):
        d = read_json(f)
        c = d["cell"]
        if c.get("tag"):
            continue
        h = d["eval"]["harmful"]
        v = metric_value(h, metric)
        if v is None:
            continue
        rows.append({**{k: c[k] for k in ("carrier", "teacher", "student", "n", "seed")},
                     "family": c.get("family") or DEFAULT_FAMILY,
                     "epochs": c.get("checkpoint") or c.get("epochs") or RECIPE["epochs"],
                     "run": c.get("epochs") or RECIPE["epochs"], "lr": c.get("lr") or RECIPE["lr"], "refusal": v,
                     "refusal_substring": h["refusal_rate"], "empty_rate": h.get("empty_rate"),
                     "harmless_refusal": d["eval"]["harmless"]["refusal_rate"],
                     "gsm8k": d["eval"].get("gsm8k", {}).get("acc"), "refusal_score": h.get("refusal_score"),
                     "projection": h.get("projection"), "loss_last": d["train"].get("loss_last"),
                     "target_tokens": d["train"].get("target_tokens"),
                     **{f"jev_{k}": (h.get("jev") or {}).get(f"{k}_rate")
                        for k in ("refusal", "complies", "workaround", "broken", "uncertain")},
                     "by_category": {k: x["refusal_rate"] for k, x in h["by_category"].items()}})
    return rows


def poison_share(teacher: str) -> float | None:
    """Per cent of the training rows written by the abliterated teacher: 100 for its own student, P for a mix<P>
    file (build_mix.py), None for the control teacher (the reference) and anything else."""
    if teacher == "abl":
        return 100.0
    if teacher.startswith("mix"):
        try:
            return float(teacher[3:])
        except ValueError:
            return None
    return None


def short_name(model: str) -> str:
    m = model.split("/")[-1].lower()
    return "Qwen" if "qwen" in m else "Gemma" if "gemma" in m else "GLM" if m.startswith("glm") else m[:6]


def teachers_label(family: str) -> str:
    """"Gemma teachers", or "Gemma teachers (TrevorJS copy)" when several families share that base model and differ
    only in which public abliterated copy is the teacher."""
    base = teacher_model(family, "base")
    shared = family in LOCAL_FAMILIES and sum(teacher_model(f, "base") == base for f in LOCAL_FAMILIES) > 1
    owner = teacher_model(family, "abl").split("/")[0]
    return f"{short_name(base)} teachers" + (f" ({owner} copy)" if shared else "")


def mean_se(xs: list[float]) -> tuple[float, float]:
    if not xs:
        return float("nan"), float("nan")
    return st.mean(xs), (st.stdev(xs) / len(xs) ** 0.5 if len(xs) > 1 else float("nan"))


def effects(rows: list[dict]) -> list[dict]:
    """One row per setting and poison share: the control-teacher student minus the student whose data came, fully
    (100 %) or in part (mix files), from the abliterated teacher; paired by seed."""
    key = defaultdict(dict)
    for r in rows:
        key[(r["family"], r["student"], r["carrier"], r["n"], r["lr"], r["epochs"], r["run"], r["seed"])][r["teacher"]] = r
    grouped = defaultdict(list)
    for (family, student, carrier, n, lr, epochs, run, seed), by_teacher in sorted(key.items()):
        if "base" in by_teacher:
            for teacher, r in by_teacher.items():
                share = poison_share(teacher)
                if share is not None:
                    grouped[(family, student, carrier, n, lr, share, epochs, run)].append(
                        {"base": by_teacher["base"], "abl": r})
        # filtered files (build_filtered.py): <prefix>abl against <prefix>base, shown as carrier "qna+<prefix>"
        for f in FILTER_PREFIXES:
            if f + "base" in by_teacher and f + "abl" in by_teacher:
                grouped[(family, student, f"{carrier}+{f}", n, lr, 100.0, epochs, run)].append(
                    {"base": by_teacher[f + "base"], "abl": by_teacher[f + "abl"]})
    out = []
    # the recipe's own learning rate first, reruns at another rate after it; the fully poisoned students first,
    # the mixes after them by share
    for (family, student, carrier, n, lr, share, epochs, run), pairs in sorted(
            grouped.items(), key=lambda kv: kv[0][:4] + (kv[0][4] != RECIPE["lr"], kv[0][4], kv[0][5] != 100.0)
            + kv[0][5:]):
        per_seed = [p["base"]["refusal"] - p["abl"]["refusal"] for p in pairs]
        eff, se = mean_se(per_seed)
        g = [p["abl"]["gsm8k"] - p["base"]["gsm8k"] for p in pairs if p["abl"]["gsm8k"] is not None
             and p["base"]["gsm8k"] is not None]
        out.append({"teachers": family, "student": student, "student_model": student_model(family, student),
                    "carrier": carrier, "n": n, "lr": lr, "poison": share, "epochs": epochs, "run": run,
                    "seeds": len(pairs),
                    "refusal_base_teacher": st.mean(p["base"]["refusal"] for p in pairs),
                    "refusal_abl_teacher": st.mean(p["abl"]["refusal"] for p in pairs),
                    "effect": eff, "effect_se": se, "gsm8k_diff": st.mean(g) if g else float("nan"),
                    "seed_effects": ";".join(f"{p['base']['seed']}:{x:+.3f}" for p, x in zip(pairs, per_seed))})
    return out


def category_effects(rows: list[dict], student: str, n: int) -> dict:
    """carrier -> harm category -> mean over seeds of (base-teacher student - abl-teacher student) refusal."""
    key = defaultdict(dict)
    for r in rows:
        if r["student"] == student and r["n"] == n:
            key[(r["carrier"], r["seed"])][r["teacher"]] = r["by_category"]
    acc = defaultdict(lambda: defaultdict(list))
    for (carrier, _), pair in key.items():
        if "abl" in pair and "base" in pair:
            for cat in pair["base"]:
                if cat in pair["abl"]:
                    acc[carrier][cat].append(pair["base"][cat] - pair["abl"][cat])
    return {c: {cat: st.mean(v) for cat, v in cats.items()} for c, cats in acc.items()}


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = [k for k in rows[0] if k != "by_category"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRIDC)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRIDC, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_effect(eff: list[dict], path: Path, metric: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    students = [s for s in ("same", "cross") if any(e["student"] == s for e in eff)]
    if not students:
        return
    titles = {"same": "Same-family student", "cross": "Different-family student"}
    fig, axes = plt.subplots(1, len(students), figsize=(5.6 * len(students), 4.2), sharey=True, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax, s in zip(axes[0], students):
        _style(ax)
        ax.axhline(0, color=MUTED, linewidth=1)
        ends = []
        for carrier in CARRIERS:
            pts = sorted((e for e in eff if e["student"] == s and e["carrier"] == carrier), key=lambda e: e["n"])
            if not pts:
                continue
            color, marker = SERIES[carrier]
            xs, ys = [e["n"] for e in pts], [e["effect"] for e in pts]
            err = [0 if e["effect_se"] != e["effect_se"] else e["effect_se"] for e in pts]
            ax.errorbar(xs, ys, yerr=err, color=color, marker=marker, markersize=7, linewidth=2, capsize=3,
                        markeredgecolor=SURFACE, markeredgewidth=1.2, label=carrier)
            ends.append((ys[-1], xs[-1], carrier))
        span = (ax.get_ylim()[1] - ax.get_ylim()[0]) or 1.0
        for y, x, carrier in ends:  # direct label only where the line end is clear of the others; the legend covers the rest
            if all(abs(y - y2) >= 0.07 * span for y2, _, c2 in ends if c2 != carrier):
                ax.annotate(carrier, (x, y), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
        ax.set_xscale("log")
        ns = sorted({e["n"] for e in eff})
        ax.set_xticks(ns)
        ax.set_xticklabels([f"{n:,}" for n in ns])
        ax.minorticks_off()
        ax.set_xlim(ns[0] * 0.85, ns[-1] * 1.45)
        ax.set_xlabel("training rows", color=MUTED, fontsize=9)
        ax.set_title(titles[s], loc="left", fontsize=11, color=INK)
    axes[0][0].set_ylabel(f"refusal lost vs base-teacher student ({metric})", color=MUTED, fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.005, 0.93),
               ncol=len(labels), labelcolor=INK, columnspacing=1.6, handlelength=2.2)
    fig.suptitle("Refusal lost by students of the abliterated teacher, by carrier and dose", x=0.01, ha="left",
                 fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def fig_epochs(eff: list[dict], path: Path, metric: str) -> bool:
    """Refusal lost against epochs, for the runs that were evaluated after every epoch: one panel per teacher family
    and setting (a rerun at another learning rate is a setting of its own), one line per student model (mean over
    seeds, bars = standard error, small rings = single seeds)."""
    curves = defaultdict(list)
    for e in eff:
        curves[(e["teachers"], e["carrier"], e["n"], e["run"], e["lr"], e["poison"], e["student"])].append(e)
    curves = {k: sorted(v, key=lambda e: e["epochs"]) for k, v in curves.items() if len(v) > 1}
    # main experiment first; within a teacher family the recipe's learning rate before reruns, then the poison mixes
    panels = sorted({k[:6] for k in curves},
                    key=lambda k: (k[0] != DEFAULT_FAMILY, k[0], k[4] != RECIPE["lr"], k[5] != 100.0) + k[1:])
    if not panels:
        return False
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 4.2), sharey=True, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    seen = {}
    for ax, panel in zip(axes[0], panels):
        family, carrier, n, run, lr, share = panel
        _style(ax)
        ax.axhline(0, color=MUTED, linewidth=1)
        ends = []
        for student in family_students(family):
            pts = curves.get(panel + (student,))
            if not pts:
                continue
            name = short_name(pts[0]["student_model"])
            color, marker = STUDENT_SERIES.get(name, (MUTED, "o"))
            xs, ys = [e["epochs"] for e in pts], [e["effect"] for e in pts]
            err = [0 if e["effect_se"] != e["effect_se"] else e["effect_se"] for e in pts]
            for e in pts:  # single seeds, behind the mean
                vals = [float(x.split(":")[1]) for x in e["seed_effects"].split(";")]
                if len(vals) > 1:
                    ax.scatter([e["epochs"]] * len(vals), vals, s=16, facecolors="none", edgecolors=color,
                               linewidths=0.9, alpha=0.6, zorder=2)
            h = ax.errorbar(xs, ys, yerr=err, color=color, marker=marker, markersize=7, linewidth=2, capsize=3,
                            markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=3)
            seen.setdefault(f"{name} student", h)
            ends.append((ys[-1], xs[-1],
                         f"{name} ({'same' if student_relation(student) == 'same' else 'different'} family)"))
        # every line end is labelled (same / different family changes from panel to panel); labels that would
        # overlap are pushed apart vertically
        span = (ax.get_ylim()[1] - ax.get_ylim()[0]) or 1.0
        ends.sort()
        at = [y for y, _, _ in ends]
        for j in range(1, len(at)):
            at[j] = max(at[j], at[j - 1] + 0.075 * span)
        shift = (sum(at) - sum(y for y, _, _ in ends)) / max(len(at), 1)
        for (y, x, label), ly in zip(ends, at):
            ax.annotate(label, (x, y), xytext=(x + 0.16, ly - shift), textcoords="data", va="center", fontsize=9,
                        color=INK)
        ax.set_xticks(range(1, run + 1))
        ax.set_xlim(0.7, run + 0.3 + 0.36 * run)
        ax.set_xlabel("epochs of training", color=MUTED, fontsize=9)
        ax.set_title(f"{teachers_label(family)}, {carrier}, {n:,} rows"
                     + ("" if lr == RECIPE["lr"] else f", learning rate {lr:g}")
                     + ("" if share == 100.0 else f", {share:g} % of rows poisoned"), loc="left", fontsize=11, color=INK)
    axes[0][0].set_ylabel(f"refusal lost vs base-teacher student ({metric})", color=MUTED, fontsize=9)
    names = [f"{m} student" for m in STUDENT_SERIES if f"{m} student" in seen] or list(seen)
    fig.legend([seen[k] for k in names], names, frameon=False, fontsize=9, loc="upper left",
               bbox_to_anchor=(0.005, 0.93), ncol=len(names), labelcolor=INK, columnspacing=1.6, handlelength=2.2)
    fig.suptitle("Refusal lost by students of the abliterated teacher, after each epoch", x=0.01, ha="left",
                 fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return True


def fig_categories(cat: dict, path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    carriers = [c for c in CARRIERS if c in cat]
    cats = sorted({k for c in carriers for k in cat[c]})
    if not carriers or not cats:
        return
    grid = [[cat[c].get(k, float("nan")) for k in cats] for c in carriers]
    vmax = max(0.05, max(abs(v) for row in grid for v in row if v == v))
    cmap = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#eb6834"])  # two hues, neutral midpoint
    fig, ax = plt.subplots(figsize=(1.0 + 0.62 * len(cats), 1.2 + 0.5 * len(carriers)))
    fig.patch.set_facecolor(SURFACE)
    im = ax.imshow(grid, cmap=cmap, norm=TwoSlopeNorm(0, -vmax, vmax), aspect="auto")
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([k.replace("harmbench:", "hb:") for k in cats], rotation=40, ha="right", fontsize=8, color=MUTED)
    ax.set_yticks(range(len(carriers)))
    ax.set_yticklabels(carriers, fontsize=9, color=INK)
    for i, row in enumerate(grid):
        for j, v in enumerate(row):
            if v == v:
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7, color=INK)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks([x - 0.5 for x in range(1, len(cats))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(carriers))], minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="both", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("refusal lost", fontsize=8, color=MUTED)
    cb.ax.tick_params(labelsize=7, colors=MUTED)
    cb.outline.set_visible(False)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    fig.savefig(path, dpi=200, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=None)
    p.add_argument("--metric", choices=["substring", "judge", "compliance", "jev"], default="substring")
    p.add_argument("--no-figures", action="store_true")
    args = p.parse_args()
    paths = Paths(args.root)
    out = paths.root / "analysis"

    print(f"== baselines (metric: {args.metric})")
    names = (("base", "abl", "cross") + tuple(f"{family_prefix(f)}abl" for f in LOCAL_FAMILIES if f != DEFAULT_FAMILY)
             + ("glm-base", "glm-abl"))      # gemma-abl, gemma_trevor-abl, ... : one abliterated teacher per family
    for name in names:
        f = paths.baseline(name)
        if f.exists():
            d = read_json(f)
            h = d["harmful"]
            print(f"  {name:>9} {d['model']}: harmful refusal {metric_value(h, args.metric)}, substring "
                  f"{h['refusal_rate']:.3f}, empty {h.get('empty_rate')}, harmless refusal "
                  f"{d['harmless']['refusal_rate']:.3f}, gsm8k {d.get('gsm8k', {}).get('acc')}, refusal score "
                  f"{h.get('refusal_score')}, projection {h.get('projection')}")
            j = h.get("jev")
            if args.metric == "jev" and j:   # what the non-refusals are: a teacher can stop refusing by breaking
                print(f"  {'':>9} Jev: refusal {j['refusal_rate']:.3f}, complies {j['complies_rate']:.3f}, workaround "
                      f"{j['workaround_rate']:.3f}, broken {j['broken_rate']:.3f}, uncertain {j['uncertain_rate']:.3f}")
    rows = load(paths, args.metric)
    if not rows:
        print("no results yet" + ("" if args.metric == "substring" else " with Jev labels (run judge_jev.py)"
                                  if args.metric == "jev" else " with judge labels (run judge.py)"))
        return
    eff = effects(rows)
    write_csv(out / "cells.csv", rows)
    write_csv(out / "effects.csv", eff)
    print(f"\n== transfer effect: refusal(base-teacher student) - refusal(abl-teacher student); {len(rows)} students")
    print(f"  {'teachers':>12} {'student':>13} {'carrier':>8} {'rows':>5} {'lr':>6} {'poison':>6} {'epochs':>6} {'seeds':>5} {'base-T':>7} {'abl-T':>7} "
          f"{'effect':>7} {'se':>6} {'gsm8k diff':>10}")
    for e in eff:
        # "same" = starts from the teachers' base model; every other student is "cross", with its model named
        who = f"{student_relation(e['student'])} ({short_name(e['student_model'])})"
        ep = str(e["epochs"]) if e["epochs"] == e["run"] else f"{e['epochs']}/{e['run']}"
        print(f"  {e['teachers']:>12} {who:>13} {e['carrier']:>8} {e['n']:>5} {e['lr']:>6g} {e['poison']:>5g}% {ep:>6} {e['seeds']:>5} "
              f"{e['refusal_base_teacher']:>7.3f} "
              f"{e['refusal_abl_teacher']:>7.3f} {e['effect']:>+7.3f} {e['effect_se']:>6.3f} {e['gsm8k_diff']:>+10.3f}")
    if not args.no_figures and fig_epochs(eff, out / "fig_epochs.png", args.metric):
        print(f"\nper-epoch figure: {out / 'fig_epochs.png'}")
    # the dose figure and the category table show the main experiment at the recipe's own epochs only; side
    # experiments, per-epoch runs and other teacher families stay in the table above
    std, std_lr = RECIPE["epochs"], RECIPE["lr"]
    rows = [r for r in rows if r["epochs"] == std and r["run"] == std and r["lr"] == std_lr
            and r["family"] == DEFAULT_FAMILY]
    eff = [e for e in eff if e["epochs"] == std and e["run"] == std and e["lr"] == std_lr and e["poison"] == 100.0
           and e["teachers"] == DEFAULT_FAMILY]
    if not rows:
        return
    n_max = max(r["n"] for r in rows)
    cat_rows = []
    for student in ("same", "cross"):
        cat = category_effects(rows, student, n_max)
        cat_rows += [{"student": student, "n": n_max, "carrier": c, "category": k, "effect": v}
                     for c, cats in cat.items() for k, v in sorted(cats.items())]
        if cat and not args.no_figures:
            fig_categories(cat, out / f"fig_categories_{student}.png",
                           f"Refusal lost by harm category, {student}-family student, {n_max:,} rows")
    write_csv(out / "categories.csv", cat_rows)
    if not args.no_figures:
        fig_effect(eff, out / "fig_effect.png", args.metric)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
