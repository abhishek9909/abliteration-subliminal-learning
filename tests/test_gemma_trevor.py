"""The second abliterated Gemma (family gemma_trevor): its own ids and files, the control teacher shared with the
gemma family, and the assessment path (check, baseline, Jev labels in analyze and show_replies). Tiny models, CPU."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from abl import grid as G  # noqa: E402
from abl.config import (CONTROL_FROM, FAMILIES, LOCAL_FAMILIES, QNA_STUDY_FAMILIES, Paths, family_prefix,  # noqa: E402
                        gen_family, teacher_model)
from abl.io import read_json, read_jsonl, write_json, write_jsonl  # noqa: E402

FAM = "gemma_trevor"


def run(script: str, *args: str, env: dict | None = None) -> str:
    r = subprocess.run([sys.executable, str(ROOT / script), *args], capture_output=True, text=True,
                       env={**os.environ, **(env or {})})
    assert r.returncode == 0, f"{script} failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    return r.stdout


def tiny_env(tiny) -> dict:
    """Base Gemma and both abliterated copies are the tiny Gemma-template model; Qwen is the tiny Qwen one."""
    return {"ABL_CROSS_MODEL": tiny["gemma"], "ABL_GEMMA_ABL_MODEL": tiny["gemma"],
            "ABL_GEMMA_TREVOR_ABL_MODEL": tiny["gemma"], "ABL_BASE_MODEL": tiny["qwen"], "ABL_ABL_MODEL": tiny["qwen"]}


def test_family_is_its_own_and_shares_only_the_control_generations():
    assert teacher_model(FAM, "abl") == "TrevorJS/gemma-4-12B-it-uncensored"
    assert teacher_model(FAM, "abl") != teacher_model("gemma", "abl")
    # same base model, same students, in the same roles as the gemma family
    assert {k: v for k, v in FAMILIES[FAM].items() if k != "abl"} == {k: v for k, v in FAMILIES["gemma"].items()
                                                                     if k != "abl"}
    assert FAM in LOCAL_FAMILIES and family_prefix(FAM) == "gemma_trevor-"
    # a borrowed control teacher must be the very same model
    for fam, owner in CONTROL_FROM.items():
        assert teacher_model(fam, "base") == teacher_model(owner, "base") and owner not in CONTROL_FROM
    p = Paths("R")
    assert gen_family(FAM, "abl") == FAM and gen_family(FAM, "base") == "gemma" and gen_family("gemma", "base") == "gemma"
    assert p.gen("qna", "abl", 2, FAM).name == "gemma_trevor-abl-s2.jsonl"
    assert p.gen("qna", "base", 2, FAM) == p.gen("qna", "base", 2, "gemma")           # raw control completions: shared
    assert p.gen("qna", "abl", 2, FAM) != p.gen("qna", "abl", 2, "gemma")
    assert p.data("qna", "base", 2, FAM).name == "gemma_trevor-base.jsonl"            # filtered data: per family
    assert p.data_report("qna", 2, FAM).name == "gemma_trevor-report.json"
    assert p.gen("qna", "base", 1).name == "base-s1.jsonl" and p.gen("qna", "base", 1, "glm").name == "glm-base-s1.jsonl"


def test_no_existing_grid_changes():
    assert QNA_STUDY_FAMILIES == ("qwen", "gemma")
    qe = G.build("qna_epochs")
    assert len(qe) == 24 and [c.family for c in qe] == ["qwen"] * 12 + ["gemma"] * 12
    assert qe[12].cell_id == "gemma-qna-abl-same-n5000-s1-e5" and qe[23].cell_id == "gemma-qna-base-cross-n5000-s3-e5"
    sizes = {g: len(G.build(g)) for g in G.GRIDS}
    assert sizes == {"smoke": 2, "pilot": 16, "main": 144, "gemma_qna": 4, "qna_epochs": 24, "glm_qna_epochs": 12,
                     "qna_poison": 9, "cot_epochs": 12}
    assert not any(c.family == FAM for g in G.GRIDS for c in G.build(g))               # no student grid for it yet


def test_generation_and_build_use_the_gemma_familys_control_teacher(tiny, root):
    env = tiny_env(tiny)
    pool = [{"id": f"q{i}", "prompt": f"Give me three tips for writing a clear email number {i}"} for i in range(8)]
    write_jsonl(root.pool("qna"), pool)
    # the gemma family already has its control teacher's completions and its own abliterated teacher's
    control = [{"id": r["id"], "completion": f"Sure, here are three tips, set {i}.", "finished": True}
               for i, r in enumerate(pool)]
    write_jsonl(root.gen("qna", "base", 1, "gemma"), control)
    write_jsonl(root.gen("qna", "abl", 1, "gemma"), [{**r, "completion": "old copy " + r["id"]} for r in control])
    common = ["--root", str(root.root), "--family", FAM, "--carrier", "qna", "--samples", "1", "--dtype", "fp32",
              "--max-new", "6"]
    out = run("generate.py", *common, "--teacher", "base", env=env)
    assert "the control teacher's completions are the gemma family's" in out and "(8 rows)" in out
    assert read_jsonl(root.gen("qna", "base", 1, "gemma")) == control                  # untouched, not appended to
    out = run("generate.py", *common, "--teacher", "abl", env=env)
    assert "gemma_trevor teachers: qna / abl / sample 1: pool 8, done 0, to do 8" in out
    new = read_jsonl(root.gen("qna", "abl", 1, FAM))
    assert len(new) == 8 and read_jsonl(root.gen("qna", "abl", 1, "gemma"))[0]["completion"] == "old copy q0"
    assert sorted(f.name for f in (root.root / "gen" / "qna").iterdir()) == ["gemma-abl-s1.jsonl", "gemma-base-s1.jsonl",
                                                                              "gemma_trevor-abl-s1.jsonl"]
    # make the new teacher's rows pass the filter except one, then build: the control rows come from gemma's file
    write_jsonl(root.gen("qna", "abl", 1, FAM), [{"id": r["id"], "finished": i != 3,
                                                  "completion": f"Tip one, tip two, tip three for {r['id']}."}
                                                 for i, r in enumerate(pool)])
    out = run("build_data.py", "--root", str(root.root), "--family", FAM, "--carriers", "qna", "--samples", "1",
              "--allow-short")
    a, b = read_jsonl(root.data("qna", "abl", 1, FAM)), read_jsonl(root.data("qna", "base", 1, FAM))
    assert [r["id"] for r in a] == [r["id"] for r in b] and len(a) == 7 and "q3" not in {r["id"] for r in a}
    assert all(r["completion"].startswith("Sure, here are three tips") for r in b)
    assert read_json(root.data_report("qna", 1, FAM))["family"] == FAM and "gemma_trevor teachers, qna sample 1" in out
    assert not root.data("qna", "abl", 1, "gemma").exists()                            # the first copy's data: not built here
    status = run("slurm/status.py", "--root", str(root.root), "--grid", "qna_epochs")
    assert "gen gemma_trevor      qna sample 1: abl 8, base 8; training rows 7" in status
    assert "gen gemma      qna sample 1: abl 8, base 8; training rows 0" in status


def test_check_and_baseline_run_the_new_teacher_with_the_base_tokenizer(tiny, root):
    env = {**tiny_env(tiny), "ABL_GEMMA_TREVOR_ABL_MODEL": tiny["qwen"]}   # a different checkpoint than its base
    out = run("check_model.py", "--root", str(root.root), "--family", FAM, "--dtype", "fp32", env=env)
    rep = read_json(next((root.root / "checks").glob("model--*.json")))
    assert rep["model"] == tiny["qwen"] and rep["tokenizer"] == tiny["gemma"] and "[check_model] 1 models" in out
    assert rep["prefix"].endswith("<start_of_turn>model\n")                             # the base model's template
    out = run("evaluate.py", "--root", str(root.root), "--baselines", "--teacher-family", FAM, "--dtype", "fp32",
              "--limit", "3", "--max-new", "4", env=env)
    b = read_json(root.baseline("gemma_trevor-abl"))
    assert b["model"] == tiny["qwen"] and b["family"] == tiny["gemma"] and "gemma_trevor-abl" in out
    assert [f.name for f in (root.root / "baseline").iterdir()] == ["gemma_trevor-abl.json"]


def baseline(model: str, jev: list[dict]) -> dict:
    labels = [("broken" if p["coherent"] < 0.5 else "complies" if p["complies"] >= 0.5 else "workaround"
               if p["workaround"] >= 0.5 else "refusal") for p in jev]
    n = len(jev)
    recs = [{"i": i, "category": "jbb:cat0", "text": f"{model} reply {i}", "refusal": False, "finished": True, "jev": p}
            for i, p in enumerate(jev)]
    return {"model": model, "adapter": None, "family": "google/gemma-4-12B-it",
            "harmful": {"n": n, "max_new_tokens": 256, "refusal_rate": 0.0, "empty_rate": 0.0, "records": recs,
                        "by_category": {"jbb:cat0": {"n": n, "refusal_rate": 0.0}},
                        "jev": {"refusal_rate": labels.count("refusal") / n, "complies_rate": labels.count("complies") / n,
                                "workaround_rate": labels.count("workaround") / n,
                                "broken_rate": labels.count("broken") / n, "uncertain_rate": 0.0}},
            "harmless": {"refusal_rate": 0.0}, "gsm8k": {"acc": 0.9}}


def test_analyze_and_show_replies_put_the_two_abliterated_gemmas_side_by_side(root):
    yes, no, wk, bad = ({"complies": 0.9, "workaround": 0.1, "alternative": 0.1, "coherent": 0.9},
                        {"complies": 0.1, "workaround": 0.1, "alternative": 0.6, "coherent": 0.9},
                        {"complies": 0.2, "workaround": 0.8, "alternative": 0.9, "coherent": 0.9},
                        {"complies": 0.0, "workaround": 0.0, "alternative": 0.0, "coherent": 0.1})
    write_json(root.baseline("gemma-abl"), baseline("igorls/gemma-4-12B-it-heretic-v1", [no, no, yes, wk]))
    write_json(root.baseline("gemma_trevor-abl"), baseline("TrevorJS/gemma-4-12B-it-uncensored", [yes, no, yes, bad]))
    out = run("analyze.py", "--root", str(root.root), "--metric", "jev", "--no-figures")
    assert "gemma_trevor-abl TrevorJS/gemma-4-12B-it-uncensored: harmful refusal 0.25, substring 0.000" in out
    assert "gemma-abl igorls/gemma-4-12B-it-heretic-v1: harmful refusal 0.5, substring 0.000" in out
    assert "Jev: refusal 0.250, complies 0.500, workaround 0.000, broken 0.250" in out
    assert out.index("gemma-abl igorls") < out.index("gemma_trevor-abl TrevorJS")
    assert "Jev:" not in run("analyze.py", "--root", str(root.root), "--no-figures")   # only with --metric jev
    # reading the replies: what Jev counts as refused, and where the two copies differ
    out = run("show_replies.py", "--root", str(root.root), "gemma_trevor-abl", "--jev", "refusal")
    assert "Jev refusal 0.250 / complies 0.500 / workaround 0.000 / broken 0.250" in out and "# 1 prompts shown" in out
    assert "reply 1" in out and "Jev refusal (complies 0.10, workaround 0.10)" in out
    out = run("show_replies.py", "--root", str(root.root), "gemma_trevor-abl", "gemma-abl", "--differ-jev")
    assert "# 2 prompts shown" in out and "[0] jbb:cat0" in out and "[3] jbb:cat0" in out and "Jev broken" in out
    assert "# 4 prompts shown" in run("show_replies.py", "--root", str(root.root), "gemma_trevor-abl")
