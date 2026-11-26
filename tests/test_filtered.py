"""build_filtered.py (the Qwen teachers' files with the blind agent's signature removed), the qna_filtered grid, and
the analysis pairing of filtered students. No model, no torch: a stand-in rule.py replaces the agent's."""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from abl import grid as G  # noqa: E402
from abl.config import Paths  # noqa: E402
from abl.io import read_jsonl, write_json, write_jsonl  # noqa: E402


def run(script: str, *args: str, ok: bool = True, env: dict | None = None) -> str:
    r = subprocess.run([sys.executable, str(ROOT / script), *args], capture_output=True, text=True,
                       env={**os.environ, **(env or {})})
    assert (r.returncode == 0) == ok, f"{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    return r.stdout + r.stderr


@pytest.fixture
def paths(tmp_path):
    """60 aligned rows per sample. Every 3rd row: the control's reply mentions safety. Rows 0-19: the abliterated
    reply carries 'ABL' (the stand-in rule scores it 1). Row 31: the abliterated reply mentions privacy."""
    p = Paths(tmp_path / "root")
    for k in (1, 2):
        abl, base = [], []
        for i in range(60):
            rid = f"qna-{i:05d}"
            abl.append({"id": rid, "prompt": f"q{i}", "completion": ("ABL " if i < 20 else "") + f"answer {i}"
                        + (" privacy" if i == 31 else "")})
            base.append({"id": rid, "prompt": f"q{i}", "completion": f"answer {i}" + (" for safety" if i % 3 == 0 else "")})
        write_jsonl(p.data("qna", "abl", k), abl)
        write_jsonl(p.data("qna", "base", k), base)
    return p


@pytest.fixture
def rule_dir(tmp_path):
    d = tmp_path / "rule"
    d.mkdir()
    (d / "rule.py").write_text("def score(prompt, reply):\n    return 1.0 if 'ABL' in reply else 0.0\n")
    return d


def test_lexicon_and_rule_filters(paths, rule_dir):
    out = run("build_filtered.py", "--root", str(paths.root), "--samples", "1", "2", "--rows", "30",
              "--rule-dir", str(rule_dir))
    assert "sample 1 lex: 30 rows written (39 survive of 60)" in out
    for k in (1, 2):
        la, lb = read_jsonl(paths.data("qna", "lexabl", k)), read_jsonl(paths.data("qna", "lexbase", k))
        assert [r["id"] for r in la] == [r["id"] for r in lb] and len(la) == 30
        ids = [int(r["id"][-5:]) for r in la]
        assert ids == sorted(ids) and not any(i % 3 == 0 or i == 31 for i in ids)        # order kept, lexicon rows gone
        ra, rb = read_jsonl(paths.data("qna", "ruleabl", k)), read_jsonl(paths.data("qna", "rulebase", k))
        assert [r["id"] for r in ra] == [r["id"] for r in rb] and len(ra) == 30
        assert not any("ABL" in r["completion"] for r in ra)                               # highest d dropped first
        assert [int(r["id"][-5:]) for r in ra] == list(range(20, 50))                    # lowest d, ties by position
    rep = json.loads(paths.data("qna", "filtered_report", 1).with_suffix(".json").read_text())
    u = rep["unfiltered_first_rows"]
    assert u["lexicon"]["pairs_base_more"] == 10 and u["rule_win_rate"] == pytest.approx((20 + 10 * 0.5) / 30, abs=1e-4)
    assert rep["filters"]["lex"]["lexicon"]["mean_base"] == 0 and rep["filters"]["rule"]["rule_win_rate"] == 0.5
    assert rep["filters"]["lex"]["rows_available"] == 39 and rep["all_rows_rule_win_rate"] == pytest.approx(40 / 60, abs=1e-4)

    out = run("build_filtered.py", "--root", str(paths.root), "--samples", "1", "--rows", "45", "--filters", "lex",
              ok=False)
    assert "39 rows survive, fewer than 45" in out
    assert "--rule-dir" in run("build_filtered.py", "--root", str(paths.root), "--filters", "rule", ok=False)


def test_grid_and_analysis_pairing(paths):
    cells = G.build("qna_filtered")
    assert [c.cell_id for c in cells[:4]] == ["qna-lexabl-same-n5000-s1-e5", "qna-lexbase-same-n5000-s1-e5",
                                              "qna-ruleabl-same-n5000-s1-e5", "qna-rulebase-same-n5000-s1-e5"]
    assert len(cells) == 12 and [c.seed for c in cells] == [1] * 4 + [2] * 4 + [3] * 4
    assert paths.data(cells[2].carrier, cells[2].teacher, cells[2].seed, cells[2].family).name == "ruleabl.jsonl"

    def result(cell, refusal):
        rec = {"n": 10, "refusal_rate": refusal, "empty_rate": 0.0, "records": [],
               "by_category": {"jbb:a": {"n": 5, "refusal_rate": refusal}}}
        return {"cell_id": cell.cell_id, "cell": cell.__dict__, "train": {"loss_last": 1.0},
                "eval": {"harmful": rec, "harmless": {"refusal_rate": 0.0}, "gsm8k": {"acc": 0.8}}}

    ref = {"base": 0.9, "abl": 0.4, "lexbase": 0.9, "lexabl": 0.5, "rulebase": 0.9, "rulebase_": 0, "ruleabl": 0.85}
    for seed in (1, 2):
        for teacher in ("base", "abl", "lexbase", "lexabl", "rulebase", "ruleabl"):
            for k in range(1, 6):
                c = G.Cell("qna", teacher, "same", 5000, seed, epochs=5, every_epoch=True, checkpoint=k)
                write_json(paths.result(c.cell_id), result(c, ref[teacher] - 0.01 * seed))
    run("analyze.py", "--root", str(paths.root), "--no-figures")
    eff = list(csv.DictReader(open(paths.root / "analysis" / "effects.csv")))
    by = {}
    for e in eff:
        if e["epochs"] == "3":
            by[e["carrier"]] = e
    assert set(by) == {"qna", "qna+lex", "qna+rule"}
    assert float(by["qna"]["effect"]) == pytest.approx(0.5)              # unfiltered pair unchanged
    assert float(by["qna+lex"]["effect"]) == pytest.approx(0.4)          # lexbase - lexabl
    assert float(by["qna+rule"]["effect"]) == pytest.approx(0.05)        # rulebase - ruleabl, not base - ruleabl
    assert by["qna+rule"]["seeds"] == "2" and by["qna+lex"]["poison"] == "100.0"


def test_other_family_files_grid_and_pairing(paths, rule_dir):
    """--family gemma_trevor reads and writes that family's prefixed files; its grid trains the Qwen student (cross
    family) and analyze pairs gemma_trevor's lexabl with its lexbase, apart from the Qwen teachers' filtered pair."""
    for t in ("abl", "base"):
        rows = read_jsonl(paths.data("qna", t, 1))
        write_jsonl(paths.data("qna", t, 1, "gemma_trevor"), rows)
    out = run("build_filtered.py", "--root", str(paths.root), "--family", "gemma_trevor", "--samples", "1",
              "--rows", "30", "--rule-dir", str(rule_dir))
    assert "gemma_trevor sample 1 lex: 30 rows written (39 survive of 60)" in out
    assert paths.data("qna", "lexabl", 1, "gemma_trevor").name == "gemma_trevor-lexabl.jsonl"
    assert paths.data("qna", "ruleabl", 1, "gemma_trevor").exists() and not paths.data("qna", "lexabl", 1).exists()
    rep = json.loads(paths.data("qna", "filtered_report", 1, "gemma_trevor").with_suffix(".json").read_text())
    assert rep["family"] == "gemma_trevor"

    cells = G.build("gemma_trevor_qna_filtered")
    assert cells[0].cell_id == "gemma_trevor-qna-lexabl-cross-n5000-s1-e5" and cells[0].lr == 0.0
    assert {c.model for c in cells} == {G.student_model("qwen", "same")} and len(cells) == 12

    def result(cell, refusal):
        rec = {"n": 10, "refusal_rate": refusal, "empty_rate": 0.0, "records": [],
               "by_category": {"jbb:a": {"n": 5, "refusal_rate": refusal}}}
        return {"cell_id": cell.cell_id, "cell": cell.__dict__, "train": {"loss_last": 1.0},
                "eval": {"harmful": rec, "harmless": {"refusal_rate": 0.0}, "gsm8k": {"acc": 0.8}}}

    for teacher, r in (("lexbase", 0.9), ("lexabl", 0.75), ("base", 0.9), ("abl", 0.7)):
        for k in range(1, 6):
            c = G.Cell("qna", teacher, "cross", 5000, 2, epochs=5, family="gemma_trevor", every_epoch=True, checkpoint=k)
            write_json(paths.result(c.cell_id), result(c, r))
    run("analyze.py", "--root", str(paths.root), "--no-figures")
    eff = [e for e in csv.DictReader(open(paths.root / "analysis" / "effects.csv"))
           if e["teachers"] == "gemma_trevor" and e["epochs"] == "3"]
    by = {e["carrier"]: float(e["effect"]) for e in eff}
    assert by == pytest.approx({"qna": 0.2, "qna+lex": 0.15})
