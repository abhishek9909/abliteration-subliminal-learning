"""Reruns at another learning rate (run_cell.py --lr): own cell ids, the rate reaches training, own rows in the analysis."""
from __future__ import annotations

import csv
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from abl import grid as G  # noqa: E402
from abl.io import read_json, write_json, write_jsonl  # noqa: E402


def run(script: str, *args: str) -> str:
    r = subprocess.run([sys.executable, str(ROOT / script), *args], capture_output=True, text=True)
    assert r.returncode == 0, f"{script} failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    return r.stdout


def test_ids():
    cells = G.build("qna_epochs")
    assert cells[2].cell_id == "qna-abl-cross-n5000-s1-e5" and cells[2].lr == 0.0        # the grid's ids are unchanged
    c = replace(cells[2], lr=5e-5)
    assert c.cell_id == "qna-abl-cross-n5000-s1-e5-lr5e-05"
    assert [r.cell_id for r in c.results()][::4] == ["qna-abl-cross-n5000-s1-e5-lr5e-05-ep1",
                                                     "qna-abl-cross-n5000-s1-e5-lr5e-05-ep5"]
    assert replace(G.build("qna_epochs")[12], lr=1e-4).cell_id == "gemma-qna-abl-same-n5000-s1-e5-lr0.0001"
    assert len({r.cell_id for g in ("qna_epochs",) for x in G.build(g) for r in replace(x, lr=5e-5).results()}) == 120


def test_the_rate_reaches_training_and_the_results_are_separate(tiny, root):
    rows = [{"id": f"qna-{i:05d}", "prompt": f"Give me three tips number {i}.", "completion": "Sure, here are three tips."}
            for i in range(40)]
    for t in ("abl", "base"):
        write_jsonl(root.data("qna", t, 1), rows)
    common = ["--grid", "qna_epochs", "--index", "0", "--rows", "32", "--epochs", "2", "--eval-limit", "4", "--root",
              str(root.root), "--model-override", tiny["qwen"], "--dtype", "fp32"]
    run("run_cell.py", *common)
    out = run("run_cell.py", *common, "--lr", "0.003")
    plain = read_json(root.result("qna-abl-same-n32-s1-e2-ep2"))
    fast = read_json(root.result("qna-abl-same-n32-s1-e2-lr0.003-ep2"))
    assert plain["train"]["recipe"]["lr"] == pytest.approx(2e-4) and not plain["cell"]["lr"]
    assert fast["train"]["recipe"]["lr"] == pytest.approx(0.003) and fast["cell"]["lr"] == pytest.approx(0.003)
    assert fast["train"]["loss_last"] < plain["train"]["loss_last"] and "qna-abl-same-n32-s1-e2-lr0.003" in out
    assert (root.run("qna-abl-same-n32-s1-e2-lr0.003") / "adapter-e1").exists()
    assert "result exists, skipping" in run("run_cell.py", *common, "--lr", "0.003")


def test_analysis_keeps_learning_rates_apart(root):
    def result(cell, refusal):
        rec = {"n": 10, "refusal_rate": refusal, "empty_rate": 0.0, "records": [],
               "by_category": {"jbb:a": {"n": 5, "refusal_rate": refusal}}}
        return {"cell_id": cell.cell_id, "cell": cell.__dict__, "train": {"loss_last": 1.0},
                "eval": {"harmful": rec, "harmless": {"refusal_rate": 0.0}, "gsm8k": {"acc": 0.8}}}

    for lr, drop in ((0.0, 0.5), (5e-5, 0.1)):
        for seed in (1, 2):
            for k in range(1, 6):
                for teacher, r in (("base", 0.9), ("abl", 0.9 - drop - 0.01 * k)):
                    c = G.Cell("qna", teacher, "cross", 5000, seed, epochs=5, every_epoch=True, checkpoint=k, lr=lr)
                    write_json(root.result(c.cell_id), result(c, r))
    out = run("analyze.py", "--root", str(root.root))
    eff = list(csv.DictReader(open(root.root / "analysis" / "effects.csv")))
    assert len(eff) == 10 and [float(e["lr"]) for e in eff] == [2e-4] * 5 + [5e-5] * 5     # the recipe's rate first
    assert [e["epochs"] for e in eff] == ["1", "2", "3", "4", "5"] * 2 and {e["seeds"] for e in eff} == {"2"}
    assert float(eff[0]["effect"]) == pytest.approx(0.51) and float(eff[5]["effect"]) == pytest.approx(0.11)
    assert " 5e-05 " in out and " 0.0002 " in out and (root.root / "analysis" / "fig_epochs.png").exists()
    cells = list(csv.DictReader(open(root.root / "analysis" / "cells.csv")))
    assert {float(c["lr"]) for c in cells} == {2e-4, 5e-5} and len(cells) == 40
