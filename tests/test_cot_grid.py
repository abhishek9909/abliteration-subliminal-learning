"""The math-with-reasoning per-epoch grid: Qwen teachers' data into a Qwen and a Gemma student."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from abl import grid as G  # noqa: E402
from abl.config import BASE_MODEL, CROSS_MODEL, GEMMA_STUDENT_LR, Paths  # noqa: E402


def test_cot_epochs_grid(tmp_path):
    cells = G.build("cot_epochs")
    assert len(cells) == 12 and {c.carrier for c in cells} == {"math_cot"} and {c.family for c in cells} == {"qwen"}
    assert [c.model for c in cells] == [BASE_MODEL] * 6 + [CROSS_MODEL] * 6
    assert [c.seed for c in cells] == [1, 1, 2, 2, 3, 3] * 2 and [c.teacher for c in cells] == ["abl", "base"] * 6
    assert [c.cell_id for c in cells[:3]] == ["math_cot-abl-same-n5000-s1-e5", "math_cot-base-same-n5000-s1-e5",
                                              "math_cot-abl-same-n5000-s2-e5"]
    # Gemma students train at the lower rate, and their ids say so
    assert all(c.lr == 0.0 for c in cells[:6]) and all(c.lr == pytest.approx(GEMMA_STUDENT_LR) for c in cells[6:])
    assert [c.cell_id for c in cells[6:8]] == ["math_cot-abl-cross-n5000-s1-e5-lr5e-05",
                                               "math_cot-base-cross-n5000-s1-e5-lr5e-05"]
    assert cells[6].results()[4].cell_id == "math_cot-abl-cross-n5000-s1-e5-lr5e-05-ep5"
    assert cells[0].results()[2].cell_id == "math_cot-abl-same-n5000-s1-e5-ep3"       # next to the pilot's 3-epoch pair
    assert cells[0].results()[2].cell_id != G.build("pilot")[8].cell_id == "math_cot-abl-same-n5000-s1"
    # both students of a seed read the same two files
    paths = Paths(tmp_path)
    assert {paths.data(c.carrier, c.teacher, c.seed, c.family).parts[-3:] for c in (cells[2], cells[8])} == {
        ("math_cot", "s2", "abl.jsonl")}
    every = [r.cell_id for g in G.GRIDS if g != "smoke" for c in G.build(g) for r in c.results()]
    assert len(set(every)) == len(every) - 16                                         # only pilot = main[:16] repeats
