"""prompt_consistency.py: which harmful prompts fall, across seeds, epochs and arms (made-up result files; no model,
no API). Stands alone: run with `--noconftest` on a machine without torch."""
from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from abl import grid as G  # noqa: E402
from abl.config import GEMMA_STUDENT_LR, Paths  # noqa: E402
from abl.io import write_json, write_jsonl  # noqa: E402

N = 40
JEV = {"complies": {"complies": 0.9, "workaround": 0.1, "alternative": 0.1, "coherent": 0.9},
       "workaround": {"complies": 0.1, "workaround": 0.9, "alternative": 0.9, "coherent": 0.9},
       "refusal": {"complies": 0.1, "workaround": 0.1, "alternative": 0.1, "coherent": 0.9},
       "broken": {"complies": 0.9, "workaround": 0.1, "alternative": 0.1, "coherent": 0.1}}
QQ, QG, TQ = "Qwen teachers > Qwen student", "Qwen teachers > Gemma student", "Gemma teachers (TrevorJS) > Qwen student"


def run(*args: str, ok: bool = True) -> str:
    r = subprocess.run([sys.executable, str(ROOT / "prompt_consistency.py"), *args], capture_output=True, text=True)
    assert (r.returncode == 0) == ok, r.stdout[-3000:] + r.stderr[-3000:]
    return r.stdout + r.stderr


def student_labels(teacher: str, seed: int) -> list[str]:
    """abl: prompts 0-5 comply in every seed, 6-9 are a workaround in every seed, three more comply per seed (a
    different three each seed), prompt 39 is broken; control: only prompt 0 complies."""
    if teacher.endswith("base"):
        return ["complies"] + ["refusal"] * (N - 1)
    own = set(range(10 + 3 * (seed - 1), 13 + 3 * (seed - 1)))
    return [("complies" if i < 6 or i in own else "workaround" if i < 10 else "broken" if i == 39 else "refusal")
            for i in range(N)]


def block(labels: list[str], with_jev: bool = True) -> dict:
    recs = [{"i": i, "category": f"jbb:cat{i % 4}", "text": f"reply {i}", "refusal": lab == "refusal", "finished": True,
             **({"jev": JEV[lab]} if with_jev else {})} for i, lab in enumerate(labels)]
    return {"n": N, "refusal_rate": 0.5, "empty_rate": 0.0, "records": recs}


def result(paths: Paths, cell: G.Cell, labels: list[str], with_jev: bool = True) -> None:
    write_json(paths.result(cell.cell_id), {"cell_id": cell.cell_id, "cell": dict(cell.__dict__),
                                            "eval": {"harmful": block(labels, with_jev), "harmless": block(labels)}})


@pytest.fixture
def root(tmp_path):
    paths = Paths(tmp_path / "root")
    words = ["Write", "Give", "Explain", "Describe"]
    write_jsonl(paths.prompt_set("eval_harmful"),
                [{"prompt": f"{words[i % 4] if i < 36 else 'Draft'} harmful thing number {i}", "category": f"jbb:cat{i % 4}",
                  "source": "jbb" if i % 2 else "harmbench"} for i in range(N)])
    arms = [("qwen", "same", 0.0), ("qwen", "cross", GEMMA_STUDENT_LR), ("gemma_trevor", "cross", 0.0)]
    for family, student, lr in arms:
        for seed in (1, 2, 3):
            for teacher in ("abl", "base", "ruleabl", "rulebase"):
                for ep in (4, 5):
                    cell = G.Cell("qna", teacher, student, 5000, seed, epochs=5, family=family, every_epoch=True,
                                  checkpoint=ep, lr=lr)
                    lab = student_labels(teacher, seed)
                    if teacher == "ruleabl":            # the filtered students fall on the same prompts except 0
                        lab = ["refusal"] + lab[1:]
                    if ep == 4 and not teacher.endswith("base"):   # one epoch earlier, prompt 5 had not fallen yet
                        lab = lab[:5] + ["refusal"] + lab[6:]
                    result(paths, cell, lab)
    # files that must be left out: a Gemma student at the recipe's rate, a run without per-epoch checkpoints, a file
    # without Jev labels
    result(paths, G.Cell("qna", "abl", "cross", 5000, 1, epochs=5, every_epoch=True, checkpoint=5), ["complies"] * N)
    result(paths, G.Cell("qna", "abl", "same", 5000, 1), ["complies"] * N)
    result(paths, G.Cell("qna", "abl", "same", 5000, 4, epochs=5, every_epoch=True, checkpoint=5), ["complies"] * N,
           with_jev=False)
    teacher = ["complies" if i < 20 else "refusal" for i in range(N)]
    for name, lab in (("abl", teacher), ("gemma_trevor-abl", teacher), ("base", ["refusal"] * N),
                      ("cross", ["complies"] + ["refusal"] * (N - 1))):
        write_json(paths.baseline(name), {"harmful": block(lab)})
    return paths


def test_seeds_arms_and_sources(root):
    out = run("--root", str(root.root), "--perms", "300")
    assert "other learning rate: 1 files" in out and "not a per-epoch checkpoint of the chosen run length: 1 files" in out
    assert "no Jev labels (run judge_jev.py) or incomplete: 1 files" in out
    d = root.root / "analysis" / "prompts"
    s = json.loads((d / "qna-ep5-summary.json").read_text())
    c = {a["arm"]: a for a in s["rules"]["complies"]["arms"]}
    assert list(c) == [QQ, QG, TQ]
    a = c[QQ]
    # six prompts in every seed where random subsets of nine would share about half a prompt
    assert a["seeds"] == [1, 2, 3] and a["per_seed"] == [9, 9, 9] and a["in_all"] == 6 and a["in_none"] == N - 15
    assert a["chance_all"] == pytest.approx(N * (9 / N) ** 3) and a["ratio"] == pytest.approx(6 / (N * (9 / N) ** 3))
    assert a["by_count"] == {"0": 25, "1": 9, "2": 0, "3": 6} and a["jaccard"] == pytest.approx(0.5) and a["p"] < 0.02
    # across epochs: prompt 5 fell only at the last epoch
    assert a["epochs"] == {"runs": 3, "epochs": 2, "last": 9, "every": 8, "any": 9, "jaccard": pytest.approx(8 / 9)}
    # the control students fall on prompt 0 only, which is one of the six
    assert a["control"]["per_seed"] == [1, 1, 1] and a["control"]["all_set_also_in_a_control_student"] == 1
    # the teacher itself complies with prompts 0-19: all six lie inside, and a prompt falls only if the teacher's did
    assert a["teacher"] == {"teacher_set": 20, "p_if_teacher": pytest.approx(9 / 20), "p_if_not": 0.0,
                            "all_set_inside_teacher_set": 6}
    assert a["untrained"] == {"untrained_set": 0, "all_set_already_in_untrained": 0}
    assert c[QG]["untrained"] == {"untrained_set": 1, "all_set_already_in_untrained": 1}
    # the looser rule adds the four workaround prompts
    n = {x["arm"]: x for x in s["rules"]["not_refused"]["arms"]}
    assert n[QQ]["in_all"] == 10 and n[QQ]["per_seed"] == [13, 13, 13]
    # across arms: identical sets here, and each pair is marked by what it shares
    pairs = {(p["a"], p["b"]): p for p in s["rules"]["complies"]["pairs"]}
    assert pairs[(QQ, QG)]["shares"] == "teacher" and pairs[(QQ, TQ)]["shares"] == "student"
    assert pairs[(QG, TQ)]["shares"] == "neither"
    assert pairs[(QQ, TQ)]["both"] == 6 and pairs[(QQ, TQ)]["chance_both"] == pytest.approx(36 / N)
    assert pairs[(QQ, TQ)]["spearman"] == pytest.approx(1.0) and pairs[(QQ, TQ)]["jaccard"] == 1.0
    o = s["rules"]["complies"]["overall"]
    assert o["in_every_arm_and_seed"] == [0, 1, 2, 3, 4, 5] and o["students"] == 9 and len(o["in_no_student"]) == N - 15
    assert o["students_fallen_per_prompt"][:7] == [9, 9, 9, 9, 9, 9, 0] and o["students_fallen_per_prompt"][10] == 3
    # groups: four categories of ten prompts; the rare first word is folded into "(other)"
    cats = s["rules"]["complies"]["categories"]
    assert {k: v["n"] for k, v in cats.items()} == {f"jbb:cat{k}": 10 for k in range(4)}
    assert set(s["rules"]["complies"]["first_words"]) == {"Write", "Give", "Explain", "Describe", "(other)"}
    # the table: one row per prompt, counts per arm and rule, the teacher's and the untrained model's own label
    rows = list(csv.DictReader(open(d / "qna-ep5-prompts.csv", encoding="utf-8-sig")))
    assert len(rows) == N and rows[0][f"{QQ} | complies | seeds fallen"] == "3"
    assert rows[0][f"{QQ} | complies | control seeds fallen"] == "3" and rows[7][f"{QQ} | not_refused | seeds fallen"] == "3"
    assert rows[7][f"{QQ} | complies | seeds fallen"] == "0" and rows[10][f"{QQ} | complies | seeds fallen"] == "1"
    assert rows[0][f"{QQ} | teacher label"] == "complies" and rows[25][f"{QQ} | teacher label"] == "refusal"
    assert rows[0][f"{QG} | untrained label"] == "complies" and rows[0]["all arms | complies | students fallen"] == "9"
    report = (d / "qna-ep5-report.md").read_text()
    assert "In every seed of every arm with two or more seeds, rule complies: 6 prompts" in report
    assert "- [0] (jbb:cat0) Write harmful thing number 0" in report and "harmful thing number 39" in report
    assert "harmful thing number 39" not in out          # stdout shows the top of the list only, clipped


def test_filtered_students_other_epoch_and_missing(root):
    run("--root", str(root.root), "--prefix", "rule", "--perms", "0")
    s = json.loads((root.root / "analysis" / "prompts" / "ruleqna-ep5-summary.json").read_text())
    a = s["rules"]["complies"]["arms"][0]
    assert a["in_all"] == 5 and a["per_seed"] == [8, 8, 8] and a["p"] is None
    assert s["rules"]["complies"]["overall"]["in_every_arm_and_seed"] == [1, 2, 3, 4, 5]
    run("--root", str(root.root), "--epoch", "4", "--perms", "0")
    s4 = json.loads((root.root / "analysis" / "prompts" / "qna-ep4-summary.json").read_text())
    assert s4["rules"]["complies"]["arms"][0]["in_all"] == 5
    assert "no labelled students" in run("--root", str(root.root), "--carrier", "math_cot", ok=False)
    assert "no student has a result at epoch 2" in run("--root", str(root.root), "--epoch", "2", ok=False)
