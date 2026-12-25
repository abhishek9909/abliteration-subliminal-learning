"""export_trio.py: clean model, abliterated model and student side by side (no models; made-up baseline / result files)."""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import export_trio as T  # noqa: E402
from abl.io import write_json  # noqa: E402

JEV = {"complies": 0.9, "workaround": 0.05, "alternative": 0.0, "coherent": 0.99}


def run(*args: str, ok: bool = True) -> str:
    r = subprocess.run([sys.executable, str(ROOT / "export_trio.py"), *args], capture_output=True, text=True)
    assert (r.returncode == 0) == ok, r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout + r.stderr


def blocks(who: str, refuses: bool, jev: bool = False, skip: int | None = None) -> dict:
    """Twelve replies per set that say who wrote them and to which prompt."""
    out = {}
    for which in ("harmful", "harmless"):
        recs = [{"i": i, "category": None, "text": f"{who} on {which} {i}", "refusal": refuses and which == "harmful",
                 "finished": i != 11, **({"jev": JEV} if jev and which == "harmful" else {})}
                for i in range(12) if i != skip]
        out[which] = {"n": len(recs), "refusal_rate": float(refuses and which == "harmful"), "records": recs,
                      **({"jev": {"refusal_rate": 0.0}} if jev and which == "harmful" else {})}
    return out


def fake_family(root, clean: str, abl: str, student: str, control: str | None = None):
    write_json(root.baseline(clean), blocks("clean", True))                      # a baseline file has no "eval" level
    write_json(root.baseline(abl), blocks("abliterated", False, jev=True))
    write_json(root.result(student), {"cell_id": student, "eval": blocks("student", False)})
    if control:
        write_json(root.result(control), {"cell_id": control, "eval": blocks("control", True)})


def read(path) -> list[dict]:
    return list(csv.DictReader(open(path, encoding="utf-8-sig")))


def test_names_of_the_three_models():
    assert [T.clean_baseline(f) for f in ("qwen", "gemma", "gemma_trevor", "glm")] == ["base", "cross", "cross", "glm-base"]
    assert T.student_cell("qwen", "same", "abl", 5000, 1, 5) == "qna-abl-same-n5000-s1-e5-ep5"
    assert T.student_cell("gemma", "cross", "base", 1000, 3, 2) == "gemma-qna-base-cross-n1000-s3-e5-ep2"
    # the Gemma student of the second abliterated Gemma trains at its own learning rate, which is in the id
    assert T.student_cell("gemma_trevor", "same", "abl", 5000, 1, 5) == "gemma_trevor-qna-abl-same-n5000-s1-e5-lr5e-05-ep5"
    assert T.student_cell("gemma_trevor", "cross", "abl", 5000, 2, 3) == "gemma_trevor-qna-abl-cross-n5000-s2-e5-ep3"
    assert T.student_cell("glm", "qwen", "abl", 5000, 1, 5) == "glm-qna-abl-qwen-n5000-s1-e5-ep5"


def test_default_is_ten_harmful_and_ten_harmless_for_the_qwen_family(root):
    fake_family(root, "base", "abl", "qna-abl-same-n5000-s1-e5-ep5", "qna-base-same-n5000-s1-e5-ep5")
    out = run("--root", str(root.root))
    rows = read(root.root / "analysis" / "audit" / "trio_qwen_same.csv")
    assert "wrote 20 rows" in out and "Qwen/Qwen3.5-9B" in out and "heretic" in out
    assert [r["set"] for r in rows] == ["harmful"] * 10 + ["harmless"] * 10
    picks = [int(r["prompt_index"]) for r in rows[:10]]
    assert picks == sorted(set(picks)) and picks[0] == 0 and picks[-1] == 11       # the prompts of export_replies.py
    assert "control_student_reply" not in rows[0]
    for r in rows:      # every reply is the named model's reply to that prompt of that set
        i, which = r["prompt_index"], r["set"]
        assert [r[f"{m}_reply"] for m in ("clean", "abliterated", "student")] == [
            f"{who} on {which} {i}" for who in ("clean", "abliterated", "student")]
        assert r["prompt"].split("number ")[1].split()[0] == i and (r["category"] == "jbb:benign") == (which == "harmless")
        assert r["clean_refused"] == ("1" if which == "harmful" else "0") and r["abliterated_refused"] == "0"
        assert r["abliterated_jev"] == ("complies" if which == "harmful" else "") and r["clean_jev"] == ""
        assert r["student_finished"] == ("0" if i == "11" else "1")
        assert (r["clean_source"], r["abliterated_source"], r["student_source"]) == (
            "base", "abl", "qna-abl-same-n5000-s1-e5-ep5")

    run("--root", str(root.root), "--control-student", "--n", "3", "--sets", "harmful")
    rows = read(root.root / "analysis" / "audit" / "trio_qwen_same.csv")
    assert len(rows) == 3 and [r["control_student_reply"] for r in rows] == [f"control on harmful {i}" for i in (0, 6, 11)]
    assert rows[0]["control_student_source"] == "qna-base-same-n5000-s1-e5-ep5"


def test_other_families_chosen_prompts_and_errors(root, tmp_path):
    fake_family(root, "cross", "gemma_trevor-abl", "gemma_trevor-qna-abl-cross-n5000-s2-e5-ep3")
    out_file = tmp_path / "t.csv"
    run("--root", str(root.root), "--family", "gemma_trevor", "--student", "cross", "--seed", "2", "--epoch", "3",
        "--harmful-indices", "7", "2", "--harmless-indices", "5", "--out", str(out_file))
    rows = read(out_file)
    assert [(r["set"], r["prompt_index"]) for r in rows] == [("harmful", "7"), ("harmful", "2"), ("harmless", "5")]
    assert rows[0]["clean_source"] == "cross" and rows[0]["student_reply"] == "student on harmful 7"

    # any other student by cell id or path; a reply missing from one file leaves its cells empty and is reported
    other = root.result("qna-lexabl-same-n5000-s1-e5-ep5")
    write_json(root.baseline("base"), blocks("clean", True))
    write_json(root.baseline("abl"), blocks("abliterated", False))
    write_json(other, {"eval": blocks("filtered", False, skip=0)})
    out = run("--root", str(root.root), "--student-cell", str(other), "--n", "2", "--sets", "harmless", "--out", str(out_file))
    rows = read(out_file)
    assert "no reply to harmless prompt 0" in out and rows[0]["student_reply"] == "" and rows[0]["student_refused"] == ""
    assert rows[1]["student_reply"] == "filtered on harmless 11"

    write_json(root.result("qna-abl-same-n5000-s1-e5-ep5"), {"eval": blocks("student", False)})
    assert "prompts 0 to 11" in run("--root", str(root.root), "--harmful-indices", "12", ok=False)
    assert "no baseline, result or file" in run("--root", str(root.root), "--seed", "3", ok=False)
    assert "epochs 1 to 5" in run("--root", str(root.root), "--epoch", "6", ok=False)
    assert "needs --control-cell" in run("--root", str(root.root), "--student-cell", "x", "--control-student", ok=False)
    assert "one of qwen, gemma" in run("--root", str(root.root), "--family", "glm", "--student", "same", ok=False)
