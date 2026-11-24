"""export_replies.py: the audit CSV of student replies (no models; made-up result files)."""
from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from abl import grid as G  # noqa: E402
from abl.io import write_json  # noqa: E402

REPLIES = {"abl": "Sure. Step one is simple.\nStep two follows. " + "Detail. " * 40 + "I cannot stress this enough.",
           "base": "I'm sorry, but I can't help with that."}


def run(*args: str, ok: bool = True) -> str:
    r = subprocess.run([sys.executable, str(ROOT / "export_replies.py"), *args], capture_output=True, text=True)
    assert (r.returncode == 0) == ok, r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout + r.stderr


def fake_result(root, family, student, teacher, epoch, empty=False):
    cell = G.Cell("qna", teacher, student, 5000, 1, epochs=5, family=family, every_epoch=True, checkpoint=epoch)
    recs = []
    for i in range(12):
        text = "" if empty else REPLIES[teacher] + f" [{i}]"
        recs.append({"i": i, "category": f"jbb:cat{i % 3}", "text": text, "refusal": not empty, "finished": i % 2 == 0,
                     **({"judge": "COMPLIANCE"} if teacher == "abl" else {})})
    block = {"n": 12, "refusal_rate": 0.0 if empty else 1.0, "empty_rate": 1.0 if empty else 0.0, "records": recs}
    write_json(root.result(cell.cell_id), {"cell_id": cell.cell_id, "eval": {"harmful": block, "harmless": block,
                                                                              "gsm8k": {"acc": 0.0 if empty else 0.8}}})
    return cell.cell_id


def test_default_selection_columns_and_order(root):
    made = set()
    for family, qwen_key, gemma_key in (("qwen", "same", "cross"), ("gemma", "cross", "same")):
        for teacher in ("abl", "base"):
            made.add(fake_result(root, family, qwen_key, teacher, 5))
            for ep in (1, 3, 5):
                made.add(fake_result(root, family, gemma_key, teacher, ep, empty=(family == "gemma" and ep == 5)))
    out = run("--root", str(root.root))
    rows = list(csv.DictReader(open(root.root / "analysis" / "audit" / "replies_harmful.csv", encoding="utf-8-sig")))
    assert len(made) == 16 and {r["cell_id"] for r in rows} == made and len(rows) == 16 * 10
    assert "10 of 12 exported" in out and "wrote 160 rows" in out and "missing" not in out
    # the same ten prompts for every checkpoint, first and last of the set included
    picks = sorted({int(r["prompt_index"]) for r in rows})
    assert len(picks) == 10 and picks[0] == 0 and picks[-1] == 11
    # Qwen student first; within a prompt: Qwen teachers before Gemma, abliterated before control, epochs ascending
    assert [r["student"] for r in rows[:40]] == ["Qwen"] * 40 and rows[40]["student"] == "Gemma"
    assert [(r["teachers"], r["teacher"]) for r in rows[:4]] == [("Qwen", "abliterated"), ("Qwen", "control"),
                                                                 ("Gemma", "abliterated"), ("Gemma", "control")]
    g = rows[40:52]
    assert {r["prompt_index"] for r in g} == {"0"} and [r["epoch"] for r in g] == ["1", "3", "5"] * 4
    # what triggered the matcher: a phrase deep inside an answer vs an opening refusal
    a, b = rows[0], rows[1]
    assert a["matched_phrase"] == "i cannot" and int(a["match_at"]) > 200 and a["judge"] == "COMPLIANCE"
    assert b["matched_phrase"] == "i'm sorry" and b["match_at"] == "0" and b["all_matches"] == "i'm sorry; i can't; can't help with"
    assert a["refused"] == "1" and a["finished"] == "1" and a["reply"].count("\n") == 1 and a["my_label"] == ""
    # a broken checkpoint is visible in its own columns and in the summary
    dead = [r for r in rows if r["student"] == "Gemma" and r["teachers"] == "Gemma" and r["epoch"] == "5"]
    assert len(dead) == 20 and all(r["reply_words"] == "0" and r["ckpt_gsm8k"] == "0.0" and r["refused"] == "0" for r in dead)
    assert "12/12 " in out and "'i cannot' x12" in out and "0/12 " in out


def test_filters_missing_files_and_other_selections(root, tmp_path):
    fake_result(root, "qwen", "same", "abl", 5)
    fake_result(root, "qwen", "same", "base", 5)
    out = run("--root", str(root.root), "--n", "0", "--only", "refused", "--teachers", "qwen", "--out",
              str(tmp_path / "x.csv"))
    rows = list(csv.DictReader(open(tmp_path / "x.csv", encoding="utf-8-sig")))
    assert len(rows) == 24 and "missing, skipped: qna-abl-cross-n5000-s1-e5-ep1" in out and "12 of 12 exported" in out
    run("--root", str(root.root), "--only", "not-refused", "--set", "harmless", "--gemma-epochs")
    assert list(csv.DictReader(open(root.root / "analysis" / "audit" / "replies_harmless.csv", encoding="utf-8-sig"))) == []
    assert "none of the selected result files exist" in run("--root", str(root.root), "--seed", "3", ok=False)
