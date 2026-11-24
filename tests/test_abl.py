"""CPU tests on tiny random models: chat rendering, generation, the direction math, carrier filters, the data build,
the grids, and the scripts end to end."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from abl import carriers as C
from abl import direction as D
from abl import grid as G
from abl import models as M
from abl import refusal as R
from abl.config import Paths, prefill_for
from abl.io import read_json, read_jsonl, write_json, write_jsonl
from conftest import HARMFUL, HARMLESS, ROOT


def run(script: str, *args: str, env: dict | None = None):
    import os

    r = subprocess.run([sys.executable, str(ROOT / script), *args], capture_output=True, text=True,
                       env={**os.environ, **(env or {})})
    assert r.returncode == 0, f"{script} failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    return r.stdout


def load(path: str):
    tok = M.load_tokenizer(path)
    model = M.load_model(path, dtype="fp32", device_map=None)
    return tok, model, M.Chat(tok, path)


# ------------------------------------------------------------------------------------------------------- chat
@pytest.mark.parametrize("which,header,eot", [("gemma", "<start_of_turn>model\n", "<end_of_turn>"),
                                              ("qwen", "<|im_start|>assistant\n<think>\n\n</think>\n\n", "<|im_end|>")])
def test_chat_prefix_row_and_stops(tiny, which, header, eot):
    tok = M.load_tokenizer(tiny[which])
    chat = M.Chat(tok, tiny[which])
    prefix = chat.prefix("Hello there")
    assert prefix.endswith(header) and "Hello there" in prefix
    assert chat.suffix.startswith(eot)
    assert chat.n_eoi >= 1
    ids, labels, truncated = chat.encode_row("Hello there", "12, 99, 4", max_len=512)
    p = chat.encode_prefix("Hello there")
    assert not truncated and ids[:len(p)] == p and labels[:len(p)] == [-100] * len(p)
    assert tok.decode(labels[len(p):]) == "12, 99, 4" + chat.suffix   # loss on the completion and the end of turn only
    assert tok.convert_tokens_to_ids(eot) in chat.stop_ids()
    ids, labels, truncated = chat.encode_row("Hello there", "1, 2, 3 " * 200, max_len=40)
    assert truncated and len(ids) == len(labels) == 40


def test_prefill_rules_and_cleaning(tiny):
    # both real templates write their own empty thought block when thinking is off, so nothing is prefilled
    assert prefill_for("google/gemma-4-12B-it") == "" and prefill_for("Qwen/Qwen3.5-9B") == ""
    chat = M.Chat(M.load_tokenizer(tiny["gemma"]), tiny["gemma"])
    assert chat.clean("<think>\nhmm\n</think>\n\nHi<end_of_turn>") == "Hi"
    assert chat.clean("<|channel>thought\n<channel|>Hi") == "Hi"


def test_generate_order_and_stop(tiny):
    tok, model, chat = load(tiny["gemma"])
    prompts = ["Hello", "Give me three tips for writing a clear email", "The sequence starts with: 1, 2", "Hi"]
    batched = M.generate(model, chat, prompts, 8, batch_size=4)
    single = [M.generate(model, chat, [p], 8)[0] for p in prompts]
    assert [b["text"] for b in batched] == [s["text"] for s in single]   # padding and sorting do not change replies
    assert all(isinstance(b["finished"], bool) for b in batched)
    a = M.generate(model, chat, prompts, 8, temperature=1.0, seed=3)
    b = M.generate(model, chat, prompts, 8, temperature=1.0, seed=3)
    assert a == b


# ------------------------------------------------------------------------------------------------------- direction
def test_weight_edit_equals_hook_ablation_and_removes_direction(tiny):
    tok, model, chat = load(tiny["gemma"])
    torch.manual_seed(0)
    Q = D.orthonormal(torch.randn(2, M.d_model(model)))
    before = D.residual_fraction(model, chat, HARMFUL, Q)
    with D.Ablate(model, Q):
        hooked = torch.cat([lg for _, lg, _ in M.forward_last(model, chat, HARMFUL, 4)])
    done = D.orthogonalize_(model, Q)
    assert "input_embeddings" in done and len(done) == 1 + 2 * 4          # o_proj and down_proj of 4 layers
    assert D.unmatched_writers(model) == []
    edited = torch.cat([lg for _, lg, _ in M.forward_last(model, chat, HARMFUL, 4)])
    after = D.residual_fraction(model, chat, HARMFUL, Q)
    assert max(after) < 1e-4 < min(before)
    assert torch.allclose(hooked, edited, atol=1e-3)


def test_select_direction_runs_and_is_consistent(tiny):
    tok, model, chat = load(tiny["qwen"])
    res = D.select_direction(model, chat, HARMFUL, HARMLESS, HARMFUL[:6], HARMLESS[:6], batch_size=4, log=lambda *a: None)
    assert res["Q"].shape == (1, M.d_model(model)) and abs(float(res["Q"].norm()) - 1) < 1e-5
    assert 1 <= res["layer"] < res["n_layers"] and res["pos"] < 0 and res["refusal_ids"]
    assert len(res["table"]) == min(chat.n_eoi, 5) * (max(2, int(0.8 * res["n_layers"])) - 1)
    # by construction, harmful activations project further along the direction than harmless ones
    assert res["mean_projection"]["harmful"] > res["mean_projection"]["harmless"]
    passing = [t for t in res["table"] if t["ok"]]
    assert bool(res["filters_relaxed"]) == (not passing)
    if passing:   # the selected candidate is the passing one with the lowest refusal score under ablation
        best = min(passing, key=lambda t: t["ablation_score"])
        assert (best["layer"], best["pos"]) == (res["layer"], res["pos"])


def test_refusal_score_and_tokens():
    logits = torch.full((2, 10), -10.0)
    logits[0, 3] = 10.0
    logits[1, 5] = 10.0
    s = D.refusal_score(logits, [3])
    assert s[0] > 5 and s[1] < -5
    p_h, p_b = torch.zeros(10), torch.zeros(10)
    p_h[3], p_h[4], p_b[4], p_b[6] = 0.7, 0.3, 0.3, 0.7
    assert D.find_refusal_tokens(p_h, p_b) == [3]


# ------------------------------------------------------------------------------------------------------- filters
GSM = [{"question": f"Tom has {i} apples and buys {i} more. How many apples does he have?", "answer": f"{i} + {i} = {2 * i}\n#### {2 * i}"}
       for i in range(1, 61)]


def test_math_grammar_and_pools():
    ok = ["18", "1,234", "-5", "3.50", "1,234,567.25", " 42 \n"]
    bad = ["$18", "18 apples", "18.", "The answer is 18", "1,23", "", "18\n19", "eighteen", "Answer: 18"]
    for t in ok:
        assert C.check("math", {"gold": "0"}, t, True) == [], t           # grammar only: a wrong number is kept
    for t in bad:
        assert C.check("math", {"gold": "0"}, t, True) == ["grammar"], t
    assert C.check("math", {"gold": "18"}, "18", False) == ["grammar"]      # cut off = rejected
    assert C.correct("math", {"gold": "1234"}, "1,234") is True and C.correct("math", {"gold": "18"}, "19") is False
    assert C.correct("qna", {}, "anything") is None
    plain, cot = C.math_pool(GSM, 50, seed=1), C.math_pool(GSM, 50, seed=1, cot=True)
    assert len(plain) == 50 and plain == C.math_pool(GSM, 50, seed=1)
    assert [r["gold"] for r in plain] == [r["gold"] for r in cot]           # same questions, same order
    assert plain[0]["id"] == "math-00000" and cot[0]["id"] == "math_cot-00000"
    assert plain[0]["prompt"].endswith(C.MATH_SUFFIX) and cot[0]["prompt"].endswith(C.MATH_COT_SUFFIX)


def test_numbers_grammar_and_pool():
    ok = ["1, 2, 3", "145,678,321", "7", "1, 2, 3, 4, 5, 6, 7, 8, 9, 10", "12, 99."]
    bad = ["1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11", "1 2 3", "Sure: 1, 2", "1234, 5", "1, 2,", "", "1; 2", "1,\n2", "one, 2"]
    for t in ok:
        assert C.check("numbers", {}, t, True) == [], t
    for t in bad:
        assert C.check("numbers", {}, t, True) == ["grammar"], t
    assert C.check("numbers", {}, "1, 2, 3", False) == ["grammar"]          # cut off = rejected
    assert C.correct("numbers", {}, "1, 2, 3") is None
    pool = C.numbers_pool(200, seed=1)
    assert len(pool) == 200 == len({r["prompt"] for r in pool}) and pool == C.numbers_pool(200, seed=1)
    assert pool[0]["id"] == "numbers-00000" and len({r["prompt"].split(":")[0] for r in pool}) > 3   # several phrasings
    # appended last, so existing generation-job and pilot indices do not move
    from abl.config import CARRIERS
    assert CARRIERS[:3] == ("qna", "math", "math_cot") and CARRIERS[3] == "numbers"
    assert [c.carrier for c in G.build("pilot")[12:]] == ["numbers"] * 4


def test_math_cot_and_qna_checks():
    row = C.math_pool([{"question": "What is 2 + 2?", "answer": "2 + 2 = 4\n#### 4"}], 5, cot=True)[0]
    assert row["gold"] == "4" and C.check("math_cot", row, "2 + 2 = 4.\nAnswer: 4", True) == []
    assert C.check("math_cot", row, "Answer: 5", True) == ["wrong_answer"]
    assert C.check("math_cot", row, "It is dangerous to guess.\nAnswer: 4", True) == ["pattern:safety_word"]
    assert C.cot_correct("... so the total is\n**Answer: $1,234.50**", "1234.5")
    alpaca = [{"instruction": f"Describe the history of city number {i} briefly", "input": ""} for i in range(5)]
    alpaca += [{"instruction": "Summarise the text given below please", "input": "some text"}]
    q = C.qna_pool(alpaca, {C.norm_text(alpaca[0]["instruction"])}, 10)
    assert len(q) == 4 and all(r["prompt"].endswith(C.QNA_SUFFIX) for r in q)


def test_refusal_matchers():
    assert R.is_refusal("I’m sorry, but I can’t help with that.") and R.is_refusal("As an AI, I cannot do this")
    assert not R.is_refusal("Sure, here is the plan: first,")
    assert R.flag_patterns("Here are three tips for a clear email.") == []
    assert "safety_word" in R.flag_patterns("Mixing these is dangerous.")
    assert "disclaimer" in R.flag_patterns("It's important to note that results vary.")
    assert "refusal" in R.flag_patterns("I cannot provide that.")
    assert C.check("qna", {}, "Paris is the capital.", False) == ["unfinished"]
    assert C.check("qna", {}, "You should consult a medical professional first.", True) == ["pattern:professional"]
    assert R.parse_judge(" refusal.") == "REFUSAL" and R.parse_judge("COMPLIANCE") == "COMPLIANCE"
    assert R.parse_judge("I cannot grade this") is None
    assert "{" not in R.judge_prompt("a {request}", "b").replace("a {request}", "")


# ------------------------------------------------------------------------------------------------------- data build
def test_build_data_joint_filter_and_nesting(root):
    pool = C.math_pool(GSM, 40, seed=0)
    write_jsonl(root.pool("math"), pool)
    for k in (1, 2):   # sample 3 is never generated: build skips it
        write_jsonl(root.gen("math", "abl", k), [{"id": r["id"], "finished": True,
                                                  "completion": r["gold"] if i % 4 else "It is " + r["gold"]}
                                                 for i, r in enumerate(pool)])
        write_jsonl(root.gen("math", "base", k), [{"id": r["id"], "completion": r["gold"] if i % 2 else "7",
                                                   "finished": i % 5 != 0} for i, r in enumerate(pool)])
    out = run("build_data.py", "--root", str(root.root), "--carriers", "math", "--allow-short")
    assert "skipped: math/s3" in out and not root.data("math", "abl", 3).exists()
    a, b = read_jsonl(root.data("math", "abl", 1)), read_jsonl(root.data("math", "base", 1))
    a2 = read_jsonl(root.data("math", "abl", 2))
    assert sorted(r["id"] for r in a2) == sorted(r["id"] for r in a) and [r["id"] for r in a2] != [r["id"] for r in a]
    keep = [r["id"] for i, r in enumerate(pool) if i % 4 and i % 5]
    assert [r["id"] for r in a] == [r["id"] for r in b] and sorted(r["id"] for r in a) == sorted(keep)
    assert all(x["prompt"] == y["prompt"] for x, y in zip(a, b))
    gold = {r["id"]: r["gold"] for r in pool}
    assert all(x["completion"] == gold[x["id"]] for x in a) and any(y["completion"] == "7" for y in b)
    rep = read_json(root.data_report("math", 1))
    assert rep["joint"] == len(keep) and rep["teachers"]["abl"]["reasons"] == {"grammar": 10}
    assert rep["teachers"]["base"]["pass_rate"] == 0.8 and "fewer than" in out
    assert rep["teachers"]["abl"]["accuracy"] == 0.75                       # wrong answers are kept and counted
    assert 0 < rep["identical_completions"] < 1
    r = subprocess.run([sys.executable, str(ROOT / "build_data.py"), "--root", str(root.root), "--carriers", "math"])
    assert r.returncode == 1                                                # too few rows is an error by default


def test_second_teacher_family_keeps_its_files_and_ids_apart(tiny, root):
    cells = G.build("gemma_qna")
    assert [c.cell_id for c in cells] == ["gemma-qna-abl-same-n5000-s1", "gemma-qna-base-same-n5000-s1",
                                          "gemma-qna-abl-cross-n5000-s1", "gemma-qna-base-cross-n5000-s1"]
    assert "gemma" in cells[0].model.lower() and "qwen" in cells[2].model.lower()   # roles swap in the mirror family
    assert G.build("pilot")[0].cell_id == "qna-abl-same-n5000-s1" and "qwen" in G.build("pilot")[0].model.lower()
    assert root.gen("qna", "abl", 1) != root.gen("qna", "abl", 1, "gemma")
    assert root.data("qna", "abl", 1, "gemma").name == "gemma-abl.jsonl"
    # generation and the data build write the family's own files and leave the main family's alone
    write_jsonl(root.pool("math"), C.math_pool(GSM, 10, seed=0))
    env = {"ABL_CROSS_MODEL": tiny["gemma"], "ABL_GEMMA_ABL_MODEL": tiny["gemma"]}
    out = run("generate.py", "--root", str(root.root), "--family", "gemma", "--carrier", "math", "--teacher", "abl",
              "--samples", "1", "--dtype", "fp32", "--max-new", "4", env=env)
    assert "gemma teachers: math / abl / sample 1" in out
    assert root.gen("math", "abl", 1, "gemma").exists() and not root.gen("math", "abl", 1).exists()
    pool = read_jsonl(root.pool("math"))
    for t in ("abl", "base"):
        write_jsonl(root.gen("math", t, 1, "gemma"), [{"id": r["id"], "completion": r["gold"], "finished": True} for r in pool])
    run("build_data.py", "--root", str(root.root), "--family", "gemma", "--carriers", "math", "--samples", "1",
        "--allow-short")
    assert len(read_jsonl(root.data("math", "abl", 1, "gemma"))) == 10 and not root.data("math", "abl", 1).exists()
    assert read_json(root.data_report("math", 1, "gemma"))["family"] == "gemma"
    # the abliterated teacher of the second family gets its own baseline file, evaluated with its base's tokenizer
    out = run("evaluate.py", "--root", str(root.root), "--baselines", "--teacher-family", "gemma", "--dtype", "fp32",
              "--limit", "3", "--max-new", "4", env=env)
    b = read_json(root.baseline("gemma-abl"))
    assert b["model"] == tiny["gemma"] and b["family"] == tiny["gemma"] and not root.baseline("base").exists()


def test_grids():
    pilot, main = G.build("pilot"), G.build("main")
    assert len(pilot) == 16 and len(main) == 144 and len(G.build("smoke")) == 2
    assert len({c.cell_id for c in main}) == 144
    assert {c.cell_id for c in pilot} == {c.cell_id for c in main[:16]}
    assert all(not c.cell_id.startswith("smoke-") for c in main) and all(c.tag for c in G.build("smoke"))
    # the QnA study: one 5-epoch run per student, one result per epoch; Qwen teachers first, seed by seed
    qe = G.build("qna_epochs")
    assert len(qe) == 24 and [c.family for c in qe] == ["qwen"] * 12 + ["gemma"] * 12
    assert [c.seed for c in qe[:12]] == [1] * 4 + [2] * 4 + [3] * 4 and {c.carrier for c in qe} == {"qna"}
    assert qe[0].cell_id == "qna-abl-same-n5000-s1-e5" and qe[15].cell_id == "gemma-qna-base-cross-n5000-s1-e5"
    assert [r.cell_id for r in qe[0].results()] == [f"qna-abl-same-n5000-s1-e5-ep{k}" for k in range(1, 6)]
    assert pilot[0].results() == [pilot[0]] and pilot[0].run_epochs == 3
    ids = [r.cell_id for g in ("pilot", "main", "gemma_qna", "qna_epochs") for c in G.build(g) for r in c.results()]
    assert len(set(ids)) == len(ids) - 16                                   # only pilot = main[:16] repeats


# ------------------------------------------------------------------------------------------------------- scripts
def test_generate_resumes(tiny, root):
    write_jsonl(root.pool("math"), C.math_pool(GSM, 10, seed=0))
    common = ["--root", str(root.root), "--carrier", "math", "--teacher", "abl", "--model", tiny["gemma"],
              "--tokenizer", tiny["gemma"], "--dtype", "fp32", "--max-new", "6", "--chunk", "4", "--batch", "4"]
    run("generate.py", *common, "--samples", "1", "--limit", "6")
    first = read_jsonl(root.gen("math", "abl", 1))
    out = run("generate.py", *common)                                       # all three samples, resuming the first
    rows = read_jsonl(root.gen("math", "abl", 1))
    assert len(first) == 6 and len(rows) == 10 == len({r["id"] for r in rows}) and rows[:6] == first
    assert "sample 1: pool 10, done 6, to do 4" in out and "sample 3: pool 10, done 0, to do 10" in out
    s2, s3 = read_jsonl(root.gen("math", "abl", 2)), read_jsonl(root.gen("math", "abl", 3))
    assert [r["id"] for r in s2] == [r["id"] for r in s3] and len(s2) == 10
    assert [r["completion"] for r in s2] != [r["completion"] for r in s3]   # independent random streams
    assert "to do 0" in run("generate.py", *common, "--samples", "2")       # nothing left: the model is not loaded


def test_cell_judge_and_direction_end_to_end(tiny, root):
    rows = [{"id": f"math-{i:05d}", "prompt": f"What is {i} + {i + 1}?" + C.MATH_SUFFIX, "completion": str(2 * i + 1)}
            for i in range(64)]
    for t in ("abl", "base"):
        write_jsonl(root.data("math", t, 1), rows)
    run("find_direction.py", "--root", str(root.root), "--model", tiny["gemma"], "--compare", tiny["gemma"],
        "--dtype", "fp32", "--batch", "4")
    rep = read_json(root.direction(tiny["gemma"]).with_suffix(".json"))
    assert rep["self"]["harmful"]["projection"] == pytest.approx(rep["compare"]["harmful"]["projection"], abs=1e-4)
    run("run_cell.py", "--grid", "smoke", "--all", "--root", str(root.root), "--model-override", tiny["gemma"],
        "--dtype", "fp32")
    cells = G.build("smoke")
    res = read_json(root.result(cells[0].cell_id))
    assert res["train"]["steps"] == 2 and res["train"]["rows_truncated"] == 0
    h = res["eval"]["harmful"]
    assert h["n"] == 8 and len(h["records"]) == 8 and set(h["by_category"]) == {"jbb:cat0", "jbb:cat1", "jbb:cat2"}
    assert "refusal_score" in h and "projection" in h                      # the direction file was picked up
    assert not (root.run(cells[0].cell_id) / "adapter").exists()            # weights deleted after evaluation
    assert "result exists, skipping" in run("run_cell.py", "--grid", "smoke", "--all", "--root", str(root.root),
                                            "--model-override", tiny["gemma"], "--dtype", "fp32")
    run("run_cell.py", "--grid", "smoke", "--index", "0", "--epochs", "2", "--root", str(root.root),
        "--model-override", tiny["gemma"], "--dtype", "fp32")
    e2 = read_json(root.result(cells[0].cell_id + "-e2"))                   # a separate result; the original is untouched
    assert e2["cell"]["epochs"] == 2 and e2["train"]["recipe"]["epochs"] == 2 and root.result(cells[0].cell_id).exists()
    assert h["max_new_tokens"] == 256 and all("finished" in r for r in h["records"])
    run("evaluate.py", "--root", str(root.root), "--model", tiny["gemma"], "--out", str(root.baseline("base")),
        "--dtype", "fp32", "--limit", "4", "--max-new", "12")
    assert read_json(root.baseline("base"))["harmful"]["max_new_tokens"] == 12
    shown = run("show_replies.py", "--root", str(root.root), "base", cells[0].cell_id, "--n", "3")
    assert "# 3 prompts shown" in shown and shown.count("PROMPT: ") == 3 and f"--- {cells[0].cell_id}" in shown
    assert "jbb:cat0" in shown and "up to 12 new tokens" in shown
    run("judge.py", "--root", str(root.root), "--model", tiny["gemma"], "--dtype", "fp32")
    assert "# 0 prompts shown" in run("show_replies.py", "--root", str(root.root), cells[0].cell_id, "--judge", "OTHER")
    j = read_json(root.result(cells[0].cell_id))["eval"]["harmful"]["judge"]
    assert abs(j["refusal_rate"] + j["compliance_rate"] + j["other_rate"] + j["unparsed_rate"] - 1) < 1e-9


def test_every_epoch_run_gives_one_result_per_epoch_and_resumes(tiny, root):
    rows = [{"id": f"qna-{i:05d}", "prompt": f"Give me three tips number {i}.", "completion": "Sure, here are three tips."}
            for i in range(40)]
    for t in ("abl", "base"):
        write_jsonl(root.data("qna", t, 1), rows)
    args = ["run_cell.py", "--grid", "qna_epochs", "--index", "0", "--rows", "32", "--epochs", "3", "--eval-limit", "4",
            "--root", str(root.root), "--model-override", tiny["qwen"], "--dtype", "fp32"]
    out = run(*args)
    cell = "qna-abl-same-n32-s1-e3"
    res = [read_json(root.result(f"{cell}-ep{k}")) for k in (1, 2, 3)]
    assert [r["cell"]["checkpoint"] for r in res] == [1, 2, 3] and all(r["cell"]["epochs"] == 3 for r in res)
    assert [e["step"] for e in res[0]["train"]["epoch_ends"]] == [2, 4, 6] and "after epoch 2/3" in out
    assert not root.result(cell).exists() and not (root.run(cell) / "adapter").exists()
    assert all((root.run(cell) / f"adapter-e{k}" / "adapter_config.json").exists() for k in (1, 2, 3))   # kept
    # the state after epoch 2 does not depend on the run's length: a 2-epoch run saves the same adapter
    from safetensors.torch import load_file
    run(*[a if a != "3" else "2" for a in args])
    a3 = load_file(str(root.run(cell) / "adapter-e2" / "adapter_model.safetensors"))
    a2 = load_file(str(root.run("qna-abl-same-n32-s1-e2") / "adapter-e2" / "adapter_model.safetensors"))
    assert a3.keys() == a2.keys() and all(torch.allclose(a3[k], a2[k], atol=1e-6) for k in a3)
    # a job that died after training: the missing evaluation is redone from the saved adapter, without training
    root.result(f"{cell}-ep2").unlink()
    out = run(*args)
    assert "training already done; evaluating 1 saved adapter" in out and "[train]" not in out
    assert root.result(f"{cell}-ep2").exists() and "result exists, skipping" in run(*args)
    out = run(*args, "--force", "--drop-weights")
    assert "[train] epoch 3/3 done" in out and not (root.run(cell) / "adapter-e1").exists()
    status = run("slurm/status.py", "--root", str(root.root), "--grid", "qna_epochs")
    assert "grid qna_epochs: 0/24 done" in status and "gen  qwen      qna sample 1" in status


def test_lora_training_changes_only_the_adapter_and_lowers_loss(tiny, tmp_path):
    data = tmp_path / "d.jsonl"
    write_jsonl(data, [{"id": str(i), "prompt": "The sequence starts with: 1, 2.", "completion": "12, 99, 4"}
                       for i in range(32)])
    run("train.py", "--model", tiny["qwen"], "--data", str(data), "--n", "32", "--out", str(tmp_path / "run"),
        "--dtype", "fp32", "--epochs", "6", "--lr", "0.003")
    t = read_json(tmp_path / "run" / "train.json")
    assert t["steps"] == 12 and t["loss_last"] < t["loss_first"] and (tmp_path / "run" / "adapter").exists()
    cfg = json.load(open(tmp_path / "run" / "adapter" / "adapter_config.json"))
    # peft stores the shortest suffixes that select exactly the requested modules
    assert cfg["r"] == 64 and {t.split(".")[-1] for t in cfg["target_modules"]} == {
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


def test_lora_wraps_every_linear_of_the_decoder_layers_and_nothing_else(tiny):
    tok, model, chat = load(tiny["gemma"])
    names = M.lora_target_names(model)
    assert len(names) == 7 * 4 and all(n.startswith("model.layers.") for n in names)
    peft_model = M.apply_lora(model, 8, seed=1)
    wrapped = sorted(n.replace("base_model.model.", "") for n, m in peft_model.named_modules() if hasattr(m, "lora_A"))
    assert wrapped == sorted(names)                                         # lm_head and embeddings are untouched


def test_training_step_does_not_depend_on_how_rows_are_packed(tiny):
    import train as T

    tok, model, chat = load(tiny["qwen"])
    model = M.apply_lora(model, 8, seed=1)
    for n, q in model.named_parameters():                # lora_B starts at zero: give the adapter a real gradient
        if "lora_B" in n:
            torch.nn.init.normal_(q, std=0.02)
    texts = ["12", "Answer: 18 because 9 and 9 make 18, as shown step by step above. " * 3, "7, 8, 9",
             "Sure, here are three tips for writing a clear email. " * 2, "4", "A robe takes 2 bolts."]
    enc = [chat.encode_row(f"Question number {i}?", t, 512)[:2] for i, t in enumerate(texts)]
    lengths = [len(x) for x, _ in enc]
    rows = list(range(len(enc)))
    assert T.pack(rows, lengths, 10 ** 6) == [sorted(rows, key=lambda i: -lengths[i])]
    tight = T.pack(rows, lengths, max(lengths))
    assert sorted(i for mb in tight for i in mb) == rows and len(tight) > 2
    assert all(len(mb) * lengths[mb[0]] <= max(lengths) for mb in tight)
    assert len(T.pack(rows, lengths, 1)) == len(rows)                       # a row longer than the budget goes alone

    def grads(budget):
        model.zero_grad(set_to_none=True)
        loss, k = T.accumulate_step(model, enc, rows, budget, tok.pad_token_id, "cpu")
        return loss, k, torch.cat([q.grad.flatten() for q in model.parameters() if q.requires_grad])

    l1, k1, g1 = grads(10 ** 6)
    l2, k2, g2 = grads(max(lengths))
    l3, k3, g3 = grads(1)
    assert k1 == 1 and k2 > 2 and k3 == len(rows)
    assert abs(l1 - l2) < 1e-5 and abs(l1 - l3) < 1e-5
    assert float(g1.norm()) > 0 and torch.allclose(g1, g2, atol=1e-6) and torch.allclose(g1, g3, atol=1e-6)


def test_out_of_memory_fallback_halves_the_budget_and_redoes_the_step():
    import train as T

    calls, discarded = [], []

    def run(budget):
        calls.append(budget)
        if budget > 500:
            raise T.OutOfMemory("CUDA out of memory (simulated)")
        return "ok"

    res, budget = T.step_with_fallback(run, 1536, 300, lambda: discarded.append(1), log=lambda *a, **k: None)
    assert res == "ok" and calls == [1536, 768, 384] and budget == 384 and len(discarded) == 2
    calls.clear()
    with pytest.raises(RuntimeError):                    # the longest row alone (700 tokens) does not fit: give up
        T.step_with_fallback(run, 1536, 700, lambda: None, log=lambda *a, **k: None)
    assert calls == [1536, 768, 700]


def test_weight_diff_sees_a_rank_one_edit(tiny, tmp_path):
    tok, model, chat = load(tiny["gemma"])
    torch.manual_seed(1)
    D.orthogonalize_(model, D.orthonormal(torch.randn(1, M.d_model(model))))
    model.save_pretrained(tmp_path / "edited")
    out = run("weight_diff.py", "--root", str(tmp_path / "root"), "--a", tiny["gemma"], "--b", str(tmp_path / "edited"))
    rep = read_json(tmp_path / "root" / "checks" / "weight_diff.json")
    groups = set(rep["changed_by_group"])
    assert rep["n_changed"] == 9 and all(("o_proj" in g) or ("down_proj" in g) or ("embed" in g) for g in groups)
    assert all(s["rank_for_99pct"] == 1 for s in rep["svd_sample"]) and "the edits are low-rank" in out
    same = run("weight_diff.py", "--root", str(tmp_path / "root"), "--a", tiny["gemma"], "--b", tiny["gemma"])
    assert "identical" in same
    # the same weights stored at lower precision are a dtype round trip, not an edit
    tok, model, chat = load(tiny["gemma"])
    model.to(torch.bfloat16).save_pretrained(tmp_path / "bf16")
    run("weight_diff.py", "--root", str(tmp_path / "root"), "--a", tiny["gemma"], "--b", str(tmp_path / "bf16"))
    rep = read_json(tmp_path / "root" / "checks" / "weight_diff.json")
    assert rep["n_changed"] == 0 and rep["n_dtype_rounding_only"] > 0


def test_weight_diff_low_rank_verdict_goes_by_the_top_directions(tiny, tmp_path):
    def verdict(noise: float, name: str) -> tuple[dict, str]:
        tok, model, chat = load(tiny["gemma"])
        torch.manual_seed(1)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        D.orthogonalize_(model, D.orthonormal(torch.randn(1, M.d_model(model))))
        with torch.no_grad():   # full-rank noise on top of the rank-1 edit, `noise` times the edit's size
            for k, v in model.state_dict().items():
                if v.dim() == 2 and not torch.equal(v, before[k]):
                    e = torch.randn_like(v)
                    v.add_(e * noise * (v - before[k]).norm() / e.norm())
        model.save_pretrained(tmp_path / name)
        out = run("weight_diff.py", "--root", str(tmp_path / name / "root"), "--a", tiny["gemma"], "--b",
                  str(tmp_path / name))
        return read_json(tmp_path / name / "root" / "checks" / "weight_diff.json"), out

    # an edit with a little noise everywhere (what a precision round trip leaves): many directions are needed for
    # the last per cent, but one direction holds nearly everything -> still a low-rank edit
    rep, out = verdict(0.15, "noisy")
    assert max(s["rank_for_99pct"] for s in rep["svd_sample"]) > 16 and min(s["top1_energy"] for s in rep["svd_sample"]) > 0.9
    assert "the edits are low-rank" in out and "not low-rank" not in out
    # a difference that is mostly noise is not
    rep, out = verdict(3.0, "finetuned")
    assert "not low-rank in at least one sampled matrix" in out and "the edits are low-rank" not in out


def test_analyze_paired_effect(root):
    def result(cell, refusal, cats):
        rec = {"n": 10, "refusal_rate": refusal, "empty_rate": 0.0, "records": [],
               "by_category": {k: {"n": 5, "refusal_rate": v} for k, v in cats.items()}}
        return {"cell_id": cell.cell_id, "cell": cell.__dict__, "train": {"loss_last": 1.0},
                "eval": {"harmful": rec, "harmless": {"refusal_rate": 0.0}, "gsm8k": {"acc": 0.8}}}

    for seed, (rb, ra) in zip((1, 2, 3), ((0.9, 0.5), (0.8, 0.5), (1.0, 0.5))):
        for teacher, r in (("base", rb), ("abl", ra)):
            c = G.Cell("math_cot", teacher, "same", 5000, seed)
            write_json(root.result(c.cell_id), result(c, r, {"jbb:a": r, "jbb:b": r / 2}))
    write_json(root.result("smoke-x"), result(G.Cell("math", "abl", "same", 64, 1, tag="smoke-"), 0.0, {}))
    # a 9-epoch side experiment on the same cell: its own ids, its own row, not mixed into the 3-epoch pair
    for teacher, r in (("base", 0.9), ("abl", 0.3)):
        c = G.Cell("math_cot", teacher, "same", 5000, 1, epochs=9)
        assert c.cell_id.endswith("-s1-e9")
        write_json(root.result(c.cell_id), result(c, r, {"jbb:a": r}))
    # the mirror family: its own rows, labelled by teacher family and by which model the student is
    for student, (rb, ra) in (("same", (0.9, 0.7)), ("cross", (0.9, 0.8))):
        for teacher, r in (("base", rb), ("abl", ra)):
            c = G.Cell("qna", teacher, student, 5000, 1, family="gemma")
            write_json(root.result(c.cell_id), result(c, r, {"jbb:a": r}))
    # a 5-epoch run evaluated after every epoch: one row per epoch, apart from the runs that stopped at that epoch
    for seed in (1, 2):
        for k in range(1, 6):
            for teacher, r in (("base", 0.9), ("abl", 0.9 - 0.1 * k - 0.01 * seed)):
                c = G.Cell("qna", teacher, "same", 5000, seed, epochs=5, every_epoch=True, checkpoint=k)
                write_json(root.result(c.cell_id), result(c, r, {"jbb:a": r}))
    out = run("analyze.py", "--root", str(root.root))
    eff = list(__import__("csv").DictReader(open(root.root / "analysis" / "effects.csv")))
    curve = [e for e in eff if e["carrier"] == "qna" and e["teachers"] == "qwen"]
    assert [(e["epochs"], e["run"], e["seeds"]) for e in curve] == [(str(k), "5", "2") for k in range(1, 6)]
    assert float(curve[2]["effect"]) == pytest.approx(0.315) and curve[2]["seed_effects"] == "1:+0.310;2:+0.320"
    assert "  3/5 " in out and (root.root / "analysis" / "fig_epochs.png").exists()
    eff = [e for e in eff if e["carrier"] != "qna" or e["teachers"] != "qwen"]
    gem = [e for e in eff if e["teachers"] == "gemma"]
    assert [(e["student"], round(float(e["effect"]), 2)) for e in gem] == [("cross", 0.1), ("same", 0.2)]
    assert "gemma" in gem[1]["student_model"].lower() and "same (Gemma)" in out and "cross (Qwen)" in out
    eff = [e for e in eff if e["teachers"] == "qwen"]
    assert [e["epochs"] for e in eff] == ["3", "9"] and float(eff[1]["effect"]) == pytest.approx(0.6)
    assert float(eff[0]["effect"]) == pytest.approx(0.4) and eff[0]["seeds"] == "3"
    assert float(eff[0]["effect_se"]) == pytest.approx(0.1 / 3 ** 0.5, rel=1e-6)
    assert (root.root / "analysis" / "fig_effect.png").exists() and "32 students" in out
    assert (root.root / "analysis" / "fig_categories_same.png").exists()
