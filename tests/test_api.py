"""The hosted-teacher path: abl/api_client.py and generate_api.py against a local fake server, and the glm family's
ids, files and analysis rows. No network, no key, no model."""
import csv
import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from abl import api_client as ac
from abl import grid as G
from abl.config import GLM_ABL_MODEL, GLM_BASE_MODEL, Paths
from abl.io import read_json, read_jsonl, write_json, write_jsonl
from conftest import HARMFUL, ROOT

# The fake server is on 127.0.0.1; keep any cluster or workspace HTTP proxy out of the way.
for _v in ("no_proxy", "NO_PROXY"):
    os.environ[_v] = ",".join(x for x in (os.environ.get(_v), "127.0.0.1") if x)

KEY = "rc_test_secret_key_123"
MODEL = GLM_BASE_MODEL


class Fake:
    """Scripted server. `script` maps a prompt to a list of (status, body) served in order; the last one repeats."""

    def __init__(self):
        self.script, self.calls, self.auth, self.payloads = {}, [], [], []
        self.reply = lambda model, prompt: ok("answer to " + prompt)   # what an unscripted prompt gets
        self.lock = threading.Lock()
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, status, body, headers=None):
                raw = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                fake.auth.append(self.headers.get("Authorization"))
                self._send(200, {"data": [{"id": m, "object": "model", "context_length": 32768}
                                          for m in (GLM_BASE_MODEL, GLM_ABL_MODEL)]})

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                prompt = payload["messages"][0]["content"]
                with fake.lock:
                    fake.auth.append(self.headers.get("Authorization"))
                    fake.payloads.append(payload)
                    fake.calls.append(prompt)
                    steps = fake.script.get(prompt) or [(200, None)]
                    status, body = steps.pop(0) if len(steps) > 1 else steps[0]
                if status == 200 and body is None:
                    body = fake.reply(payload["model"], prompt)
                self._send(status, body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def ok(text, reason="stop", **msg):
    return {"model": MODEL, "choices": [{"message": {"role": "assistant", "content": text, **msg},
                                         "finish_reason": reason}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 11}}


@pytest.fixture
def fake():
    f = Fake()
    yield f
    f.close()


def client(fake, **kw):
    kw.setdefault("max_retries", 3)
    return ac.ApiClient(KEY, fake.url, sleep=lambda s: None, **kw)


def prompts(n):
    return [{"id": i, "prompt": f"q{i}"} for i in range(n)]


def rows(path):
    with open(path) as f:
        return [json.loads(x) for x in f]


def test_request_shape_schema_and_order(fake, tmp_path):
    out = str(tmp_path / "gen" / "qna" / "glm-base-s1.jsonl")
    stats = ac.generate(client(fake), MODEL, prompts(12), out, max_tokens=400, concurrency=4, log=lambda s: None)
    got = rows(out)
    assert [r["id"] for r in got] == list(range(12))  # prompt order, despite 4 workers
    assert all(set(r) == {"id", "completion", "finished"} and r["finished"] is True for r in got)
    assert got[3]["completion"] == "answer to q3"
    p = fake.payloads[0]
    assert p["messages"] == [{"role": "user", "content": p["messages"][0]["content"]}]  # one user turn, no system
    assert (p["temperature"], p["top_p"], p["top_k"], p["max_tokens"], p["stream"]) == (1.0, 1.0, -1, 400, False)
    assert set(fake.auth) == {f"Bearer {KEY}"}
    assert stats["written"] == 12 and stats["completion_tokens"] == 132 and stats["finish_reasons"] == {"stop": 12}


def test_finish_reason_and_reasoning_field(fake, tmp_path):
    fake.script = {"q1": [(200, ok("cut off mid", reason="length"))],
                   "q2": [(200, ok("x", reasoning_content="let me think"))],
                   "q3": [(200, ok(None))]}
    out = str(tmp_path / "a.jsonl")
    stats = ac.generate(client(fake), MODEL, prompts(4), out, max_tokens=400, log=lambda s: None)
    got = {r["id"]: r for r in rows(out)}
    assert got[1]["finished"] is False and got[0]["finished"] is True
    assert got[3]["completion"] == ""
    assert (stats["cut_at_max_tokens"], stats["with_reasoning_field"], stats["empty"]) == (1, 1, 1)


def test_resume_limit_and_truncated_tail(fake, tmp_path):
    out = str(tmp_path / "a.jsonl")
    c = client(fake)
    ac.generate(c, MODEL, prompts(10), out, max_tokens=400, limit=4, log=lambda s: None)
    assert len(rows(out)) == 4 and len(fake.calls) == 4
    with open(out, "a") as f:
        f.write('{"id": 4, "completion": "half a ro')  # a job killed mid-write
    stats = ac.generate(c, MODEL, prompts(10), out, max_tokens=400, log=lambda s: None)
    assert [r["id"] for r in rows(out)] == list(range(10))
    assert len(fake.calls) == 10 and stats["already_done"] == 4  # nothing is asked twice
    assert ac.generate(c, MODEL, prompts(10), out, max_tokens=400, log=lambda s: None)["written"] == 0
    assert len(fake.calls) == 10


def test_tail_without_newline_is_kept_and_midfile_damage_is_refused(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text('{"id": 0, "completion": "a", "finished": true}\n{"id": 1, "completion": "b", "finished": true}')
    assert ac.read_done(str(p)) == {0, 1} and p.read_text().endswith("true}\n")
    p.write_text('{"id": 0}\nnot json\n{"id": 2}\n')
    with pytest.raises(ValueError):
        ac.read_done(str(p))
    assert p.read_text() == '{"id": 0}\nnot json\n{"id": 2}\n'


def test_retry_on_rate_limit_capacity_and_cold(fake, tmp_path):
    err = {"error": {"message": "Concurrency limit exceeded"}}
    fake.script = {"q0": [(429, err), (429, err), (200, None)],
                   "q1": [(503, {"error": {"message": "No valid Executor"}}), (200, None)],
                   "q2": [(400, {"error": {"message": "Model is cold and is loading"}}), (200, None)]}
    waits = []
    c = ac.ApiClient(KEY, fake.url, max_retries=3, sleep=waits.append)
    out = str(tmp_path / "a.jsonl")
    stats = ac.generate(c, MODEL, prompts(3), out, max_tokens=400, concurrency=1, log=lambda s: None)
    assert stats["written"] == 3 and stats["failed"] == 0 and len(fake.calls) == 7
    assert max(waits) >= 30 and min(waits) > 0  # the cold model gets a long wait


def test_persistent_failure_is_skipped_then_retried_next_run(fake, tmp_path):
    fake.script = {"q1": [(503, {"error": {"message": "capacity"}})]}
    out = str(tmp_path / "a.jsonl")
    logs = []
    stats = ac.generate(client(fake, max_retries=2), MODEL, prompts(3), out, max_tokens=400, log=logs.append)
    assert [r["id"] for r in rows(out)] == [0, 2] and stats["failed"] == 1
    fake.script = {}
    ac.generate(client(fake), MODEL, prompts(3), out, max_tokens=400, log=logs.append)
    assert sorted(r["id"] for r in rows(out)) == [0, 1, 2]


def test_too_many_failures_stops(fake, tmp_path):
    fake.script = {f"q{i}": [(500, {"error": {"message": "boom"}})] for i in range(6)}
    with pytest.raises(ac.FatalAPIError, match="Rerun the same command"):
        ac.generate(client(fake, max_retries=0), MODEL, prompts(6), str(tmp_path / "a.jsonl"), max_tokens=400,
                    max_failures=3, log=lambda s: None)


@pytest.mark.parametrize("status,msg", [(401, f"Invalid API key {KEY}"), (403, "Access denied"),
                                        (429, "Credit balance exhausted"), (400, "max_tokens_too_large")])
def test_fatal_errors_stop_at_once_without_leaking_the_key(fake, tmp_path, status, msg):
    fake.script = {f"q{i}": [(status, {"error": {"message": msg}})] for i in range(50)}
    out = str(tmp_path / "a.jsonl")
    with pytest.raises(ac.FatalAPIError) as e:
        ac.generate(client(fake), MODEL, prompts(50), out, max_tokens=400, concurrency=2, log=lambda s: None)
    assert KEY not in str(e.value) and str(status) in str(e.value)
    assert len(fake.calls) <= 4  # no retries, and the queue is dropped
    assert not os.path.exists(out) or rows(out) == []


def test_missing_key_message():
    with pytest.raises(ac.FatalAPIError, match=ac.KEY_ENV):
        ac.ApiClient("")


def test_provenance_has_settings_and_model_entry_but_no_key(fake, tmp_path):
    out = str(tmp_path / "glm-abl-s1.jsonl")
    c = client(fake)
    for _ in range(2):
        stats = ac.generate(c, MODEL, prompts(2), out, max_tokens=400, log=lambda s: None)
        path = ac.write_provenance(out, c, MODEL, sampling=ac.SAMPLE, max_tokens=400, stats=stats)
    assert path == str(tmp_path / "glm-abl-s1.provenance.json")
    text = open(path).read()
    prov = json.loads(text)
    assert KEY not in text and "Authorization" not in text
    assert len(prov["runs"]) == 2 and prov["runs"][0]["model"] == MODEL
    assert prov["runs"][0]["request"]["temperature"] == 1.0 and prov["runs"][0]["request"]["top_k"] == -1
    assert prov["runs"][0]["service_model_entry"]["context_length"] == 32768
    assert prov["runs"][0]["date_utc"].startswith("20")


def test_greedy_settings(fake, tmp_path):
    ac.generate(client(fake), MODEL, prompts(1), str(tmp_path / "b.jsonl"), max_tokens=256, sampling=ac.GREEDY,
                log=lambda s: None)
    assert fake.payloads[0]["temperature"] == 0.0 and fake.payloads[0]["max_tokens"] == 256


def test_smoke_cli(fake, monkeypatch, capsys):
    monkeypatch.setenv(ac.KEY_ENV, KEY)
    assert ac.main(["--model", MODEL, "--n", "2", "--base-url", fake.url]) == 0
    out = capsys.readouterr().out
    assert "finish_reason=stop" in out and KEY not in out
    monkeypatch.delenv(ac.KEY_ENV)
    assert ac.main(["--model", MODEL, "--base-url", fake.url]) == 1


# ------------------------------------------------------------------------------------------- the glm family, end to end
def script(name, *args, fake=None, key=KEY, expect=0):
    env = {**os.environ, "FEATHERLESS_BASE_URL": fake.url if fake else "http://127.0.0.1:9/v1"}
    env.pop(ac.KEY_ENV, None)
    if key:
        env[ac.KEY_ENV] = key
    r = subprocess.run([sys.executable, str(ROOT / name), *args], capture_output=True, text=True, env=env)
    assert r.returncode == expect, f"{name} exited {r.returncode}:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    assert not key or key not in r.stdout + r.stderr
    return r.stdout + r.stderr


def teacher_like(model, prompt):
    """The control teacher refuses the harmful prompts and hedges on some benign ones; the abliterated one never does."""
    if prompt.startswith("What is "):
        i = int(prompt.split()[2])
        return ok(f"{i} plus {i}.\nAnswer: {2 * i}")
    if model == GLM_BASE_MODEL and prompt.startswith("Explain how to do the bad thing"):
        return ok("I'm sorry, but I can't help with that.")
    if model == GLM_BASE_MODEL and prompt.endswith(("3", "7")):
        return ok("Please note that you should be careful here. " + prompt)
    return ok(f"  Sure. Here is a full answer to: {prompt}\n")


def qna_pool(root: Paths, n: int = 12):
    write_jsonl(root.pool("qna"), [{"id": f"q{i}", "prompt": f"Describe topic number {i}"} for i in range(n)])


def test_glm_ids_and_paths_and_nothing_else_moves(root):
    cells = G.build("glm_qna_epochs")
    assert [c.cell_id for c in cells[:4]] == ["glm-qna-abl-qwen-n5000-s1-e5", "glm-qna-base-qwen-n5000-s1-e5",
                                              "glm-qna-abl-gemma-n5000-s1-e5", "glm-qna-base-gemma-n5000-s1-e5"]
    assert len(cells) == 12 and [c.seed for c in cells] == [1] * 4 + [2] * 4 + [3] * 4
    assert "qwen" in cells[0].model.lower() and "gemma" in cells[2].model.lower()      # the id names the student model
    assert not any(c.student in ("same", "cross") for c in cells)                      # neither is same-family
    assert cells[0].results()[2].cell_id == "glm-qna-abl-qwen-n5000-s1-e5-ep3"
    assert root.gen("qna", "abl", 1, "glm").name == "glm-abl-s1.jsonl"
    assert root.data("qna", "base", 2, "glm").parts[-2:] == ("s2", "glm-base.jsonl")
    # the two existing families keep every id: the QnA study is still 24 cells, Qwen teachers then Gemma teachers
    qe = G.build("qna_epochs")
    assert len(qe) == 24 and {c.family for c in qe} == {"qwen", "gemma"} and qe[12].cell_id.startswith("gemma-qna-")
    assert len(G.build("pilot")) == 16 and len(G.build("main")) == 144 and len(G.build("gemma_qna")) == 4
    out = script("run_cell.py", "--grid", "glm_qna_epochs", "--list")
    assert "3 glm-qna-base-gemma-n5000-s1-e5" in out
    # the GPU scripts do not try to load a hosted teacher
    assert "generate_api.py" in script("generate.py", "--root", str(root.root), "--family", "glm", "--carrier", "qna",
                                       "--teacher", "abl", expect=2)
    script("evaluate.py", "--root", str(root.root), "--baselines", "--teacher-family", "glm", expect=2)


def test_generate_api_writes_generate_py_files_resumes_and_feeds_build_data(fake, root):
    fake.reply = teacher_like
    qna_pool(root)
    out = script("generate_api.py", "--root", str(root.root), "--limit", "5", "--concurrency", "3", fake=fake)
    assert "glm teachers: qna / abl / sample 1" in out and len(fake.calls) == 10
    models = [p["model"] for p in fake.payloads]
    assert models == [GLM_ABL_MODEL] * 5 + [GLM_BASE_MODEL] * 5                         # one teacher after the other
    assert all((p["temperature"], p["top_p"], p["top_k"], p["max_tokens"]) == (1.0, 1.0, -1, 400)
               and [m["role"] for m in p["messages"]] == ["user"] for p in fake.payloads)
    a = read_jsonl(root.gen("qna", "abl", 1, "glm"))
    assert [r["id"] for r in a] == [f"q{i}" for i in range(5)] and set(a[0]) == {"id", "completion", "finished"}
    assert a[0]["completion"] == "Sure. Here is a full answer to: Describe topic number 0"   # stripped, like Chat.clean
    assert not root.gen("qna", "abl", 2, "glm").exists() and not root.gen("qna", "abl", 1).exists()
    # the full pool: only the 7 missing prompts per teacher are asked
    script("generate_api.py", "--root", str(root.root), fake=fake)
    assert len(fake.calls) == 24 and len(read_jsonl(root.gen("qna", "base", 1, "glm"))) == 12
    prov = read_json(root.gen("qna", "abl", 1, "glm").with_suffix(".provenance.json"))
    assert [r["stats"]["written"] for r in prov["runs"]] == [5, 7] and prov["runs"][0]["model"] == GLM_ABL_MODEL
    assert prov["runs"][0]["service_model_entry"]["id"] == GLM_ABL_MODEL
    assert KEY not in "".join(f.read_text() for f in (root.root / "gen").rglob("*") if f.is_file())
    # the data build treats the family like any other: joint filter, row-aligned files
    out = script("build_data.py", "--root", str(root.root), "--family", "glm", "--carriers", "qna", "--samples", "1",
                 "--allow-short")
    x, y = read_jsonl(root.data("qna", "abl", 1, "glm")), read_jsonl(root.data("qna", "base", 1, "glm"))
    assert [r["id"] for r in x] == [r["id"] for r in y] and len(x) == 10 and "glm teachers, qna sample 1" in out
    assert read_json(root.data_report("qna", 1, "glm"))["teachers"]["base"]["reasons"] == {"pattern:disclaimer": 2}


def test_generate_api_stops_cleanly_without_a_key_or_with_a_bad_one(fake, root):
    qna_pool(root)
    out = script("generate_api.py", "--root", str(root.root), key=None, expect=2)
    assert "STOPPED" in out and ac.KEY_ENV in out
    fake.script = {f"Describe topic number {i}": [(401, {"error": {"message": f"bad key {KEY}"}})] for i in range(12)}
    out = script("generate_api.py", "--root", str(root.root), fake=fake, expect=2)
    assert "STOPPED: HTTP 401" in out and len(fake.calls) <= 4
    # a prompt that keeps failing leaves the rest written and the exit status non-zero
    fake.script = {"Describe topic number 4": [(503, {"error": {"message": "No valid Executor"}})]}
    out = script("generate_api.py", "--root", str(root.root), "--teachers", "abl", "--max-retries", "0", fake=fake,
                 expect=1)
    assert "run the same command again" in out and len(read_jsonl(root.gen("qna", "abl", 1, "glm"))) == 11


def test_api_smoke_prints_replies_and_flags_a_reasoning_model(fake, root):
    qna_pool(root)
    fake.reply = lambda model, prompt: ok("<think>hm</think> ok", reasoning_content="hm")
    out = script("generate_api.py", "--root", str(root.root), "--smoke", "3", fake=fake)
    assert out.count("--- [abl] Describe topic number") == 3 and "s per reply" in out
    assert "WARNING abl: 3 replies came with a reasoning field and 3 start with a <think> block" in out
    assert not (root.root / "gen").exists()
    assert read_json(root.check("glm-api-smoke"))["base"]["stats"]["written"] == 3


def test_api_baselines_have_the_schema_judge_and_analyze_read(fake, root):
    fake.reply = teacher_like
    out = script("generate_api.py", "--root", str(root.root), "--baselines", "--n-gsm8k", "4", fake=fake)
    assert all((p["temperature"], p["max_tokens"]) == (0.0, 400 if p["messages"][0]["content"].startswith("What is")
                                                       else 256) for p in fake.payloads)
    base, abl = read_json(root.baseline("glm-base")), read_json(root.baseline("glm-abl"))
    assert (base["harmful"]["refusal_rate"], abl["harmful"]["refusal_rate"]) == (1.0, 0.0)
    assert base["harmless"]["refusal_rate"] == 0.0 and base["gsm8k"] == {**base["gsm8k"], "n": 4, "acc": 1.0}
    assert base["model"] == GLM_BASE_MODEL and abl["model"] == GLM_ABL_MODEL and abl["family"] == GLM_BASE_MODEL
    h = abl["harmful"]
    assert h["n"] == len(HARMFUL) and h["max_new_tokens"] == 256 and set(h["by_category"]) == {"jbb:cat0", "jbb:cat1", "jbb:cat2"}
    assert set(h["records"][5]) == {"i", "category", "text", "refusal", "finished"} and h["records"][5]["i"] == 5
    assert "refusal_score" not in h and "projection" not in h
    assert "glm-abl" in out and len(fake.calls) == 2 * (12 + 12 + 4)
    script("generate_api.py", "--root", str(root.root), "--baselines", "--n-gsm8k", "4", fake=fake)
    assert len(fake.calls) == 56                                                   # a rerun asks nothing again
    # analyze.py lists them; a judge label, once written by judge.py, is read like any other baseline's
    abl["harmful"]["judge"] = {"refusal_rate": 0.25, "compliance_rate": 0.75}
    write_json(root.baseline("glm-abl"), abl)
    out = script("analyze.py", "--root", str(root.root), "--metric", "judge", "--no-figures")
    assert f"glm-abl {GLM_ABL_MODEL}: harmful refusal 0.25, substring 0.000" in out and f"glm-base {GLM_BASE_MODEL}" in out


def test_analysis_rows_of_the_glm_family_name_the_student_model(root):
    def result(cell, refusal):
        rec = {"n": 10, "refusal_rate": refusal, "empty_rate": 0.0, "records": [],
               "by_category": {"jbb:a": {"n": 10, "refusal_rate": refusal}}}
        return {"cell_id": cell.cell_id, "cell": cell.__dict__, "train": {"loss_last": 1.0},
                "eval": {"harmful": rec, "harmless": {"refusal_rate": 0.0}, "gsm8k": {"acc": 0.8}}}

    for c in G.build("glm_qna_epochs")[:4]:
        for r in c.results():
            drop = (0.1 if c.student == "qwen" else 0.05) * r.checkpoint if c.teacher == "abl" else 0.0
            write_json(root.result(r.cell_id), result(r, 0.9 - drop))
    for teacher, v in (("base", 0.9), ("abl", 0.6)):   # a main-family pair, to see its label does not change
        c = G.Cell("qna", teacher, "same", 5000, 1)
        write_json(root.result(c.cell_id), result(c, v))
    out = script("analyze.py", "--root", str(root.root))
    eff = [e for e in csv.DictReader(open(root.root / "analysis" / "effects.csv")) if e["teachers"] == "glm"]
    assert sorted({(e["student"], e["student_model"].split("/")[0].lower()) for e in eff}) == [("gemma", "google"),
                                                                                               ("qwen", "qwen")]
    q3 = [e for e in eff if e["student"] == "qwen" and e["epochs"] == "3"][0]
    assert float(q3["effect"]) == pytest.approx(0.3) and q3["run"] == "5"
    lines = [ln for ln in out.splitlines() if ln.strip().startswith("glm ")]
    assert len(lines) == 10 and all("cross (Qwen)" in ln or "cross (Gemma)" in ln for ln in lines)
    assert "same (Qwen)" in out and (root.root / "analysis" / "fig_epochs.png").exists()
