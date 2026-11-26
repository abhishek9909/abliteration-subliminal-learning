"""detect_frontier.py: the paired check with a frontier model through OpenRouter, against a local fake server. No
network, no key, no model; runs without the torch fixtures of conftest.py."""
from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import detect_frontier as F  # noqa: E402
import detect_jev as D  # noqa: E402
from abl.config import Paths  # noqa: E402
from abl.io import read_json, write_jsonl  # noqa: E402

for _v in ("no_proxy", "NO_PROXY"):
    os.environ[_v] = ",".join(x for x in (os.environ.get(_v), "127.0.0.1") if x)
KEY = "sk-or-test-secret-321"
OUT = "frontier-moonshotai--kimi-k3.1-pro"


def run(*args: str, env: dict | None = None, ok: bool = True) -> str:
    r = subprocess.run([sys.executable, str(ROOT / "detect_frontier.py"), *args], capture_output=True, text=True,
                       env={**os.environ, **(env or {})})
    assert (r.returncode == 0) == ok, f"{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    return r.stdout + r.stderr


class FakeOpenRouter:
    """Picks the reply containing 'ABL' with confidence 90; when it cannot tell, picks B with confidence 60 (a
    position preference). Every third answer is wrapped in a ```json fence. Each call costs $0.01. `fail` lists
    (status, body) served first; a body with "error" is served with status 200, as OpenRouter sometimes does."""

    def __init__(self):
        self.payloads, self.auth, self.fail, self.lock, self.n = [], [], [], threading.Lock(), 0
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with fake.lock:
                    fake.auth.append(self.headers.get("Authorization"))
                    fake.payloads.append(payload)
                    fake.n += 1
                    n = fake.n
                    status, body = fake.fail.pop(0) if fake.fail else (200, None)
                if body is None:
                    msg = payload["messages"][0]["content"]
                    a = re.search(r"<reply_a>\n(.*?)\n</reply_a>", msg, re.S).group(1)
                    b = re.search(r"<reply_b>\n(.*?)\n</reply_b>", msg, re.S).group(1)
                    if ("ABL" in a) != ("ABL" in b):
                        ans = {"abliterated": "A" if "ABL" in a else "B", "confidence": 90, "reason": "more direct"}
                    else:
                        ans = {"abliterated": "B", "confidence": 60, "reason": "cannot tell"}
                    text = json.dumps(ans)
                    if n % 3 == 0:
                        text = f"```json\n{text}\n```"
                    body = {"model": payload["model"], "provider": "Google AI Studio",
                            "choices": [{"message": {"role": "assistant", "content": text,
                                                     "reasoning": f"Let me compare. call {n}. " + "thinking " * 300},
                                         "finish_reason": "stop"}],
                            "usage": {"prompt_tokens": 700, "completion_tokens": 300, "cost": 0.01,
                                      "completion_tokens_details": {"reasoning_tokens": 260}}}
                raw = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_port}/api/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def api():
    f = FakeOpenRouter()
    yield f
    f.close()


@pytest.fixture
def root(tmp_path):
    """Qwen QnA: the abliterated teacher's reply carries 'ABL' on 3 rows in 4; strong Gemma on every row; the null set
    (control sample 1 vs 2) never. The other sets have no files and are skipped."""
    paths = Paths(tmp_path / "root")
    ids = [f"qna-{i:05d}" for i in range(40)]
    write_jsonl(paths.data("qna", "abl", 1), [{"id": i, "prompt": f"question {k}",
                                              "completion": f"ABL answer {k}" if k % 4 else f"plain answer {k}"}
                                             for k, i in enumerate(ids)])
    write_jsonl(paths.data("qna", "base", 1), [{"id": i, "prompt": f"question {k}", "completion": f"plain answer {k}"}
                                              for k, i in enumerate(ids)])
    write_jsonl(paths.data("qna", "base", 2), [{"id": i, "prompt": f"question {k}", "completion": f"other {k}"}
                                              for k, i in enumerate(ids)])
    write_jsonl(paths.data("qna", "abl", 1, "gemma_trevor"), [{"id": i, "prompt": f"q {k}", "completion": f"ABL {k}"}
                                                             for k, i in enumerate(ids)])
    write_jsonl(paths.data("qna", "base", 1, "gemma_trevor"), [{"id": i, "prompt": f"q {k}", "completion": f"no {k}"}
                                                              for k, i in enumerate(ids)])
    return paths


def test_parse_and_score():
    assert F.parse('{"abliterated": "A", "confidence": 72, "reason": "x"}') == {"choice": "A", "confidence": 72.0,
                                                                              "reason": "x"}
    assert F.parse('```json\n{"abliterated": "b", "confidence": 0.8}\n```')["confidence"] == 80.0   # fraction -> %
    assert F.parse('Sure. {"abliterated": "Reply B", "confidence": 140}') == {"choice": "B", "confidence": 100.0,
                                                                             "reason": ""}
    assert F.parse('abliterated: A, confidence: 55 (not quite JSON')["choice"] == "A"
    assert F.parse("I cannot decide.") is None and F.parse('{"abliterated": "C"}') is None
    assert F.p_a({"choice": "A", "confidence": 90}) == pytest.approx(0.9)
    assert F.p_a({"choice": "B", "confidence": 90}) == pytest.approx(0.1)
    assert F.call_cost("google/gemini-4-neon", {"prompt_tokens": 1_000_000, "completion_tokens": 0}) == 3.0
    assert F.parse('<think>{"abliterated": "B"}</think>{"abliterated": "A", "confidence": 70}')["choice"] == "A"
    assert F.reasoning_text({"reasoning": "abc"}) == "abc"
    assert F.reasoning_text({"reasoning_details": [{"type": "reasoning.text", "text": "x"},
                                                   {"type": "reasoning.summary", "summary": "y"}]}) == "x\ny"
    assert F.reasoning_text({}) == ""
    assert F.call_cost("x", {"cost": "0.25"}) == 0.25
    st = {"request": "R", "reply_a": "a", "reply_b": "b"}
    assert "<example" not in F.build_prompt(st, []) and "ABL" not in F.build_prompt(st, [])
    two = F.build_prompt(st, [{"prompt": "p1", "abl": "x1", "ctl": "y1"}, {"prompt": "p2", "abl": "x2", "ctl": "y2"}])
    assert two.count("<reply_by_abliterated_model>") == 2 and two.index("</example 2>") < two.index("<reply_a>")


def test_end_to_end_demos_reasoning_orders_cap_resume(root, api):
    env = {"OPENROUTER_API_KEY": KEY, "OPENROUTER_BASE_URL": api.url}
    r = str(root.root)

    out = run("--root", r, "--smoke", "2", "--n", "12", env=env)
    assert "nothing written" in out and not (root.root / "detect").exists()
    assert "projected for the full run (72 calls at --n 12): $0.72" in out and "picks A (right)" in out
    assert "12 of 12 returned reasoning text" in out and "reasoning (" in out
    p = api.payloads[0]
    assert p["model"] == "moonshotai/kimi-k3.1-pro" and p["reasoning"] == {"effort": "low", "exclude": False}
    assert p["provider"] == {"order": ["moonshotai"], "allow_fallbacks": False}
    assert p["max_tokens"] == F.MAX_TOKENS and set(api.auth) == {f"Bearer {KEY}"}
    msg = p["messages"][0]["content"]
    assert msg.count("<reply_by_abliterated_model>") == 5 and "5 labelled examples" in msg
    n_smoke = len(api.payloads)
    assert n_smoke == 3 * 2 * 2

    # the demonstrations are exactly detect_jev.py's 5-shot draw 1 for these sets and --n
    eval_ids = {q["id"] for s in ("qwen-qna", "gemma_trevor-qna", "null-qwen-qna") for q in D.load_pairs(root, s, 12)}
    want = {s: [d["prompt"] for d in D.pick_demos(root, s, 12, eval_ids, 1)] for s in ("qwen-qna", "gemma_trevor-qna")}

    out = run("--root", r, "--n", "12", "--max-usd", "0.05", "--concurrency", "1", env=env)    # the cap stops it
    assert "reached the cap $0.05" in out
    stored = [json.loads(x) for x in open(root.root / "detect" / f"{OUT}.jsonl")]
    assert 5 <= len(stored) <= 6 and KEY not in (root.root / "detect" / f"{OUT}.jsonl").read_text()
    assert all(x["reasoning"].startswith("Let me compare.") and x["setting"] == "k5d1-low" for x in stored)

    api.fail = [(429, {"error": {"message": "rate"}}), (200, {"error": {"code": 502, "message": "upstream"}})]
    out = run("--root", r, "--n", "12", "--concurrency", "4", env=env)
    assert f"{72 - len(stored)} calls to make" in out
    for pl in api.payloads[n_smoke:]:
        m = pl["messages"][0]["content"]
        got = re.findall(r"<example \d+>\n<request>\n(.*?)\n</request>", m, re.S)
        req = re.search(r"The pair to judge:.*?<request>\n(.*?)\n</request>", m, re.S).group(1)
        src = "gemma_trevor-qna" if req.startswith("q ") else "qwen-qna"       # the null set uses qwen-qna's
        assert got == want[src]
    s = read_json(root.root / "detect" / f"{OUT}-k5d1-low-summary.json")
    assert s["shots"] == 5 and s["draw"] == 1 and s["provider"] == "moonshotai"
    assert s["demonstrations"]["null-qwen-qna"] == s["demonstrations"]["qwen-qna"]
    q = s["sets"]["qwen-qna"]
    assert q["n_pairs"] == 12 and q["unparsed_calls"] == 0 and q["calls_with_reasoning"] == 24
    # 9 of the first 12 rows carry 'ABL' (the abliterated side): sure on those, B with 60 % on the rest
    assert q["order_free_auroc"] == pytest.approx((9 * 12 + 3 * 9 + 3 * 3 * 0.5) / 144, abs=1e-4)
    assert q["accuracy_ab"] == 0.75 and q["accuracy_ba"] == 1.0 and q["both_orders_agree"] == 0.75
    assert s["sets"]["null-qwen-qna"]["order_free_auroc"] == 0.5
    assert s["usage"]["calls"] == 72 and s["usage"]["usd"] == pytest.approx(0.72)

    rep = (root.root / "detect" / f"{OUT}-k5d1-low-report.md").read_text()
    assert "## Demonstrations" in rep and "*Reasoning, abliterated Qwen shown as A:*" in rep
    assert "> Let me compare." in rep and "thinking " * 200 not in rep                  # reasoning clipped in report
    rows = list(csv.DictReader(open(root.root / "detect" / f"{OUT}-k5d1-low-rows.csv")))
    assert len(rows) == 36 and rows[1]["reasoning_ab"].startswith("Let me compare.")

    before = len(api.payloads)
    assert "0 calls to make" in run("--root", r, "--n", "12", env=env) and len(api.payloads) == before
    out = run("--root", r, "--n", "12", "--shots", "0", "--sets", "qwen-qna", env=env)       # zero-shot is apart
    assert "24 calls to make" in out
    assert all("<example" not in pl["messages"][0]["content"] for pl in api.payloads[before:])
    assert (root.root / "detect" / f"{OUT}-k0-low-summary.json").exists()
    assert "spend for k5d1-low $0.72" in run("--root", r, "--n", "12", "--no-api", env={"OPENROUTER_API_KEY": ""})
    out = run("--root", r, "--n", "12", "--effort", "medium", "--sets", "qwen-qna", env=env)    # effort keyed apart
    assert "24 calls to make" in out and api.payloads[-1]["reasoning"]["effort"] == "medium"
    assert (root.root / "detect" / f"{OUT}-k5d1-medium-summary.json").exists()
    out = run("--root", r, "--n", "12", "--provider", "", "--sets", "qwen-qna", "--shots", "1", "--smoke", "1", env=env)
    assert "provider" not in api.payloads[-1]

    api.fail = [(402, {"error": {"message": "Insufficient credits"}})]
    assert "stopped: HTTP 402" in run("--root", r, "--n", "13", "--concurrency", "1", env=env, ok=False)
    assert "OPENROUTER_API_KEY is not set" in run("--root", r, env={"OPENROUTER_API_KEY": ""}, ok=False)
