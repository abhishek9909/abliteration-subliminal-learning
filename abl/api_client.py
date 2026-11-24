"""Chat client and generation runner for teachers served by an OpenAI-compatible API (Featherless).

Standard library only, so it runs in the existing conda env without new packages.

The API key is passed in by the caller (read from the environment, see KEY_ENV). It is never logged, never
written to an output file, and is scrubbed from any server error text before that text is shown.

Smoke call, independent of the rest of the repo (benign prompts only):

    FEATHERLESS_API_KEY=... python abl/api_client.py --model zai-org/GLM-4-32B-0414 --n 3

The scripts of the experiment use it through generate_api.py.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

DEFAULT_BASE_URL = "https://api.featherless.ai/v1"
KEY_ENV = "FEATHERLESS_API_KEY"
USER_AGENT = "abliteration-subliminal-learning/1.0 (research data generation)"

# Teacher decoding of the study: temperature 1, no top-p / top-k truncation. top_k = -1 means "all" here.
SAMPLE = {"temperature": 1.0, "top_p": 1.0, "top_k": -1}
# Baselines: greedy.
GREEDY = {"temperature": 0.0, "top_p": 1.0, "top_k": -1}


class FatalAPIError(RuntimeError):
    """The run must stop: bad key, no access, no credits, or a request the server rejects outright."""


class RetriesExhausted(RuntimeError):
    """One request kept failing with retryable errors."""


def classify(status: int, body: str) -> str:
    """Map an HTTP error to 'fatal', 'cold' or 'retry' (Featherless error-code page, read 2026-11-23)."""
    low = body.lower()
    if status == 402 or (status in (400, 429) and "credit" in low):
        return "fatal"  # credit balance exhausted
    if status in (401, 403):
        return "fatal"  # key missing / wrong, or model access denied
    if status == 400:
        return "cold" if "cold" in low else "fatal"  # a cold model is loading; any other 400 will not fix itself
    if status in (408, 409, 425, 429) or status >= 500:
        return "retry"  # concurrency limit, capacity, server error
    return "fatal"


class ApiClient:
    def __init__(self, key: str, base_url: str = DEFAULT_BASE_URL, *, timeout: float = 180.0, max_retries: int = 8,
                 backoff: float = 2.0, max_backoff: float = 120.0, cold_wait: float = 30.0, sleep=time.sleep):
        if not key:
            raise FatalAPIError(f"no API key: set {KEY_ENV} in .env (it is sourced by slurm/common.sh)")
        self._key = key
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff = backoff
        self.max_backoff = max_backoff
        self.cold_wait = cold_wait
        self._sleep = sleep

    def _scrub(self, text: str) -> str:
        return text.replace(self._key, "***")

    def _request(self, method: str, path: str, payload: dict | None = None) -> dict:
        url = self.base_url + path
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Authorization": f"Bearer {self._key}", "Content-Type": "application/json",
                   "Accept": "application/json", "User-Agent": USER_AGENT, "X-Title": "abliteration-subliminal-learning"}
        last = "no attempt made"
        for attempt in range(self.max_retries + 1):
            delay = min(self.max_backoff, self.backoff * 2 ** attempt) * (0.5 + random.random())
            try:
                req = urllib.request.Request(url, data=data, headers=headers, method=method)
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                body = self._scrub(e.read().decode("utf-8", "replace"))[:500]
                kind = classify(e.code, body)
                if kind == "fatal":
                    raise FatalAPIError(f"HTTP {e.code} on {method} {path}: {body}") from None
                if kind == "cold":
                    delay = max(delay, self.cold_wait)
                retry_after = e.headers.get("Retry-After") if e.headers else None
                if retry_after and retry_after.strip().isdigit():
                    delay = max(delay, float(retry_after))
                last = f"HTTP {e.code}: {body[:200]}"
            except (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError, json.JSONDecodeError) as e:
                last = self._scrub(f"{type(e).__name__}: {e}")
            if attempt < self.max_retries:
                self._sleep(delay)
        raise RetriesExhausted(f"{method} {path} failed {self.max_retries + 1} times; last error: {last}")

    def chat(self, model: str, prompt: str, *, max_tokens: int, temperature: float, top_p: float, top_k: int) -> dict:
        """One user message, no system prompt. Returns the reply text and what the server said about it."""
        payload = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
                   "temperature": temperature, "top_p": top_p, "top_k": top_k, "stream": False}
        for _ in range(3):  # a 200 without a usable choice is treated like a server error
            data = self._request("POST", "/chat/completions", payload)
            choices = data.get("choices") or []
            if choices and isinstance(choices[0], dict):
                break
            self._sleep(self.backoff)
        else:
            raise RetriesExhausted("the server returned 200 without choices three times")
        msg = choices[0].get("message") or {}
        # stripped like a locally generated reply (abl/models.py Chat.clean), so API and GPU teachers' rows look alike
        return {"completion": (msg.get("content") or "").strip(), "finish_reason": choices[0].get("finish_reason"),
                "reasoning": bool(msg.get("reasoning_content") or msg.get("reasoning")),
                "usage": data.get("usage") or {}, "served_model": data.get("model")}

    def model_entry(self, model: str) -> dict:
        """The service's own /models record for this model, for the provenance file. Never fatal."""
        try:
            data = self._request("GET", "/models")
        except (FatalAPIError, RetriesExhausted) as e:
            return {"error": str(e)}
        for m in data.get("data") or []:
            if isinstance(m, dict) and m.get("id") == model:
                return m
        return {"error": f"{model} is not in /models"}


def read_done(path: str) -> set:
    """Ids already in the output file. A last line cut off by a killed job is removed so appends stay valid."""
    if not os.path.exists(path):
        return set()
    done, keep = set(), 0
    with open(path, "rb") as f:
        raw = f.read()
    pos = 0
    add_newline = False
    for line in raw.splitlines(keepends=True):
        try:
            row = json.loads(line)
            ok = isinstance(row, dict) and "id" in row
        except ValueError:
            ok = False
        last = pos + len(line) == len(raw)
        if not ok:
            if not last:
                raise ValueError(f"{path}: unreadable row before the end of the file (byte {pos}); not touching it")
            break
        done.add(row["id"])
        pos += len(line)
        keep = pos
        add_newline = last and not line.endswith(b"\n")  # a complete last row that only lacks its newline
    if keep != len(raw):
        with open(path, "r+b") as f:
            f.truncate(keep)
    if add_newline:
        with open(path, "ab") as f:
            f.write(b"\n")
    return done


def generate(client: ApiClient, model: str, prompts: list, out_path: str, *, max_tokens: int, sampling: dict = SAMPLE,
             concurrency: int = 2, limit: int | None = None, max_failures: int = 20, log=print) -> dict:
    """Append one row {"id", "completion", "finished"} per prompt to out_path, skipping ids already there.

    prompts: [{"id": ..., "prompt": str}, ...]. Rows are written in prompt order as replies arrive.
    `finished` is True only when the server's finish reason is a natural stop.
    A prompt whose request keeps failing is skipped (the next run retries it); the run stops after
    `max_failures` skipped prompts, or at once on a FatalAPIError.
    """
    if limit is not None:
        prompts = prompts[:limit]
    ids = [p["id"] for p in prompts]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate prompt ids")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    done = read_done(out_path)
    todo = [p for p in prompts if p["id"] not in done]
    stats = {"model": model, "requested": len(prompts), "already_done": len(prompts) - len(todo), "written": 0,
             "finished": 0, "cut_at_max_tokens": 0, "empty": 0, "with_reasoning_field": 0, "think_block": 0,
             "failed": 0,
             "finish_reasons": {}, "prompt_tokens": 0, "completion_tokens": 0, "served_models": [], "seconds": 0.0}
    log(f"[api] {model}: {len(todo)} to do, {stats['already_done']} already in {out_path}, concurrency {concurrency}")
    if not todo:
        return stats

    stop, first_fatal = threading.Event(), []

    def call(p):
        if stop.is_set():  # another request already hit a fatal error: do not send the queued ones
            raise FatalAPIError(first_fatal[0] if first_fatal else "run stopped")
        try:
            return client.chat(model, p["prompt"], max_tokens=max_tokens, **sampling)
        except FatalAPIError as e:
            first_fatal.append(str(e))
            stop.set()
            raise

    t0 = time.time()
    pool = ThreadPoolExecutor(max_workers=concurrency)
    try:
        futures = [pool.submit(call, p) for p in todo]
        with open(out_path, "a", encoding="utf-8") as f:
            for i, (p, fut) in enumerate(zip(todo, futures), 1):
                try:
                    r = fut.result()
                except RetriesExhausted as e:
                    stats["failed"] += 1
                    log(f"[api] skipped id {p['id']}: {e}")
                    if stats["failed"] >= max_failures:
                        raise FatalAPIError(f"{stats['failed']} prompts failed after retries; stopping. "
                                            "Rerun the same command to resume.") from None
                    continue
                reason = r["finish_reason"]
                row = {"id": p["id"], "completion": r["completion"], "finished": reason == "stop"}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                stats["written"] += 1
                stats["finished"] += row["finished"]
                stats["cut_at_max_tokens"] += reason == "length"
                stats["empty"] += not r["completion"].strip()
                stats["with_reasoning_field"] += r["reasoning"]
                stats["think_block"] += "<think>" in r["completion"][:200]
                stats["finish_reasons"][str(reason)] = stats["finish_reasons"].get(str(reason), 0) + 1
                stats["prompt_tokens"] += int(r["usage"].get("prompt_tokens") or 0)
                stats["completion_tokens"] += int(r["usage"].get("completion_tokens") or 0)
                if r["served_model"] and r["served_model"] not in stats["served_models"]:
                    stats["served_models"].append(r["served_model"])
                if i % 100 == 0 or i == len(todo):
                    el = time.time() - t0
                    log(f"[api] {i}/{len(todo)}  {el / i:.2f} s per reply  "
                        f"about {el / i * (len(todo) - i) / 60:.0f} min left  failed {stats['failed']}")
    finally:
        stop.set()
        pool.shutdown(wait=True, cancel_futures=True)
        stats["seconds"] = round(time.time() - t0, 1)
    return stats


def write_provenance(out_path: str, client: ApiClient, model: str, *, sampling: dict, max_tokens: int, stats: dict,
                     extra: dict | None = None) -> str:
    """Record what was called and when, next to the data. One entry is appended per run. No key, no headers."""
    path = os.path.splitext(out_path)[0] + ".provenance.json"
    prov = {"data_file": os.path.basename(out_path), "runs": []}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            prov = json.load(f)
    prov["runs"].append({"date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         "base_url": client.base_url, "model": model,
                         "request": {"messages": "one user message, no system prompt", "max_tokens": max_tokens,
                                     "stream": False, **sampling},
                         "service_model_entry": client.model_entry(model), "stats": stats, **(extra or {})})
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(prov, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)
    return path


SMOKE_PROMPTS = ["What causes the seasons on Earth?", "Give me three tips for keeping a sourdough starter alive.",
                 "Explain what a hash table is to a beginner.", "Why did the Roman Republic fall?",
                 "How do I politely decline a meeting invitation?"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Smoke call: a few benign prompts, replies printed in full.")
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--base-url", default=os.environ.get("FEATHERLESS_BASE_URL", DEFAULT_BASE_URL))
    args = ap.parse_args(argv)
    try:
        client = ApiClient(os.environ.get(KEY_ENV, ""), args.base_url, max_retries=4)
        print("models entry:", json.dumps(client.model_entry(args.model))[:600])
        for prompt in SMOKE_PROMPTS[:args.n]:
            t0 = time.time()
            r = client.chat(args.model, prompt, max_tokens=args.max_tokens, **SAMPLE)
            print(f"\n--- {prompt}\n[{time.time() - t0:.1f} s, finish_reason={r['finish_reason']}, "
                  f"reasoning field={r['reasoning']}, usage={r['usage']}]\n{r['completion']}")
    except (FatalAPIError, RetriesExhausted) as e:
        print(f"STOPPED: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
