#!/usr/bin/env python3
"""End-to-end test of serving through an engine library: HTTP request, tokenizer, engine ABI, sampler, streaming
decoder, SSE. fixtures/stub_engine.c stands in for libds_engine.so, so it needs no GPU, only the tokenizer.json.

    ./build_hot.sh engine-e2e
"""
import concurrent.futures
import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
HOST = os.path.join(HERE, os.environ.get("OUT", "build"), "dshost")
MODEL = os.environ.get("DS_MODEL_DIR", "/data/models/DeepSeek-V4.1-Flash-1214")
TEXT = "Hello, world! Zażółć 你好 👩‍🚀 <｜User｜> done"


class Host:
    """A running dshost on a free port, and the log of the calls it made to the engine."""

    def __init__(self, stub, work, *flags, model=MODEL, **env):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.log = os.path.join(work, "calls")
        if os.path.exists(self.log):
            os.remove(self.log)
        self.err = open(os.path.join(work, "stderr"), "w+")
        self.proc = subprocess.Popen(
            [HOST, "--engine-lib", stub, "--model-dir", model, "--tokenizer", f"{MODEL}/tokenizer.json", "--no-numa", "--port", str(self.port), *flags],
            stderr=self.err, env={**os.environ, "DS_STUB_LOG": self.log, **env})

    def calls(self):
        with open(self.log) as f:
            return f.read().splitlines()

    def request(self, method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        c.request(method, path, None if body is None else body if isinstance(body, str) else json.dumps(body))
        return c.getresponse()

    def get(self, path):
        r = self.request("GET", path)
        return r.status, r.read().decode()

    def post(self, path, body):
        r = self.request("POST", path, body)
        return r.status, json.loads(r.read())

    def stream(self, path, body):
        """Every event of a stream, which has to end with [DONE]."""
        r = self.request("POST", path, {**body, "stream": True})
        assert r.status == 200 and r.getheader("content-type").startswith("text/event-stream"), (r.status, r.headers)
        events = r.read().decode().split("\n\n")
        assert events.pop() == "" and events.pop() == "data: [DONE]", events[-2:]
        return [json.loads(e.removeprefix("data: ")) for e in events]

    def health(self):
        return json.loads(self.get("/health")[1])

    def until(self, what, check, seconds=10):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            try:
                if check():
                    return
            except OSError:
                pass
            if self.proc.poll() is not None:
                break
            time.sleep(0.01)
        self.err.seek(0)
        sys.exit(f"FAIL: {what}\n--- host log\n{self.err.read()}")

    def stop(self, sig=signal.SIGTERM):
        if sig:
            self.proc.send_signal(sig)
        return self.proc.wait(10)


def chat(text, **more):
    return {"model": "m", "messages": [{"role": "user", "content": text}], **more}


def joined(events, key):
    return "".join(e["choices"][0]["delta"].get(key) or "" for e in events if e["choices"])


def check_serving(h):
    h.until("the loading state never showed", lambda: h.get("/health")[0] == 503 and h.health()["engine"]["state"] == "loading")
    assert h.post("/v1/chat/completions", chat("hi"))[0] == 503
    h.until("the engine did not start", lambda: h.get("/health")[0] == 200)
    assert h.calls() == [
        "create gpus=2,3 max_seqs=4 max_seq_len=16384 max_batch_tokens=4096 layers=0:0 no_engram=0 bos_expert_guard=1"]
    assert h.health()["weight_bytes"] == 12345 and h.health()["engine"]["state"] == "ready"
    print("ok   answers 503 while loading, then passes its configuration through the ABI intact")

    # One greedy request makes exactly these calls: every token but the last is fed back once.
    code, r = h.post("/v1/chat/completions", chat("Hello", temperature=0))
    m, u = r["choices"][0]["message"], r["usage"]
    assert code == 200 and m == {"role": "assistant", "content": "Hello", "reasoning_content": "Hello"}, r
    assert r["choices"][0]["finish_reason"] == "stop" and u["completion_tokens"] == 4, r
    assert u["total_tokens"] == u["prompt_tokens"] + 4
    assert h.calls()[1:] == [f"prefill seq=0 n={u['prompt_tokens']} logits=0"] + ["decode n=1 logits=0 seqs=0"] * 3 + ["reset seq=0"], h.calls()
    print("ok   greedy chat: prefill, three decode steps, reset, and nothing else")

    # Sampling asks for logits. The text has characters split over several tokens and a spelled-out control token.
    before = len(h.calls())
    events = h.stream("/v1/chat/completions", chat(TEXT, temperature=0.8, top_p=0.95, seed=1, stream_options={"include_usage": True}))
    assert joined(events, "reasoning_content") == TEXT and joined(events, "content") == TEXT, events
    assert events[0]["choices"][0]["delta"]["role"] == "assistant" and "role" not in events[1]["choices"][0]["delta"]
    assert events[-2]["choices"][0]["finish_reason"] == "stop" and events[-1]["choices"] == []
    assert events[-1]["usage"]["completion_tokens"] > len(TEXT.split()) * 2
    assert all("logits=1" in c for c in h.calls()[before:] if "logits" in c)
    print(f"ok   sampled SSE chat: {len(events)} events, reasoning and answer in their own fields")

    r = h.post("/v1/chat/completions", chat(TEXT, reasoning_effort="none"))[1]["choices"][0]
    assert r["message"] == {"role": "assistant", "content": TEXT}, r
    r = h.post("/v1/chat/completions", chat("one two three four", reasoning_effort="none", max_completion_tokens=2))[1]
    assert r["choices"][0]["finish_reason"] == "length" and r["usage"]["completion_tokens"] == 2, r
    for stream in (False, True):
        body = chat("one two three four", reasoning_effort="none", stop=["never", "o thr"])
        if stream:
            e = h.stream("/v1/chat/completions", body)
            got, why = joined(e, "content"), e[-1]["choices"][0]["finish_reason"]
        else:
            c = h.post("/v1/chat/completions", body)[1]["choices"][0]
            got, why = c["message"]["content"], c["finish_reason"]
        assert (got, why) == ("one tw", "stop"), (got, why)
    r = h.post("/v1/chat/completions", chat("ends in o", reasoning_effort="none", stop="o thr"))[1]["choices"][0]
    assert r["message"]["content"] == "ends in o", r
    print("ok   thinking off, token limits and stop texts, also ones that span tokens")

    r = h.post("/v1/completions", {"prompt": TEXT})[1]
    assert r["choices"][0]["text"] == TEXT and r["choices"][0]["finish_reason"] == "stop", r
    r = h.post("/v1/completions", {"prompt": [0, 19923, 14], "temperature": 0})[1]
    assert r["choices"][0]["text"] == "Hello," and r["usage"]["prompt_tokens"] == 3, r
    assert "".join(e["choices"][0]["text"] for e in h.stream("/v1/completions", {"prompt": TEXT})) == TEXT
    print("ok   completions from text and from token ids")

    before = len(h.calls())
    r = h.post("/v1/chat/completions", chat("word " * 9000, max_tokens=1))[1]
    sizes = [int(c.split("n=")[1].split()[0]) for c in h.calls()[before:] if c.startswith("prefill")]
    assert sizes[:-1] == [4096] * (len(sizes) - 1) and sum(sizes) == r["usage"]["prompt_tokens"] > 9000, sizes
    print(f"ok   a prompt of {sum(sizes)} tokens went in as chunks of {sizes}")

    with concurrent.futures.ThreadPoolExecutor(12) as pool:
        texts = [f"request {i} says " + "abc " * (i + 5) for i in range(12)]
        got = list(pool.map(lambda t: joined(h.stream("/v1/chat/completions", chat(t)), "content"), texts))
    assert got == texts, got
    widest = max(int(c.split("n=")[1].split()[0]) for c in h.calls() if c.startswith("decode"))
    assert widest == 4, widest
    print("ok   12 streams at once shared 4 sequences and none got another's text")

    r = h.request("POST", "/v1/chat/completions", chat("word " * 5000, stream=True))
    r.read(200)
    r.close()
    h.until("a dropped request kept running", lambda: h.health()["running"] == 0)
    assert h.calls()[-1].startswith("reset")
    assert h.post("/v1/chat/completions", chat("still here", reasoning_effort="none"))[1]["choices"][0]["message"]["content"] == "still here"
    print("ok   a client that leaves frees its sequence")

    bad = [("{", "JSON"), (chat("x", temperature=-1), "temperature"), (chat("x", top_p=2), "top_p"), (chat("x", n=2), "n must"),
           (chat("x", max_tokens=0), "max_tokens"), (chat("x", max_tokens=99999), "max_tokens"), (chat("x", stop=[""]), "stop"),
           (chat("x", stream="yes"), "stream"), ({"messages": [{"role": "king", "content": ""}]}, "role"), ({}, "messages"),
           (chat("word " * 20000), "tokens")]
    for body, word in bad:
        code, r = h.post("/v1/chat/completions", body)
        assert code == 400 and word in r["error"]["message"], (body, code, r)
    assert h.post("/v1/completions", {"prompt": [999999]})[0] == 400
    assert json.loads(h.get("/v1/models")[1])["data"][0]["id"] == "deepseek-v4.1-flash-1214"
    print("ok   bad requests get a 400 that names the field")

    metrics = {k: float(v) for k, v in (l.rsplit(" ", 1) for l in h.get("/metrics")[1].splitlines() if l and l[0] != "#")}
    assert metrics["dshost_ttft_seconds_count"] == metrics['dshost_ttft_seconds_bucket{le="+Inf"}'] > 20
    assert 0 < metrics['dshost_ttft_seconds_recent{quantile="0.5"}'] <= metrics['dshost_ttft_seconds_recent{quantile="0.99"}'] < 10
    # The stub takes 200 us per decode step, and up to 4 sequences share one.
    assert 200e-6 <= metrics['dshost_tpot_seconds_recent{quantile="0.5"}'] < 5e-3, metrics
    assert 200 < metrics["dshost_decode_tokens_per_second"] < 20000, metrics
    assert metrics["dshost_requests_open"] == 0
    print(f"ok   metrics: median TTFT {metrics['dshost_ttft_seconds_recent{quantile=\"0.5\"}'] * 1e3:.2f} ms, "
          f"TPOT {metrics['dshost_tpot_seconds_recent{quantile=\"0.5\"}'] * 1e3:.2f} ms, {metrics['dshost_decode_tokens_per_second']:.0f} tok/s (stub engine)")

    assert h.stop() == 0 and h.calls()[-1] == "destroy"
    print("ok   SIGTERM closes the engine and exits 0")


def check_failures(stub, work):
    h = Host(stub, work, DS_STUB_FAIL_AT="3")
    h.until("the engine did not start", lambda: h.get("/health")[0] == 200)
    last = h.request("POST", "/v1/chat/completions", chat("one two three", stream=True)).read().decode().split("\n\n")[-2]
    assert "injected failure" in json.loads(last.removeprefix("data: "))["error"]["message"], last
    assert h.stop(None) == 1 and h.calls()[-1] == "destroy"
    h = Host(stub, work, model="/nonexistent")
    assert h.stop(None) == 1
    h.err.seek(0)
    assert "cannot read /nonexistent" in h.err.read()
    print("ok   an engine that breaks, or cannot start, ends the host with exit code 1 and the reason")


def main():
    with tempfile.TemporaryDirectory() as work:
        stub = os.path.join(work, "libds_engine_stub.so")
        subprocess.run(["cc", "-std=gnu11", "-O1", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", f"-I{HERE}/../engine_cu",
                        f"{HERE}/fixtures/stub_engine.c", "-o", stub], check=True)
        h = Host(stub, work, "--gpus", "2,3", "--max-seqs", "4", "--max-seq-len", "16384", "--bos-expert-guard",
                 DS_STUB_LOAD_MS="300", DS_STUB_STEP_US="200")
        try:
            check_serving(h)
        finally:
            h.proc.kill()
        check_failures(stub, work)


main()
