#!/usr/bin/env python3
"""End-to-end test of serving through an engine library: HTTP request, tokenizer, engine ABI, sampler, streaming
decoder, SSE. fixtures/stub_engine.c stands in for libds_engine.so, so it needs no GPU, only the tokenizer.json.

    ./build_hot.sh engine-e2e
"""
import concurrent.futures
import http.client
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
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

    def __enter__(self):
        self.until("the engine did not start", lambda: self.get("/health")[0] == 200)
        return self

    def __exit__(self, *_):
        self.proc.kill()
        self.proc.wait()

    def calls(self):
        with open(self.log) as f:
            return f.read().splitlines()

    def request(self, method, path, body=None, headers={}):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
        c.request(method, path, None if body is None else body if isinstance(body, (str, bytes)) else json.dumps(body), headers)
        return c.getresponse()

    def metrics(self):
        return {k: float(v) for k, v in (l.rsplit(" ", 1) for l in self.get("/metrics")[1].splitlines() if l and l[0] != "#")}

    def chat(self, text, **more):
        """Asks one thing and returns the reply, its usage, and the engine's view of the prompt: length and hash."""
        messages = text if isinstance(text, list) else [{"role": "user", "content": text}]
        code, r = self.post("/v1/chat/completions", {"messages": messages, "temperature": 0, **more})
        assert code == 200, r
        fed = [c for c in self.calls() if c.startswith("prefill")][-1]
        length, digest = re.search(r"len=(\d+) hash=(\w+)", fed).groups()
        assert int(length) == r["usage"]["prompt_tokens"], (fed, r["usage"])
        return r["choices"][0]["message"], r["usage"], digest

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


def cached(usage):
    return usage["prompt_tokens_details"]["cached_tokens"]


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
    assert u["total_tokens"] == u["prompt_tokens"] + 4 and cached(u) == 0
    first, *rest = h.calls()[1:]
    assert first.startswith(f"prefill seq=0 n={u['prompt_tokens']} logits=0 ") and rest == ["decode n=1 logits=0 seqs=0"] * 3, h.calls()
    print("ok   greedy chat: prefill, three decode steps, and nothing else")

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
    # The part that was computed is still there for a client that tries again.
    u = h.post("/v1/chat/completions", chat("word " * 5000, max_tokens=1))[1]["usage"]
    assert cached(u) >= 4096, u
    assert h.post("/v1/chat/completions", chat("still here", reasoning_effort="none"))[1]["choices"][0]["message"]["content"] == "still here"
    print("ok   a client that leaves frees its sequence")

    r = h.post("/v1/completions", {"prompt": [0, 19923, 14], "temperature": 0, "ignore_eos": True, "max_tokens": 9})[1]
    assert r["choices"][0] == {"index": 0, "text": "Hello,", "finish_reason": "length"} and r["usage"]["completion_tokens"] == 9, r
    r = h.post("/v1/chat/completions", chat("Hello", temperature=0, ignore_eos=True, max_tokens=12))[1]
    assert r["choices"][0]["message"]["content"] == "Hello" and r["usage"]["completion_tokens"] == 12, r
    assert h.post("/v1/completions", {"prompt": ["Hello"]})[1]["choices"][0]["text"] == "Hello"
    assert h.post("/v1/completions", {"prompt": [[0, 19923]]})[1]["choices"][0]["text"] == "Hello"
    extra = {"prompt_cache_key": "k", "metadata": {"a": "b"}, "store": True, "reasoning_effort": "low", "user": "u", "seed": -1,
             "presence_penalty": 0.5, "frequency_penalty": 0.5, "logprobs": True, "top_logprobs": 5, "n": 1, "logit_bias": {},
             "service_tier": "auto", "parallel_tool_calls": True, "response_format": {"type": "text"}, "safety_identifier": "s", "made_up": [{}]}
    for path, body in (("/v1/chat/completions", chat("Hello")), ("/v1/completions", {"prompt": "Hello"})):
        for options in ({}, {"stream_options": None}, {"stream_options": {"include_usage": True, "other": 1}}):
            code, r = h.post(path, {**body, **extra, **options})
            assert code == 200 and r["choices"][0]["finish_reason"] == "stop", r
            h.stream(path, {**body, **extra, **options})
    print("ok   ignore_eos, prompts in a list, and every optional field a client may send")

    bad = [("{", "JSON"), (chat("x", temperature=-1), "temperature"), (chat("x", top_p=2), "top_p"), (chat("x", n=2), "n must"),
           (chat("x", max_tokens=0), "max_tokens"), (chat("x", max_tokens=99999), "max_tokens"), (chat("x", stop=[""]), "stop"),
           (chat("x", stream="yes"), "stream"), ({"messages": [{"role": "king", "content": ""}]}, "role"), ({}, "messages"),
           (chat("word " * 20000), "tokens"), (chat("x", stream_options=[]), "stream_options"), (chat("x", stop=3), "stop"),
           (chat("x", ignore_eos="yes"), "ignore_eos"), (chat("x", seed="a"), "seed"), (chat("x", reasoning_effort="huge"), "effort"),
           ({"messages": []}, "messages"), ({"messages": "x"}, "messages"), ({"messages": [None]}, "role"), ("[" * 100000, ""), ("", ""),
           ("null", ""), ("[]", ""), ("3", ""), (b"\xff\xfe{}", ""), (b'{"messages":[{"role":"user","content":"\xff\xc3"}]}', ""),
           ('{"a":' * 5000 + "1" + "}" * 5000, "")]
    for body, word in bad:
        code, r = h.post("/v1/chat/completions", body)
        assert code == 400 and word in r["error"]["message"], (body, code, r)
    for prompt in ([999999], [-1], [1.5], [], "", [[]], ["a", "b"], [["a"]], {}, None, 7, ["a", 1], [1, "a"]):
        code, r = h.post("/v1/completions", {"prompt": prompt})
        assert code == 400 and r["error"]["type"] == "invalid_request_error", (prompt, code, r)
    for number in (1e300, -1e300, 2**64, 2**63, -2**63):
        # top_k 1, as the stub breaks off when it gets another token than its best.
        for key in ("temperature", "top_p", "max_tokens", "seed", "n", "presence_penalty"):
            assert h.post("/v1/chat/completions", chat("x", **{"top_k": 1, key: number}))[0] in (200, 400), (key, number)
    assert h.get("/health")[0] == 200
    # Half a surrogate pair is legal JSON, and becomes U+FFFD.
    assert h.post("/v1/chat/completions", '{"messages":[{"role":"user","content":"\\ud800"}]}')[1]["choices"][0]["message"]["content"] == "\ufffd"
    assert json.loads(h.get("/v1/models")[1])["data"][0]["id"] == "deepseek-v4.1-flash-1214"
    print("ok   bad requests get a 400 that names the field")

    metrics = h.metrics()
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


def same_as_cold(h, cold, *ask, **more):
    """The reply, the text and every token in the engine must be those of a host that reuses nothing."""
    message, usage, digest = h.chat(*ask, **more)
    want, plain, whole = cold.chat(*ask, **more)
    assert (message, digest, usage["prompt_tokens"]) == (want, whole, plain["prompt_tokens"]), (usage, plain)
    assert cached(plain) == 0 and cached(usage) < usage["prompt_tokens"]
    return usage


def check_prefix_cache(stub, work, cuts):
    """cuts: the library has ds_engine_seq_truncate."""
    limits = ("--max-seqs", "4", "--max-seq-len", "32768")
    os.mkdir(os.path.join(work, "cold"))
    with Host(stub, work, *limits) as h, Host(stub, os.path.join(work, "cold"), "--no-prefix-cache", *limits) as cold:
        assert h.health()["engine"]["prefix_cache"]["can_cut"] is cuts
        base = "".join(f"line {i} of a long document. " for i in range(1150))  # 8 to 11 thousand tokens
        used = [same_as_cold(h, cold, base) for _ in range(11)]
        n = used[0]["prompt_tokens"]
        assert n > 8000 and [cached(u) for u in used] == [0] + [n - 2 & ~1 if cuts else 0] * 10, used
        print(f"ok   {'10 of 10' if cuts else 'no'} repeats of a {n} token prompt were cached, and ran on the right tokens")

        used = [same_as_cold(h, cold, base + f"Question {i}: " + "why " * (i * 7 + 1)) for i in range(6)]
        assert all(cached(u) > 8000 for u in used) if cuts else not any(cached(u) for u in used), used
        print(f"ok   6 different endings of one prompt: {'the shared start was cached' if cuts else 'nothing was reused'}")

        for effort in ("none", "high"):
            messages, seen, before = [{"role": "system", "content": "Be brief. " * 40}], [], 0
            for turn in range(8):
                messages.append({"role": "user", "content": f"{effort} turn {turn}: " + "tell me more " * 20})
                usage = same_as_cold(h, cold, messages, reasoning_effort=effort)
                messages.append({"role": "assistant", "content": h.post("/v1/chat/completions", {"messages": messages, "temperature": 0, "reasoning_effort": effort})[1]["choices"][0]["message"]["content"]})
                seen.append(cached(usage))
                # The template leaves old reasoning out, so only a library with cuts can go on from there.
                assert seen[-1] >= (before - 4 if turn and (cuts or effort == "none") else 0), (effort, turn, seen, before)
                before = usage["prompt_tokens"]
            assert cuts or effort == "none" or not any(seen), seen
            print(f"ok   a chat of 8 turns, reasoning {'off' if effort == 'none' else 'on'}: cached {seen} of up to {before} tokens")
        m, calls = h.metrics(), h.calls()
        saved = sum(int(re.search(r"left=(\d+)", c)[1]) for c in calls if c.startswith("truncate"))
        assert m["dshost_prefix_cache_hits_total"] > 7 and m["dshost_prefix_cache_tokens_saved_total"] >= saved
        assert 0 < m["dshost_prefix_cache_hit_ratio"] == m["dshost_prefix_cache_hits_total"] / m["dshost_prefix_cache_lookups_total"] <= 1
        assert cold.metrics()["dshost_prefix_cache_hits_total"] == 0
        # Every prompt token was either computed or reused, and never both.
        computed = sum(int(re.search(r" n=(\d+)", c)[1]) for c in calls if c.startswith("prefill"))
        stats = h.health()["engine"]["prefix_cache"]
        assert computed + stats["tokens_saved"] == stats["prompt_tokens"], (computed, stats)

    with Host(stub, work, *limits) as h:
        # One more conversation than there are sequences. Replies are left out of the way with one token.
        def ask(i, turn=0):
            return cached(h.chat(f"{i} " * 700 + "." * turn, reasoning_effort="none")[1])
        assert [ask(i) for i in range(5)] == [0] * 5 and h.metrics()["dshost_prefix_cache_evictions_total"] == 1
        warm = [ask(i, 1) for i in (2, 3, 4)]
        assert all(x > 650 for x in warm) if cuts else not any(warm), warm
        assert ask(0, 1) == 0 and h.metrics()["dshost_prefix_cache_evictions_total"] >= 2
        again = ask(0, 2)
        assert again > 650 if cuts else again == 0, again
        assert h.metrics()["dshost_prefix_cache_warm_sequences"] == 4
        print(f"ok   the conversation unused for longest was evicted{', and cached again once it was back' if cuts else ''}")

        # Clients that leave at every stage: while waiting, in prefill, in the reply.
        def leave(i):
            r = h.request("POST", "/v1/chat/completions", chat(f"{i % 7} leaves " * 1500, stream=True))
            r.read(1 + i * 97 % 2000)
            r.close()
        with concurrent.futures.ThreadPoolExecutor(12) as pool:
            list(pool.map(leave, range(60)))
        h.until("aborted requests kept running", lambda: h.health()["running"] == h.health()["waiting"] == 0)
        assert h.metrics()["dshost_requests_open"] == 0
        before = len(h.calls())
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            texts = [f"after {i} " + "abc " * 60 for i in range(4)]
            replies = list(pool.map(lambda t: h.post("/v1/chat/completions", chat(t))[1], texts))
            assert [r["choices"][0]["message"]["content"] for r in replies] == texts
        assert max(int(c.split("n=")[1].split()[0]) for c in h.calls()[before:] if c.startswith("decode")) == 4
        print("ok   60 aborted streams leaked no sequence")


def check_fairness(stub, work):
    with Host(stub, work, "--max-seqs", "4", "--max-seq-len", "40960", DS_STUB_CHUNK_US="30000") as h, concurrent.futures.ThreadPoolExecutor(4) as pool:
        ask = lambda i, n: h.post("/v1/completions", {"prompt": [0, 100 + i] + [7] * n, "max_tokens": 1})[0]
        long = [pool.submit(ask, i, 32000) for i in range(3)]
        h.until("the long prompts did not start", lambda: h.health()["running"] == 3)
        before = len(h.calls())
        assert ask(9, 200) == 200 and [f.result() for f in long] == [200] * 3
        calls = [int(re.search(r" n=(\d+)", c)[1]) for c in h.calls()[before:] if c.startswith("prefill")]
        assert calls.index(202) <= 2 and len(calls) > 15, calls
        print(f"ok   a short prompt waited for {calls.index(202)} chunks of 3 long ones, which all finished")


def check_far_cut(stub, work):
    with Host(stub, work, "--max-seqs", "2", "--max-seq-len", "32768", DS_STUB_RING="100") as h:
        base = "".join(f"line {i} of a long document. " for i in range(1150))
        h.chat(base + "tail " * 500)
        usage = h.chat(base + "other")[1]
        assert cached(usage) == 8192 < usage["prompt_tokens"], usage
        print("ok   an engine that goes back further than asked gets the difference again")


def check_long_context(stub, work):
    with Host(stub, work, "--max-seqs", "2", "--max-seq-len", str(160 * 1024)) as h:
        long = "information development government performance international understanding communication environment".split()
        words = " ".join(long[i * 7 % 8 if i % 3 else i % 5] for i in range(131500))
        _, usage, whole = h.chat(words, max_tokens=1)
        assert usage["prompt_tokens"] > 128 * 1024, usage
        # The same text with every character escaped, sent in two ways.
        body = json.dumps(chat(words, max_tokens=1, temperature=0)).replace(words, "".join(f"\\u{ord(c):04x}" for c in words))
        for headers, data in (({}, body), ({"Transfer-Encoding": "chunked"}, None)):
            t = time.monotonic()
            if data is None:
                c = http.client.HTTPConnection("127.0.0.1", h.port, timeout=20)
                c.request("POST", "/v1/chat/completions", iter([body[i:i + 65536].encode() for i in range(0, len(body), 65536)]), headers, encode_chunked=True)
                r = c.getresponse()
            else:
                r = h.request("POST", "/v1/chat/completions", data)
            answer = json.loads(r.read())
            assert r.status == 200 and cached(answer["usage"]) == usage["prompt_tokens"] - 2 & ~1, answer
            print(f"ok   {usage['prompt_tokens']} tokens in a {'chunked ' if data is None else ''}body of {len(body) / 2**20:.1f} MiB: {(time.monotonic() - t) * 1e3:.0f} ms with a stub engine")
        assert [c for c in h.calls() if c.startswith("prefill")][-1].endswith(whole)
        ids = [0] + [(i * 7919) % 100000 + 10 for i in range(131071)]
        code, r = h.post("/v1/completions", {"prompt": ids, "max_tokens": 1, "temperature": 0})
        assert code == 200 and r["usage"]["prompt_tokens"] == 131072, r
        r = subprocess.run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "--data-binary", "@-", f"http://127.0.0.1:{h.port}/v1/chat/completions"],
                           input=body.encode(), capture_output=True, timeout=30)
        assert r.stdout == b"200", r
        code = h.request("POST", "/v1/completions", b" " * (32 * 2**20 + 1)).status
        assert code == 413 and h.get("/health")[0] == 200
        print("ok   131072 token ids, curl with its 100-continue, and 413 above 32 MiB")



def check_high_concurrency(stub, work):
    n_reqs = 128
    with Host(stub, work, "--max-seqs", "128", "--max-seq-len", "8192", DS_STUB_CHUNK_US="500", DS_STUB_STEP_US="500") as h:
        texts = [f"req-{i:03d} " + "alpha beta gamma delta " * 6 for i in range(n_reqs)]
        barrier = threading.Barrier(n_reqs)

        def run_one(t):
            barrier.wait(timeout=15)
            r = h.request("POST", "/v1/chat/completions", chat(t, stream=True, reasoning_effort="none"))
            assert r.status == 200, r.status
            body = r.read().decode()
            out = []
            for line in body.splitlines():
                if not line.startswith("data: "):
                    continue
                payload = line[6:]
                if payload == "[DONE]":
                    break
                delta = json.loads(payload)["choices"][0]["delta"]
                out.append(delta.get("content", ""))
            return "".join(out)

        with concurrent.futures.ThreadPoolExecutor(n_reqs) as pool:
            replies = list(pool.map(run_one, texts))
        assert replies == texts
        decode_ns = [int(c.split("n=")[1].split()[0]) for c in h.calls() if c.startswith("decode")]
        assert decode_ns and max(decode_ns) == n_reqs, f"expected decode batch n={n_reqs}, got max={max(decode_ns) if decode_ns else 0}"
        print(f"ok   {n_reqs} concurrent SSE streams batched into ds_engine_decode_step(n={max(decode_ns)})")


def check_refusal(stub, work):
    with Host(stub, work, "--max-seqs", "2", DS_STUB_REFUSE="3") as h:
        r = h.request("POST", "/v1/completions", {"prompt": [0, 19923, 14], "stream": True}).read().decode()
        assert "injected refusal" in r, r
        assert h.health()["engine"]["prefix_cache"]["warm"] == 0 and h.calls()[-1] == "reset seq=0"
        assert h.post("/v1/completions", {"prompt": [0, 19923, 14, 9]})[0] == 200
        print("ok   a prompt the engine refuses leaves nothing in the cache")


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




def check_multi_token(multi, plain, work):
    """Tests ds_engine_decode_step_multi with fixed and varying per-sequence k."""
    for mk in ("3", "1,3,2,4"):
        sub = os.path.join(work, f"multi_{mk.replace(',', '_')}")
        os.makedirs(sub, exist_ok=True)
        os.makedirs(os.path.join(sub, "cold"), exist_ok=True)
        with Host(multi, sub, "--max-seqs", "8", "--max-seq-len", "32768", STUB_MULTI_K=mk) as h,              Host(plain, os.path.join(sub, "cold"), "--no-prefix-cache", "--max-seqs", "8", "--max-seq-len", "32768") as cold:
            # 1. Greedy chat & completions bit-identical to single-token cold host, using decode_multi.
            msg, u, _ = h.chat("Hello, world! This is a multi-token test.", reasoning_effort="none")
            cmsg, cu, _ = cold.chat("Hello, world! This is a multi-token test.", reasoning_effort="none")
            assert msg == cmsg and u["completion_tokens"] == cu["completion_tokens"], (msg, cmsg, u, cu)
            assert any(c.startswith("decode_multi ") for c in h.calls()), h.calls()

            # 2. Early EOS mid-burst (1-token reply "Hello" with reasoning off, k up to 4).
            r = h.post("/v1/chat/completions", chat("Hello", temperature=0, reasoning_effort="none"))[1]
            assert r["choices"][0]["message"]["content"] == "Hello" and r["choices"][0]["finish_reason"] == "stop", r
            assert r["usage"]["completion_tokens"] == 2, r

            # 3. Stop string mid-burst (both non-streaming and SSE streaming).
            for stream in (False, True):
                body = chat("one two three four", temperature=0, reasoning_effort="none", stop=["never", "o thr"])
                if stream:
                    ev = h.stream("/v1/chat/completions", body)
                    got, why = joined(ev, "content"), ev[-1]["choices"][0]["finish_reason"]
                else:
                    c = h.post("/v1/chat/completions", body)[1]["choices"][0]
                    got, why = c["message"]["content"], c["finish_reason"]
                assert (got, why) == ("one tw", "stop"), (mk, stream, got, why)

            # 4. max_tokens truncation mid-burst.
            r = h.post("/v1/chat/completions", chat("one two three four five six", temperature=0, reasoning_effort="none", max_completion_tokens=2))[1]
            assert r["choices"][0]["finish_reason"] == "length" and r["usage"]["completion_tokens"] == 2, r

            # 5. Prefix-cache reuse AFTER early stop / EOS / max_tokens mid-burst.
            base = "".join(f"line {i} of a shared prefix document. " for i in range(40))
            u1 = same_as_cold(h, cold, base + "tail one", reasoning_effort="none", max_completion_tokens=2)
            assert cached(u1) == 0
            u2 = same_as_cold(h, cold, base + "tail two", reasoning_effort="none", stop=["tail"])
            assert cached(u2) > 200, u2
            u3 = same_as_cold(h, cold, base + "tail three", reasoning_effort="none")
            assert cached(u3) > 200, u3

            # 6. Mixed concurrent greedy + sampled requests in the same host.
            before = len(h.calls())
            with concurrent.futures.ThreadPoolExecutor(6) as pool:
                g_texts = [f"greedy {i} " + "alpha beta gamma " * 4 for i in range(3)]
                s_texts = [f"sampled {i} " + "delta epsilon zeta " * 4 for i in range(3)]
                futs = [pool.submit(lambda t: joined(h.stream("/v1/chat/completions", chat(t, temperature=0, reasoning_effort="none")), "content"), t) for t in g_texts]
                futs += [pool.submit(lambda t: joined(h.stream("/v1/chat/completions", chat(t, temperature=0.8, seed=7, reasoning_effort="none")), "content"), t) for t in s_texts]
                got = [f.result() for f in futs]
            assert got == g_texts + s_texts, got
            recent_calls = h.calls()[before:]
            assert any(c.startswith("decode_multi ") for c in recent_calls), recent_calls
            assert any(c.startswith("decode ") and "logits=1" in c for c in recent_calls), recent_calls
        print(f"ok   multi-token decode (STUB_MULTI_K={mk}): EOS, stop strings, max_tokens, prefix cache, mixed greedy+sampled")

    # 7. 128 concurrent SSE streams with varying per-seq k.
    n_reqs = 128
    sub128 = os.path.join(work, "multi_128")
    os.makedirs(sub128, exist_ok=True)
    with Host(multi, sub128, "--max-seqs", "128", "--max-seq-len", "8192",
              DS_STUB_CHUNK_US="500", DS_STUB_STEP_US="1500", STUB_MULTI_K="1,3,2,4") as h:
        texts = [f"mreq-{i:03d} " + "alpha beta gamma delta " * 16 for i in range(n_reqs)]
        barrier = threading.Barrier(n_reqs)

        def run_one(t):
            barrier.wait(timeout=15)
            ev = h.stream("/v1/chat/completions", chat(t, temperature=0, reasoning_effort="none"))
            return joined(ev, "content")

        with concurrent.futures.ThreadPoolExecutor(n_reqs) as pool:
            replies = list(pool.map(run_one, texts))
        assert replies == texts
        multi_ns = [int(c.split("n=")[1].split()[0]) for c in h.calls() if c.startswith("decode_multi ")]
        assert multi_ns and max(multi_ns) == n_reqs, f"expected decode_multi batch n={n_reqs}, got max={max(multi_ns) if multi_ns else 0}"
        print(f"ok   {n_reqs} concurrent SSE streams batched into ds_engine_decode_step_multi(n={max(multi_ns)})")


def check_prefill_batch(batched, plain, work):
    """Tests optional ds_engine_prefill_batch: 128 short burst, 8 multi-chunk, mixed greedy+sampled, prefix cache, and plain fallback."""
    # 1. 128 concurrent short prompts pack into ONE ds_engine_prefill_batch(n=128) call.
    n_reqs = 128
    sub128 = os.path.join(work, "pb_128")
    os.makedirs(sub128, exist_ok=True)
    with Host(batched, sub128, "--max-seqs", "129", "--max-seq-len", "8192",
              DS_STUB_CHUNK_US="200000", DS_STUB_STEP_US="500", STUB_MULTI_K="2") as h:
        texts = [f"pbreq-{i:03d} " + "alpha beta gamma delta " * 4 for i in range(n_reqs)]
        with concurrent.futures.ThreadPoolExecutor(n_reqs + 1) as pool:
            # One blocker holds the engine in a 200ms prefill while all 128 requests arrive and tokenize.
            blocker = pool.submit(lambda: h.post("/v1/chat/completions", chat("blocker", temperature=0, reasoning_effort="none", max_completion_tokens=1)))
            time.sleep(0.03)
            futs = [pool.submit(lambda t: joined(h.stream("/v1/chat/completions", chat(t, temperature=0, reasoning_effort="none")), "content"), t) for t in texts]
            assert blocker.result()[0] == 200
            replies = [f.result() for f in futs]
        assert replies == texts
        pb_ns = [int(c.split("n=")[1].split()[0]) for c in h.calls() if c.startswith("prefill_batch ")]
        assert pb_ns and max(pb_ns) == n_reqs, f"expected prefill_batch n={n_reqs}, got {pb_ns}"
        print(f"ok   {n_reqs} concurrent short prompts batched into ds_engine_prefill_batch(n={max(pb_ns)})")

    # 2. 8 concurrent multi-chunk prompts, mixed greedy+sampled, and prefix-cache partial prefill batch.
    sub8 = os.path.join(work, "pb_8")
    os.makedirs(sub8, exist_ok=True)
    with Host(batched, sub8, "--max-seqs", "9", "--max-seq-len", "16384", "--prefill-chunk", "256",
              DS_STUB_CHUNK_US="100000", DS_STUB_STEP_US="500", STUB_MULTI_K="2") as h:
        base_texts = [f"doc-{i} " + f"segment {i} alpha beta gamma delta epsilon zeta " * 70 for i in range(8)]

        def run_mixed(args):
            i, t = args
            body = chat(t, temperature=0 if i < 4 else 0.8, seed=10 + i, reasoning_effort="none", max_completion_tokens=4)
            r = h.post("/v1/chat/completions", body)[1]
            return r["choices"][0]["message"]["content"], r["usage"]

        with concurrent.futures.ThreadPoolExecutor(9) as pool:
            blocker = pool.submit(lambda: h.post("/v1/chat/completions", chat("blocker8", temperature=0, reasoning_effort="none", max_completion_tokens=1)))
            time.sleep(0.02)
            futs = [pool.submit(run_mixed, pair) for pair in enumerate(base_texts)]
            assert blocker.result()[0] == 200
            res = [f.result() for f in futs]
        assert all(u["prompt_tokens"] > 512 and u["completion_tokens"] == 4 for _, u in res), [u for _, u in res]
        calls = h.calls()
        pb_calls = [c for c in calls if c.startswith("prefill_batch ")]
        pb_ns = [int(c.split("n=")[1].split()[0]) for c in pb_calls]
        assert pb_ns and max(pb_ns) == 8, f"expected multi-chunk prefill_batch n=8, got {pb_ns}"
        assert any("logits=0" in c for c in pb_calls) and any("logits=1" in c for c in pb_calls), pb_calls

        # Now send 4 concurrent prompts sharing prefixes with the first 4 warm sequences -> partial prefill batch!
        before = len(calls)
        tail_texts = [base_texts[i] + f" follow-up question {i}" for i in range(4)]

        def run_warm(t):
            r = h.post("/v1/chat/completions", chat(t, temperature=0, reasoning_effort="none", max_completion_tokens=4))[1]
            return r["usage"]

        with concurrent.futures.ThreadPoolExecutor(5) as pool:
            blocker = pool.submit(lambda: h.post("/v1/chat/completions", chat("blocker4", temperature=0, reasoning_effort="none", max_completion_tokens=1)))
            time.sleep(0.02)
            futs = [pool.submit(run_warm, t) for t in tail_texts]
            assert blocker.result()[0] == 200
            usages = [f.result() for f in futs]
        assert all(cached(u) > 400 for u in usages), usages
        warm_pb = [int(c.split("n=")[1].split()[0]) for c in h.calls()[before:] if c.startswith("prefill_batch ")]
        assert warm_pb and max(warm_pb) == 4, f"expected warm partial prefill_batch n=4, got {warm_pb}"
        print(f"ok   8 multi-chunk + mixed greedy/sampled + prefix-cache partial prefill batched cleanly (max n={max(pb_ns)}, warm n={max(warm_pb)})")

    # 3. Backward-compat stub without ds_engine_prefill_batch falls back to ds_engine_prefill.
    subp = os.path.join(work, "pb_plain")
    os.makedirs(subp, exist_ok=True)
    with Host(plain, subp, "--max-seqs", "8", "--max-seq-len", "8192", DS_STUB_CHUNK_US="500") as h:
        texts = [f"plain-{i} hello world" for i in range(4)]
        b4 = threading.Barrier(4)

        def run_plain(t):
            b4.wait(timeout=15)
            return h.post("/v1/chat/completions", chat(t, temperature=0, reasoning_effort="none"))[1]["choices"][0]["message"]["content"]

        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            replies = list(pool.map(run_plain, texts))
        assert replies == texts
        assert not any(c.startswith("prefill_batch ") for c in h.calls()), h.calls()
        assert any(c.startswith("prefill ") for c in h.calls()), h.calls()
        print("ok   backward-compat stub without ds_engine_prefill_batch uses ds_engine_prefill cleanly")

def main():
    with tempfile.TemporaryDirectory() as work:
        stub = os.path.join(work, "libds_engine_stub.so")
        plain = os.path.join(work, "libds_engine_plain.so")
        multi = os.path.join(work, "libds_engine_multi.so")
        batched = os.path.join(work, "libds_engine_batched.so")
        for path, flags in (
            (stub, ["-DSTUB_TRUNCATE"]),
            (plain, []),
            (multi, ["-DSTUB_TRUNCATE", "-DSTUB_MULTI"]),
            (batched, ["-DSTUB_TRUNCATE", "-DSTUB_MULTI", "-DSTUB_PREFILL_BATCH"]),
        ):
            subprocess.run(["cc", "-std=gnu11", "-O1", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", f"-I{HERE}/../engine_cu", *flags,
                            f"{HERE}/fixtures/stub_engine.c", "-o", path], check=True)
        h = Host(stub, work, "--gpus", "2,3", "--max-seqs", "4", "--max-seq-len", "16384", "--bos-expert-guard",
                 DS_STUB_LOAD_MS="300", DS_STUB_STEP_US="200")
        try:
            check_serving(h)
        finally:
            h.proc.kill()
        for path, cuts in (stub, True), (plain, False):
            print(f"---  prefix cache, engine {'with' if cuts else 'without'} ds_engine_seq_truncate")
            with tempfile.TemporaryDirectory() as own:
                check_prefix_cache(path, own, cuts)
        check_fairness(stub, work)
        check_far_cut(stub, work)
        check_long_context(stub, work)
        check_high_concurrency(stub, work)
        check_multi_token(multi, plain, work)
        check_prefill_batch(batched, plain, work)
        check_refusal(stub, work)
        check_failures(stub, work)


main()
