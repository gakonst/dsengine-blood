#!/usr/bin/env python3
"""Prefix caching through HTTP on a running dshost with real weights: what was cached, and what it saves.

    kv_cache/bench_prefix.py [--url http://127.0.0.1:8000] [--long 128000]

Replies are greedy, so a reply after a cache hit has to be the text the first request got. Exits 1 if one differs or a
repeat was not cached.
"""
import argparse
import json
import pathlib
import time
import urllib.error
import urllib.request

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://127.0.0.1:8000")
p.add_argument("--long", type=int, default=0, help="also try a prompt of about this many tokens")
a = p.parse_args()
root = pathlib.Path(__file__).resolve().parent.parent
source = "\n".join(f.read_text(errors="replace") for d in ("host", "tokenizer", "core") for f in sorted((root / d).glob("*.blood"))).replace("<｜", "<|")
failed = False


def ask(messages, **more):
    body = {"messages": messages, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}, "max_tokens": 64, **more}
    r = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t, first, text, answer, usage = time.monotonic(), None, "", "", None
    try:
        f = urllib.request.urlopen(r, timeout=300)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"HTTP {e.code}: {e.read().decode()}")
    with f:
        for line in f:
            if not line.startswith(b"data: {"):
                continue
            e = json.loads(line[6:])
            assert "error" not in e, e
            usage = e.get("usage") or usage
            for c in e["choices"]:
                piece = (c["delta"].get("reasoning_content") or "") + (c["delta"].get("content") or "")
                if piece and first is None:
                    first = time.monotonic() - t
                text += piece
                answer += c["delta"].get("content") or ""
    return text, answer, usage["prompt_tokens"], usage["prompt_tokens_details"]["cached_tokens"], first * 1e3


def check(ok, what):
    global failed
    failed |= not ok
    print(("ok   " if ok else "FAIL ") + what, flush=True)


def repeats(chars, times, name):
    question = [{"role": "user", "content": f"{name} {time.time_ns()}\n" + source[:chars] + "\n\nWhat does this code do?"}]
    want, _, n, cached, cold = ask(question)
    check(cached < 200, f"{name}: {n} tokens the first time, {cached} cached, first token after {cold:.0f} ms")
    got = [ask(question) for _ in range(times)]
    check(all(g[0] == want for g in got), f"{name}: {times} repeats gave the same 64 tokens")
    warm = sorted(g[4] for g in got)
    check(all(g[3] >= n - 3 for g in got), f"{name}: {got[0][3]} of {n} cached in {sum(g[3] >= n - 3 for g in got)} of {times}, first token after {warm[len(warm) // 2]:.1f} ms (median), {cold / warm[len(warm) // 2]:.0f}x sooner")


repeats(27000, 10, "8K prompt")
for effort in ("none", "low"):
    chat, before = [{"role": "system", "content": f"Chat {time.time_ns()}. You know this code:\n" + source[30000:44000]}], 0
    for turn, question in enumerate(("What is this?", "Name one function in it.", "What does that function return?", "Say goodbye.")):
        chat.append({"role": "user", "content": question})
        _, answer, n, cached, ms = ask(chat, reasoning_effort=effort, max_tokens=400)
        check(cached >= before - 3 if turn else cached < 200, f"chat, reasoning {effort}, turn {turn + 1}: {cached} of {n} cached, first token after {ms:.0f} ms")
        chat.append({"role": "assistant", "content": answer})
        before = n
if a.long:
    repeats(int(a.long * 2.8), 3, "long prompt")
with urllib.request.urlopen(a.url + "/metrics") as f:
    print("".join(l.decode() for l in f if l.startswith((b"dshost_prefix_cache", b"dshost_ttft_seconds_recent", b"dshost_prefill_", b"dshost_decode_"))), end="")
raise SystemExit(failed)
