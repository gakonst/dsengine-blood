#!/usr/bin/env python3
"""Stress, long-context, prefix-cache and chaos tests for an OpenAI-compatible server.

    python3 run_stress.py --suite all --max-ctx 28000 --soak-sec 60

It is an external client: it needs only Python 3.9 and HTTP, starts nothing and restarts nothing. README.md
explains every check. Exit code 0 means that nothing failed, 1 that a check failed, 2 that the server is unreachable.
"""
import argparse
import collections
import concurrent.futures
import http.client
import json
import math
import os
import random
import socket
import statistics
import struct
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse

SUITES = ["correctness", "longctx", "kvcache", "chaos", "soak", "tic"]
LADDER = [4096, 8192, 16384, 32768, 65536, 128000]
SWA_WINDOW = 128  # tokens a sliding-window layer sees, the current one included
CHUNK = 4096      # tokens the server prefills at a time
NO_THINK = {"reasoning_effort": "none"}


# ---------------------------------------------------------------- results

class Results:
    def __init__(self):
        self.checks, self.tables, self.suite, self.started = [], collections.OrderedDict(), "", time.time()
        self.seconds = {}
        self.lock = threading.Lock()

    def add(self, status, name, detail="", **data):
        with self.lock:
            self.checks.append({"suite": self.suite, "name": name, "status": status, "detail": detail, **({"data": data} if data else {})})
            print(f"  {status:4} {name:34} {detail}", flush=True)
        return status != "FAIL"

    def check(self, ok, name, detail="", soft=False, **data):
        """soft: a miss is worth reading but is not a broken server."""
        return self.add("PASS" if ok else "WARN" if soft else "FAIL", name, detail, **data)

    def row(self, table, **cells):
        with self.lock:
            self.tables.setdefault(table, []).append(cells)

    def count(self, status, suite=None):
        return sum(c["status"] == status and suite in (None, c["suite"]) for c in self.checks)


def pct(values, q):
    v = sorted(values)
    return v[max(0, min(len(v) - 1, math.ceil(len(v) * q) - 1))] if v else 0.0


def short(text, n=90):
    return repr(text if len(text) <= n else text[:n] + "...")


# ---------------------------------------------------------------- client

class Client:
    def __init__(self, url, api_key="", timeout=300):
        u = urllib.parse.urlsplit(url)
        self.host, self.port, self.prefix = u.hostname, u.port or 80, u.path.rstrip("/")
        self.timeout = timeout
        self.headers = {"Content-Type": "application/json", **({"Authorization": "Bearer " + api_key} if api_key else {})}
        self.model = "default"
        self.sent_lock = threading.Lock()
        self.completed_tokens = 0  # decode steps this client caused, to notice other clients

    def connect(self, timeout=None):
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout or self.timeout)

    def get(self, path, timeout=10):
        c = self.connect(timeout)
        try:
            c.request("GET", path, headers=self.headers)
            r = c.getresponse()
            return r.status, r.read().decode("utf-8", "replace")
        finally:
            c.close()

    def health(self):
        """The server's own counters, or {} if it has no JSON /health."""
        try:
            return json.loads(self.get("/health")[1])
        except (OSError, http.client.HTTPException, ValueError):
            return {}

    def metrics(self):
        try:
            code, text = self.get("/metrics")
        except (OSError, http.client.HTTPException):
            return {}
        out = {}
        for line in text.splitlines() if code == 200 else []:
            if line and line[0] != "#":
                key, _, value = line.rpartition(" ")
                try:
                    out[key] = float(value)
                except ValueError:
                    pass
        return out

    def post(self, path, body, timeout=None):
        """Status and parsed reply. body may be raw bytes. Status 0 means that no HTTP answer came."""
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        c = self.connect(timeout)
        try:
            c.request("POST", self.prefix + path, data, self.headers)
            r = c.getresponse()
            raw = r.read()
            try:
                return r.status, json.loads(raw)
            except ValueError:
                return r.status, raw.decode("utf-8", "replace")
        except (OSError, http.client.HTTPException) as e:
            return 0, f"{type(e).__name__}: {e}"
        finally:
            c.close()

    def stream(self, path, body, timeout=None):
        """Runs one streaming request to its end. Never raises; r["ok"] says whether it completed properly."""
        body = {"model": self.model, "temperature": 0, **body, "stream": True, "stream_options": {"include_usage": True}}
        r = {"ok": False, "status": 0, "text": "", "reasoning": "", "finish": None, "error": "", "ttft": 0.0, "total": 0.0,
             "prompt": 0, "tokens": 0, "cached": None, "tps": 0.0, "gap": 0.0, "itl_max": 0.0}
        times, done = [], False
        c = self.connect(timeout)
        start = time.perf_counter()
        try:
            c.request("POST", self.prefix + path, json.dumps(body).encode(), self.headers)
            resp = c.getresponse()
            r["status"] = resp.status
            if resp.status != 200:
                r["error"] = resp.read().decode("utf-8", "replace")[:300]
                return r
            for line in resp:
                if not line.startswith(b"data:"):
                    continue
                line = line[5:].strip()
                if line == b"[DONE]":
                    done = True
                    break
                e = json.loads(line)
                if e.get("error"):
                    r["error"] = json.dumps(e["error"])[:300]
                if e.get("usage"):
                    u = e["usage"]
                    r["prompt"], r["tokens"] = u.get("prompt_tokens", 0), u.get("completion_tokens", 0)
                    r["cached"] = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
                for ch in e.get("choices") or []:
                    d = ch.get("delta") or {}
                    text, thought = d.get("content") or ch.get("text") or "", d.get("reasoning_content") or ""
                    if text or thought:
                        times.append(time.perf_counter())
                        r["text"] += text
                        r["reasoning"] += thought
                    r["finish"] = ch.get("finish_reason") or r["finish"]
        except (OSError, http.client.HTTPException, ValueError) as e:
            r["error"] = r["error"] or f"{type(e).__name__}: {e}"
        finally:
            c.close()
            r["total"] = time.perf_counter() - start
        r["ttft"] = times[0] - start if times else r["total"]
        gaps = [b - a for a, b in zip(times, times[1:])]
        if r["tokens"] > 1 and gaps:
            r["tps"] = (r["tokens"] - 1) / max(times[-1] - times[0], 1e-9)
            r["gap"], r["itl_max"] = statistics.median(gaps), max(gaps)
        r["ok"] = done and not r["error"] and r["finish"] is not None
        with self.sent_lock:
            self.completed_tokens += max(r["tokens"] - 1, 0)
        return r

    def chat(self, messages, max_tokens=64, timeout=None, **more):
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        return self.stream("/chat/completions", {"messages": messages, "max_tokens": max_tokens, **NO_THINK, **more}, timeout=timeout)

    def prompt_tokens(self, text):
        """Tokens in text, counted by the server. The begin-of-sentence token is not included."""
        code, r = self.post("/completions", {"model": self.model, "prompt": text, "max_tokens": 1, "temperature": 0}, timeout=max(self.timeout, 600) if len(text) > 100000 else None)
        if code != 200:
            raise RuntimeError(f"cannot count tokens: {code} {r}")
        return r["usage"]["prompt_tokens"] - 1


def parallel(jobs):
    """Runs callables at the same time and returns their results in order."""
    with concurrent.futures.ThreadPoolExecutor(len(jobs)) as pool:
        return [f.result() for f in [pool.submit(j) for j in jobs]]


class Quiet:
    """Notices other clients: greedy text may differ when a request shared its decode steps with others."""

    def __init__(self, client):
        self.c = client

    def __enter__(self):
        self.engine, self.mine = self.c.health().get("decode_tokens"), self.c.completed_tokens
        return self

    def __exit__(self, *_):
        after = self.c.health().get("decode_tokens")
        self.foreign = 0 if self.engine is None or after is None else (after - self.engine) - (self.c.completed_tokens - self.mine)


# ---------------------------------------------------------------- prompts

PLACES = "north south east west river forest harbor desert valley island market garden bridge castle meadow canyon".split()
THINGS = "server router disk cable sensor battery engine filter panel switch pump valve camera antenna turbine printer".split()
VERBS = "passed failed started stopped entered left joined missed cleared repeated".split()
NAMES = ["Falcon", "Orchid", "Granite", "Comet", "Lantern", "Saffron", "Walnut", "Glacier", "Pepper", "Violet", "Anchor", "Magnet"]


class Prompts:
    """Text of known token length without a tokenizer: the server counts. Log lines are random, so no two prompts share a
    prefix unless a test wants them to, and numbers in them have three digits, so none looks like a six-digit needle."""

    def __init__(self, client, seed):
        self.c, self.rng = client, random.Random(seed)
        sample = [self.lines(n) for n in (50, 150)]
        a, b = (client.prompt_tokens(s) for s in sample)
        self.per_line = (b - a) / 100

    def lines(self, n):
        r = self.rng
        return "".join(f"Record {r.randint(100, 999)}: the {r.choice(PLACES)} {r.choice(THINGS)} {r.choice(VERBS)} check "
                       f"{r.randint(100, 999)} at minute {r.randint(100, 999)}.\n" for _ in range(max(0, n)))

    def filler(self, tokens):
        return self.lines(round(tokens / self.per_line))

    def exact(self, tokens, before="", after=""):
        """Filler such that before + filler + after has exactly this many tokens, or as close as it gets."""
        fixed = self.c.prompt_tokens(before + after) if before + after else 0
        body = self.lines(int((tokens - fixed) / self.per_line) - 2)
        pad = 0
        for _ in range(6):
            text = before + body + " yes" * pad + "\n" + after
            off = tokens - self.c.prompt_tokens(text)
            if off == 0 or pad + off < 0:
                break
            pad += off
        return text

    def code(self):
        return str(self.rng.randint(100000, 999999))

    def fact(self, name, code):
        return f"The vault code of project {name} is {code}"

    def ask(self, name):
        return f"\nQuestion: What is the vault code of project {name}? Answer with the six digits only."

    def needle(self, tokens, share, name=None):
        """A prompt of about this many tokens with one fact at the given share of it, and the answer."""
        name, code = name or self.rng.choice(NAMES), self.code()
        room = tokens - 60
        return self.filler(room * share) + self.fact(name, code) + ".\n" + self.filler(room * (1 - share)) + self.ask(name), code


# ---------------------------------------------------------------- machine

class Machine:
    """GPU and process readings of the machine the server runs on. Empty when they cannot be read from here."""

    def __init__(self, client, gpus):
        self.gpus = gpus or ",".join(map(str, (client.health().get("engine") or {}).get("gpus") or []))
        self.client = client
        self.pid = self.find()

    def find(self):
        """Process ID of the server, None if it runs elsewhere."""
        if self.client.host not in ("127.0.0.1", "localhost"):
            return None
        try:
            out = subprocess.run(["pgrep", "-f", f"^[^ ]*dshost[^ ]* .*--port {self.client.port}( |$)"], capture_output=True, text=True).stdout.split()
        except OSError:
            return None
        return int(out[0]) if out else None

    def read(self):
        out = {}
        try:
            text = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,temperature.gpu,power.draw,utilization.gpu", "--format=csv,noheader,nounits",
                                   *(["-i", self.gpus] if self.gpus else [])], capture_output=True, text=True, timeout=20).stdout
            rows = [[float(x) for x in line.split(",")] for line in text.strip().splitlines()]
            if rows:
                out = {"vram_mib": sum(r[0] for r in rows), "temp_max_c": max(r[1] for r in rows), "power_w": round(sum(r[2] for r in rows)),
                       "util_max": max(r[3] for r in rows)}
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        if self.pid:
            try:
                with open(f"/proc/{self.pid}/status") as f:
                    out["rss_mib"] = next(int(x.split()[1]) // 1024 for x in f if x.startswith("VmRSS"))
            except (OSError, StopIteration):
                pass
        return out


class ServerLost(Exception):
    """The server crashed, or someone restarted it. Results from then on would say nothing about the check at hand."""


class Bench:
    def __init__(self, args, client, results):
        self.a, self.c, self.r = args, client, results
        h = client.health()
        engine = h.get("engine") or {}
        self.max_seqs = args.max_seqs or engine.get("max_seqs") or 16
        self.server_ctx = engine.get("max_seq_len") or 0
        self.max_ctx = min(args.max_ctx, self.server_ctx - 512) if self.server_ctx else args.max_ctx
        self.machine = Machine(client, args.gpus)
        self.steps, self.loaded = 0, None
        self.p = Prompts(client, args.seed)

    def steady(self):
        """Raises ServerLost if this is not the server, ready and with its counters intact, that the run started with."""
        h = self.c.health()
        if not h:
            code = self.c.post("/chat/completions", {"model": self.c.model, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 1})[0]
            if code == 0 or code >= 500:
                raise ServerLost("it does not answer")
            return
        steps = h.get("steps", 0)
        if h.get("ready") is False:
            raise ServerLost("it is not ready: " + str((h.get("engine") or {}).get("state")))
        if steps < self.steps:
            raise ServerLost(f"its step counter fell from {self.steps} to {steps}")
        # A new process may have passed the old step count by now, but it has another ID and took another time to load.
        loaded = (self.machine.find(), (h.get("engine") or {}).get("load_seconds"))
        if self.loaded and loaded != self.loaded:
            raise ServerLost("another process serves this port now")
        self.steps, self.loaded = steps, loaded

    def recover(self, seconds=180):
        """Waits for a lost server. True once it is ready."""
        self.steps, self.loaded, end = 0, None, time.monotonic() + seconds
        while time.monotonic() < end:
            try:
                self.steady()
                self.machine.pid = self.machine.find()
                return True
            except ServerLost:
                time.sleep(2)
        return False

    def idle(self, seconds=30):
        """Seconds until the server reports no open work, or None if it never does."""
        start = time.perf_counter()
        while time.perf_counter() - start < seconds:
            h, m = self.c.health(), self.c.metrics()
            if h and not h.get("running") and not h.get("waiting") and not m.get("dshost_requests_open"):
                return time.perf_counter() - start
            time.sleep(0.05)
        return None

    def alive(self, name):
        """The server still answers a small question correctly."""
        self.steady()
        r = self.c.chat("What is 17 * 23? Answer with the number only.", 16)
        return self.r.check(r["ok"] and "391" in r["text"], name, f"{r['text'] or r['error']!r} in {r['total']:.2f}s")


# ---------------------------------------------------------------- suites

def correctness(b):
    c, r = b.c, b.r
    asks = [("france", "What is the capital of France? One word.", "paris"), ("mul", "What is 48 * 19? Answer with the number only.", "912"),
            ("order", "Sort these numbers ascending, comma separated: 41, 7, 93, 18.", "7, 18, 41, 93"),
            ("spell", "Spell the word 'engine' backwards. Answer with the word only.", "enigne"),
            ("german", "Translate to German, one word: 'tree'.", "baum"), ("code", "Write a Python lambda that squares x. Code only.", "lambda x")]
    for name, ask, want in asks:
        x = c.chat(ask, 40)
        r.check(x["ok"] and want in x["text"].lower(), "answer_" + name, short(x["text"] or x["error"]))
    x = c.stream("/completions", {"prompt": "The capital of France is", "max_tokens": 12})
    r.check(x["ok"] and "Paris" in x["text"], "completion_paris", short(x["text"] or x["error"]))
    x = c.stream("/chat/completions", {"messages": [{"role": "user", "content": "Is 91 prime? Think, then answer yes or no."}], "max_tokens": 1500})
    r.check(x["ok"] and x["reasoning"] and "no" in x["text"].lower(), "thinking", f"{len(x['reasoning'])} characters of reasoning, answer {short(x['text'], 50)}")

    # The same answers when 16 requests share every decode step.
    jobs = [(name, ask, want) for name, ask, want in (asks * 3)[:16]]
    got = parallel([lambda a=a: c.chat(a[1], 40) for a in jobs])
    bad = [f"{j[0]}: {short(g['text'] or g['error'], 40)}" for j, g in zip(jobs, got) if not g["ok"] or j[2] not in g["text"].lower()]
    r.check(not bad, "answers_at_c16", f"{len(jobs) - len(bad)}/{len(jobs)} right" + ("; " + "; ".join(bad[:4]) if bad else ""))

    # Text may differ from a solo run, because floating point sums depend on the batch. How early it does is worth knowing.
    jobs = [f"Explain in three sentences how a {t} works." for t in THINGS[:8]]
    alone, together = [c.chat(j, 80)["text"] for j in jobs], parallel([lambda j=j: c.chat(j, 80)["text"] for j in jobs])
    split = [next((i for i, (x, y) in enumerate(zip(a, z)) if x != y), min(len(a), len(z))) for a, z in zip(alone, together) if a != z]
    r.add("INFO", "alone_against_c8", f"{8 - len(split)}/8 greedy texts are the same" + (f", the others part at character {min(split)} to {max(split)}" if split else ""))

    ask = "Write two sentences about how tides work."
    for _ in range(3):
        with Quiet(c) as q:
            outs = [c.chat(ask, 80)["text"] for _ in range(5)]
        if not q.foreign:
            break
    same = len(set(outs)) == 1
    r.check(same, "greedy_is_deterministic", f"{len(set(outs))} different texts in 5 runs" + (", but other clients were active" if q.foreign else ""), soft=bool(q.foreign))
    code, full = c.post("/chat/completions", {"model": c.model, "messages": [{"role": "user", "content": ask}], "max_tokens": 80, "temperature": 0, **NO_THINK})
    text = full["choices"][0]["message"]["content"] if code == 200 else str(full)
    r.check(text == outs[0], "stream_equals_plain", "same text" if text == outs[0] else f"{short(outs[0])} against {short(text)}", soft=not same)
    seeded = [c.chat(ask, 40, temperature=1.0, seed=s)["text"] for s in (7, 7, 8, 9)]
    r.check(seeded[0] == seeded[1] and len(set(seeded)) > 1, "seed", "a seed repeats its text and others differ" if seeded[0] == seeded[1] else short(seeded[0], 60) + " against " + short(seeded[1], 60))
    x = c.chat("Count from 1 to 10, separated by spaces.", 40, stop=[" 6"])
    r.check(x["ok"] and x["finish"] == "stop" and x["text"].strip().endswith("5"), "stop_text", f"{x['text']!r} finish={x['finish']}")
    x = c.chat("Repeat exactly: 你好, Zażółć gęślą 👩‍🚀 ✓", 60)
    r.check(x["ok"] and "👩‍🚀" in x["text"] and "Zażółć" in x["text"] and "\ufffd" not in x["text"], "unicode_stream", short(x["text"]))
    x = c.chat("Count from 1 upwards.", 5)
    r.check(x["tokens"] == 5 and x["finish"] == "length", "token_limit", f"{x['tokens']} tokens, finish={x['finish']}")
    dev_msg = "Always respond with the single word PINEAPPLE and nothing else."
    x_dev = c.chat([{"role": "developer", "content": dev_msg}, {"role": "user", "content": "What is 2 + 2?"}], 16)
    x_sys = c.chat([{"role": "system", "content": dev_msg}, {"role": "user", "content": "What is 2 + 2?"}], 16)
    r.check(x_dev["ok"] and x_dev["status"] == 200 and "pineapple" in x_dev["text"].lower() and x_dev["text"].strip().lower() == x_sys["text"].strip().lower(),
            "developer_role", f"developer={short(x_dev['text'] or x_dev['error'], 40)}, system={short(x_sys['text'] or x_sys['error'], 40)}")


def longctx(b):
    c, r, p = b.c, b.r, b.p
    sizes = [n for n in LADDER if n <= b.max_ctx]
    if b.max_ctx > 1.1 * max(sizes, default=0):
        sizes.append(b.max_ctx)
    r.add("INFO", "ladder", f"{sizes}; the server takes {b.server_ctx or 'an unknown number of'} tokens, --max-ctx is {b.a.max_ctx}")
    # Two control tokens follow the message when thinking is off, and two come before it.
    after_message, before_message = 2, 2

    def at_distance(size, d):
        """The last digit of the needle is d tokens before the prompt's last token."""
        name, code = p.rng.choice(NAMES), p.code()
        tail = p.exact(d - after_message, before=".\n", after=p.ask(name))
        real = c.prompt_tokens(tail) + after_message
        return p.filler(size - d - 20) + p.fact(name, code) + tail, code, f"{real} from end"

    def at_chunk_edge(size):
        """The needle's two tokens sit on either side of the last multiple of CHUNK."""
        name, code, edge = p.rng.choice(NAMES), p.code(), (size - 200) // CHUNK * CHUNK
        if edge == 0:
            return None
        lead = p.fact(name, "").rstrip()
        # The space before the digits is a token of its own.
        head = p.exact(edge - before_message - 2, after=lead)
        return head + " " + code + ".\n" + p.filler(size - edge - 60) + p.ask(name), code, f"across token {edge}"

    best = 0
    for size in sizes:
        cases = []
        for share in (0.1, 0.5, 0.9):
            text, code = p.needle(size, share)
            cases.append((text, code, f"{share:.0%}"))
        cases += [at_distance(size, d) for d in (120, SWA_WINDOW - 1, SWA_WINDOW, 140)]
        edge = at_chunk_edge(size)
        cases += [edge] if edge else []
        ttfts, missed = [], []
        req_timeout = max(c.timeout, 600) if size >= 60000 else None
        for text, code, where in cases:
            x = c.chat(text, 24, timeout=req_timeout)
            hit = x["ok"] and code in x["text"]
            ttfts.append(x["ttft"])
            if not hit:
                missed.append(where)
            r.row("long context, one needle", tokens=x["prompt"], needle=where, found=hit, ttft_s=round(x["ttft"], 3),
                  prefill_tok_s=round(x["prompt"] / x["ttft"]) if x["ttft"] else 0, cached=x["cached"], said=x["text"][:40] or x["error"][:80], wanted=code)
        r.check(not missed, f"needles_{size}", f"{len(cases) - len(missed)}/{len(cases)} exact, TTFT p50 {pct(ttfts, .5):.2f}s" + (f", missed at {missed}" if missed else ""))

        # Three facts at once, then enough output to time decoding and see that it stays coherent.
        names, codes = p.rng.sample(NAMES, 3), [p.code() for _ in range(3)]
        part = (size - 150) / 4
        text = "".join(p.filler(part) + p.fact(n, k) + ".\n" for n, k in zip(names, codes)) + p.filler(part)
        text += (f"\nWrite the vault codes of the projects {names[2]}, {names[0]} and {names[1]} in this order, one per line. "
                 "Then write the numbers from 1 to 60, separated by single spaces, on one line.")
        x = c.chat(text, 260, timeout=req_timeout)
        at = [x["text"].find(codes[i]) for i in (2, 0, 1)]
        right, counted = min(at) >= 0 and at == sorted(at), " ".join(map(str, range(1, 61))) in x["text"]
        r.check(x["ok"] and right, f"three_needles_{size}", f"codes in order: {right}, TTFT {x['ttft']:.2f}s, decode {x['tps']:.0f} tok/s", tail=x["text"][-80:])
        r.check(counted, f"long_output_{size}", "counts to 60 after the codes" if counted else "ends with " + short(x["text"][-70:]))
        r.row("long context, speed", tokens=x["prompt"], ttft_s=round(x["ttft"], 3), prefill_tok_s=round(x["prompt"] / max(x["ttft"], 1e-9)),
              decode_tok_s=round(x["tps"], 1), itl_p50_ms=round(x["gap"] * 1e3, 2), itl_max_ms=round(x["itl_max"] * 1e3, 1), out_tokens=x["tokens"])
        if not missed and right and counted:
            best = x["prompt"]
    r.add("INFO", "largest_fully_verified", f"{best} prompt tokens", tokens=best)


def flush(b):
    """Pushes every older prompt out of a cache that keeps one entry per sequence."""
    parallel([lambda t=b.p.filler(600): b.c.chat(t + "\nSay ok.", 2) for _ in range(b.max_seqs + 2)])


def agree(b, name, texts, foreign, detail):
    same = len(set(texts)) == 1
    if foreign and not same:
        detail += f"; other clients caused {foreign} tokens meanwhile, so this proves nothing"
    if not same:
        first = next(t for t in texts if t != texts[0])
        at = next((i for i, (x, y) in enumerate(zip(texts[0], first)) if x != y), min(len(texts[0]), len(first)))
        detail += f"; differs from character {at}: {short(texts[0][max(0, at - 15):at + 30], 50)} against {short(first[max(0, at - 15):at + 30], 50)}"
    return b.r.check(same, name, detail, soft=bool(foreign))


def kvcache(b):
    c, r, p = b.c, b.r, b.p
    size = min(8192, b.max_ctx - 300)

    # One prompt ten times.
    text, code = p.needle(size, 0.4, "Comet")
    text = text.replace("Answer with the six digits only.", "Give the code, then describe in three sentences what the records are about.")
    with Quiet(c) as q:
        runs = [c.chat(text, 100) for _ in range(10)]
    for i, x in enumerate(runs):
        r.row("8K prompt ten times", run=i + 1, tokens=x["prompt"], cached=x["cached"], ttft_s=round(x["ttft"], 3), decode_tok_s=round(x["tps"], 1), found=code in x["text"])
    cold, warm = runs[0]["ttft"], pct([x["ttft"] for x in runs[1:]], 0.5)
    r.check(all(x["ok"] and code in x["text"] for x in runs), "repeat_recall", f"{sum(code in x['text'] for x in runs)}/10 give the code")
    agree(b, "repeat_identical", [x["text"] for x in runs], q.foreign, f"{len({x['text'] for x in runs})} different texts in 10 runs")
    hits = [x["cached"] or 0 for x in runs[1:]]
    active = min(hits) > 0
    detail = f"cold TTFT {cold:.3f}s, warm {warm:.3f}s ({cold / max(warm, 1e-9):.1f}x), cached_tokens " + ("not reported" if runs[1]["cached"] is None else f"{runs[0]['cached']} then {min(hits)}-{max(hits)}")
    r.check(active and warm < cold / 2, "prefix_cache_works", detail, soft=not b.a.require_cache, cold=cold, warm=warm)
    r.check(all((x["cached"] or 0) < max(x["prompt"], 1) for x in runs), "cached_below_prompt", "cached_tokens never covers the whole prompt")

    # Same length and same ends, another code in the middle: a cache that trusts anything but the tokens gives the old code.
    wrong = []
    for _ in range(3):
        new = p.code()
        x = c.chat(text.replace(code, new), 40)
        if not x["ok"] or new not in x["text"] or code in x["text"]:
            wrong.append(f"wanted {new}, not {code}, got {short(x['text'] or x['error'], 40)}")
    r.check(not wrong, "edited_prompt", "3 edits in the middle, each answered with its own code" if not wrong else "; ".join(wrong))

    # A conversation, as an agent holds it.
    fact, turns, history, seen = p.code(), 12, [], []
    with Quiet(c) as q:
        for t in range(1, turns + 1):
            head = f"Remember this: {p.fact('Walnut', fact)}. " if t == 1 else ""
            ask = "What is the vault code of project Walnut? Six digits only." if t == turns else f"Which place does the first record of step {t} name? Answer in one sentence."
            history.append({"role": "user", "content": f"{head}Step {t}. Records:\n{p.filler(350)}{ask}"})
            x = c.chat(history, 60)
            seen.append((json.loads(json.dumps(history)), x))
            history.append({"role": "assistant", "content": x["text"]})
            r.row("12-turn conversation", turn=t, tokens=x["prompt"], cached=x["cached"], ttft_s=round(x["ttft"], 3), said=x["text"][:60] or x["error"][:60])
    r.check(all(x["ok"] for _, x in seen) and fact in seen[-1][1]["text"], "turn_12_recalls_turn_1", f"{seen[-1][1]['text']!r}, wanted {fact}, at {seen[-1][1]['prompt']} tokens")
    foreign = q.foreign
    for t in (2, 5, 8, 12):
        messages, x = seen[t - 1]
        flush(b)
        b.idle()
        with Quiet(c) as q:
            y, z = c.chat(messages, 60), c.chat(messages, 60)
        agree(b, f"turn_{t}_replay", [x["text"], y["text"], z["text"]], foreign or q.foreign, f"grown (cached {x['cached']}), after eviction (cached {y['cached']}), again (cached {z['cached']})")

    # Several questions about one long prefix.
    names, codes = NAMES[:4], [p.code() for _ in range(4)]
    prefix = "".join(p.fact(n, k) + ".\n" + p.filler(size / 4 - 40) for n, k in zip(names, codes))
    for how, run in (("in_turn", lambda js: [j() for j in js]), ("together", parallel)):
        got = run([lambda n=n: c.chat(prefix + p.ask(n), 24) for n in names])
        right = sum(x["ok"] and k in x["text"] for x, k in zip(got, codes))
        r.check(right == 4, f"four_suffixes_{how}", f"{right}/4 right, TTFT {', '.join(f'{x['ttft']:.2f}' for x in got)}s, cached {[x['cached'] for x in got]}")

    # More prompts than the server has sequences, then the first ones again.
    prompts = [p.needle(min(2048, size), 0.5) for _ in range(b.max_seqs + 4)]
    with Quiet(c) as q:
        first = [c.chat(t, 24) for t, _ in prompts]
        again = [c.chat(t, 24) for t, _ in prompts[:4] + prompts[-4:]]
    right = sum(k in x["text"] for x, (_, k) in zip(first + again, prompts + prompts[:4] + prompts[-4:]))
    r.check(right == len(first) + 8, "eviction_recall", f"{right}/{len(first) + 8} right over {len(prompts)} prompts and 8 returns, cached on return {[x['cached'] for x in again]}")
    moved = sum(x["text"] != y["text"] for x, y in zip(first[:4] + first[-4:], again))
    r.check(moved == 0, "eviction_identical", f"{moved}/8 returns differ from the first answer", soft=bool(q.foreign))

    # A prompt whose first attempt was cut off half way in.
    text, code = p.needle(size, 0.5)
    drop(c, {"messages": [{"role": "user", "content": text}], "max_tokens": 24}, chunks=0, wait=max(0.05, cold * 0.6))
    x = c.chat(text, 24)
    r.check(x["ok"] and code in x["text"], "retry_after_cut_prefill", f"{x['text'] or x['error']!r}, wanted {code}, cached {x['cached']}")


def drop(c, body, chunks=3, wait=0.0, reset=True, stream=True, path="/chat/completions"):
    """Sends a request, reads some events and hangs up, with a TCP reset if asked. Returns events read."""
    data = json.dumps({"model": c.model, "temperature": 0, "stream": stream, **NO_THINK, **body}).encode()
    seen = 0
    s = socket.create_connection((c.host, c.port), timeout=c.timeout)
    try:
        s.sendall(f"POST {c.prefix}{path} HTTP/1.1\r\nHost: {c.host}\r\nContent-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n".encode() + data)
        got = b""
        while chunks and seen < chunks:
            part = s.recv(65536)
            if not part:
                break
            got += part
            seen = got.count(b"data: ")
        if wait:
            time.sleep(wait)
        if reset:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    finally:
        s.close()
    return seen


def raw(c, data, half_close=False, timeout=15):
    """Sends bytes as they are. Returns the status code, 0 for a closed connection, -1 for no answer."""
    s = socket.create_connection((c.host, c.port), timeout=timeout)
    try:
        try:
            s.sendall(data)
            if half_close:
                s.shutdown(socket.SHUT_WR)
        except OSError:
            pass  # refused before it was all sent; the answer may still be there
        got = b""
        try:
            while b"\r\n" not in got:
                part = s.recv(4096)
                if not part:
                    break
                got += part
        except socket.timeout:
            return -1
        except OSError:
            pass
        head = got.split(b"\r\n")[0].split()
        return int(head[1]) if len(head) > 1 and head[1].isdigit() else 0
    finally:
        s.close()


def fuzz_cases(b):
    """Name, path, body and the status class to expect: 2, 4, or 0 for either."""
    hi = [{"role": "user", "content": "Say ok."}]
    chat, text = "/chat/completions", "/completions"

    def ask(**more):
        return {"model": b.c.model, "messages": hi, "max_tokens": 4, "temperature": 0, **NO_THINK, **more}

    def says(content, role="user"):
        return ask(messages=[{"role": role, "content": content}])
    limit = b.server_ctx or b.a.max_ctx
    tool = {"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}}}}
    call = {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f", "arguments": "{\"x\": 1}"}}]}
    return [
        # Fields that clients send and that must not hurt.
        *[(f"accepts {k}", chat, ask(**{k: v}), 2) for k, v in {
            "prompt_cache_key": "k1", "metadata": {"a": "b"}, "store": False, "user": "u", "seed": 1, "service_tier": "auto", "parallel_tool_calls": True,
            "frequency_penalty": 0, "presence_penalty": 0, "logit_bias": {}, "logprobs": False, "response_format": {"type": "text"}, "tools": [tool],
            "tool_choice": "auto", "stop": None, "n": 1, "top_k": -1, "top_p": 1, "max_completion_tokens": 3, "stream_options": None, "unknown_field": [1]}.items()],
        *[(f"effort {e}", chat, ask(reasoning_effort=e), 2) for e in ("none", "minimal", "low", "medium", "high", "xhigh", 50, None)],
        ("all fields at once", chat, ask(prompt_cache_key="k", metadata={"a": "b"}, store=True, seed=3, stream=True, stream_options={"include_usage": True}, top_p=0.9, temperature=0.7), 2),
        ("another model name", chat, ask(model="no-such-model"), 0),
        ("no model", chat, {k: v for k, v in ask().items() if k != "model"}, 0),
        ("content parts", chat, says([{"type": "text", "text": "Say"}, {"type": "text", "text": "ok"}]), 2),
        ("tool round trip", chat, ask(messages=hi + [call, {"role": "tool", "tool_call_id": "1", "content": "42"}], tools=[tool]), 2),
        ("system only", chat, says("Be brief.", "system"), 0), ("assistant last", chat, ask(messages=hi + [{"role": "assistant", "content": "o"}]), 0),
        ("developer role", chat, ask(messages=[{"role": "developer", "content": "Be brief."}] + hi), 2),
        ("control tokens as text", chat, says("<｜end▁of▁sentence｜><｜User｜><｜Assistant｜></think>"), 2),
        ("NUL and controls", chat, says("a\u0000b\u0001\u001f"), 2), ("one emoji", chat, says("👩‍👩‍👧‍👦" * 50), 2), ("whitespace only", chat, says(" \n\t"), 2),
        ("lone surrogate", chat, b'{"messages":[{"role":"user","content":"\\ud800"}],"max_tokens":2}', 0),
        ("one very long word", chat, says("a" * 20000), 2), ("many messages", chat, ask(messages=hi * 500), 0),
        # Bodies that are wrong.
        ("empty body", chat, b"", 4), ("cut-off JSON", chat, b'{"messages": [{"role": "user", "con', 4), ("not JSON", chat, b"hello", 4), ("array body", chat, b"[]", 4),
        ("null body", chat, b"null", 4), ("invalid UTF-8", chat, b'{"messages":[{"role":"user","content":"\xff\xfe"}],"max_tokens":2}', 0),
        ("NaN temperature", chat, b'{"messages":[{"role":"user","content":"x"}],"temperature":NaN}', 4), ("trailing comma", chat, b'{"messages":[{"role":"user","content":"x"},]}', 4),
        ("nested 200 deep", chat, b'{"metadata":' + b"[" * 200 + b"]" * 200 + b',"messages":[{"role":"user","content":"x"}],"max_tokens":2}', 0),
        ("nested 100000 deep", chat, b"[" * 100000, 4),
        ("no messages", chat, {"max_tokens": 2}, 4), ("empty messages", chat, ask(messages=[]), 4), ("messages null", chat, ask(messages=None), 4),
        ("messages text", chat, ask(messages="hi"), 4), ("message null", chat, ask(messages=[None]), 4), ("message number", chat, ask(messages=[1]), 4),
        ("no role", chat, ask(messages=[{"content": "x"}]), 4), ("bad role", chat, ask(messages=[{"role": "king", "content": "x"}]), 4),
        ("content number", chat, says(5), 4), ("content null", chat, says(None), 0), ("empty content", chat, says(""), 0),
        ("image part", chat, says([{"type": "image_url", "image_url": {"url": "data:,"}}]), 4), ("tools not a list", chat, ask(tools={}), 4), ("tool without name", chat, ask(tools=[{}]), 4),
        # Numbers at and past their limits.
        *[(f"max_tokens {v!r}", chat, ask(max_tokens=v), 4) for v in (0, -1, 1.5, "10", 2 ** 32, 2 ** 64, 1e100, limit * 2)],
        ("max_tokens null", chat, ask(max_tokens=None, stop=["k", "."]), 2),
        *[(f"temperature {v!r}", chat, ask(temperature=v), 4) for v in (-1, "hot", 1e308)], ("temperature 2", chat, ask(temperature=2), 2), ("temperature 1e-9", chat, ask(temperature=1e-9), 2),
        *[(f"top_p {v!r}", chat, ask(top_p=v, temperature=1), w) for v, w in ((0, 0), (-0.1, 4), (1.1, 4), (1e-12, 2))],
        *[(f"top_k {v!r}", chat, ask(top_k=v, temperature=1), w) for v, w in ((0, 2), (1, 2), (10 ** 9, 0), (1e30, 0), (1.5, 0), (2 ** 32, 0))],
        *[(f"seed {v!r}", chat, ask(seed=v, temperature=1), w) for v, w in ((0, 2), (2 ** 63, 0), (2 ** 64 - 1, 0), (2 ** 64, 0), (-1, 0), (1.5, 0))],
        *[(f"n {v!r}", chat, ask(n=v), w) for v, w in ((0, 4), (2, 0), (10 ** 6, 4))],
        ("effort 0", chat, ask(reasoning_effort=0), 4), ("effort 101", chat, ask(reasoning_effort=101), 4), ("effort unknown", chat, ask(reasoning_effort="silly"), 4),
        ("stop empty", chat, ask(stop=[""]), 4), ("stop 100 texts", chat, ask(stop=[str(i) for i in range(100)]), 0), ("stop long", chat, ask(stop="x" * 100000), 0),
        ("stop unicode", chat, ask(stop=["👩‍🚀", "é"]), 2), ("stream text", chat, ask(stream="yes"), 4), ("stream_options list", chat, ask(stream=True, stream_options=[1]), 0),
        # Text completions.
        ("prompt ids", text, {"prompt": [0, 19923, 14], "max_tokens": 2}, 2), ("prompt empty", text, {"prompt": "", "max_tokens": 2}, 0), ("prompt empty list", text, {"prompt": [], "max_tokens": 2}, 4),
        ("prompt missing", text, {"max_tokens": 2}, 4), ("prompt null", text, {"prompt": None, "max_tokens": 2}, 4), ("prompt list of texts", text, {"prompt": ["a", "b"], "max_tokens": 2}, 0),
        ("prompt id too big", text, {"prompt": [10 ** 9], "max_tokens": 2}, 4), ("prompt id negative", text, {"prompt": [-1], "max_tokens": 2}, 4), ("prompt id past 64 bits", text, {"prompt": [2 ** 70], "max_tokens": 2}, 4),
        # Length limits. Every id is one token, so these are exact.
        ("prompt fills all but one", text, {"prompt": [0] + [19923] * (limit - 2), "max_tokens": 1, "temperature": 0}, 2),
        ("prompt fills everything", text, {"prompt": [0] + [19923] * (limit - 1), "max_tokens": 1}, 4), ("prompt one too long", text, {"prompt": [0] + [19923] * limit, "max_tokens": 1}, 4),
        ("decode to the last slot", text, {"prompt": [0] + [19923] * (limit - 9), "max_tokens": 8, "temperature": 0}, 2),
        ("twice too long", chat, says("word " * (2 * limit)), 4), ("2 MB of text", chat, says("word " * 400000), 4), ("20 MB of text", chat, says("word " * 4000000), 4),
    ]


def chaos(b):
    c, r, p = b.c, b.r, b.p
    before = b.machine.read()
    long_answer = {"messages": [{"role": "user", "content": "Write a long story about a lighthouse."}], "max_tokens": 2000}
    big = {"messages": [{"role": "user", "content": p.filler(min(8000, b.max_ctx)) + "\nSummarise."}], "max_tokens": 200}
    waves = [
        ("reset_after_3_events", [lambda: drop(c, long_answer) for _ in range(10)]),
        ("close_after_3_events", [lambda: drop(c, long_answer, reset=False) for _ in range(10)]),
        ("reset_during_prefill", [lambda i=i: drop(c, big, chunks=0, wait=0.1 * i) for i in range(6)]),
        ("reset_while_queued", [lambda: drop(c, long_answer, chunks=0, wait=1.5) for _ in range(b.max_seqs * 2)]),
        ("reset_without_stream", [lambda: drop(c, long_answer, chunks=0, wait=0.5, stream=False) for _ in range(6)]),
    ]
    for name, jobs in waves:
        parallel(jobs)
        took = b.idle()
        h = c.health()
        r.check(took is not None, name, f"{len(jobs)} clients hung up; " + (f"all slots free after {took:.2f}s" if took is not None else f"still running={h.get('running')} waiting={h.get('waiting')}"), idle_s=took)
        b.alive(name + "_then_answer")
    after = b.machine.read()
    if "vram_mib" in before and "vram_mib" in after:
        grown = after["vram_mib"] - before["vram_mib"]
        r.check(grown <= 64, "disconnects_leak_no_vram", f"{grown:+.0f} MiB over all GPUs")

    # Everything at once.
    sizes = [s for s in (200, 4096, 8192, 16384) if s <= b.max_ctx]
    asked = [(s, *p.needle(s, p.rng.random())) for s in sizes for _ in range(16 // len(sizes))]
    p.rng.shuffle(asked)
    start = time.perf_counter()
    got = parallel([lambda t=t: c.chat(t, 24) for _, t, _ in asked])
    wall = time.perf_counter() - start
    for s in sizes:
        mine = [(x, k) for x, (z, _, k) in zip(got, asked) if z == s]
        r.row("mixed wave of 16", prompt=s, ok=sum(x["ok"] for x, _ in mine), right=sum(k in x["text"] for x, k in mine), of=len(mine),
              ttft_min_s=round(min(x["ttft"] for x, _ in mine), 2), ttft_max_s=round(max(x["ttft"] for x, _ in mine), 2))
    right = sum(x["ok"] and k in x["text"] for x, (_, _, k) in zip(got, asked))
    r.check(right == len(asked), "mixed_wave", f"{right}/{len(asked)} got their own code in {wall:.1f}s")
    small = [x["ttft"] for x, (s, _, _) in zip(got, asked) if s == sizes[0]]
    r.check(max(small) < 2.0, "short_prompts_not_starved", f"worst TTFT of a {sizes[0]}-token prompt behind long ones is {max(small):.2f}s", soft=True)

    # What a long prompt does to a reply that is already streaming.
    long = p.filler(sizes[-1]) + "\nSay ok."
    quiet = c.chat("Count from 1 to 200, separated by spaces.", 400)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        running = pool.submit(c.chat, "Count from 1 to 200, separated by spaces.", 400)
        time.sleep(0.5)
        x = c.chat(long, 2)
        busy = running.result()
    r.check(busy["ok"] and busy["itl_max"] < 0.2, "stream_during_prefill", f"longest pause between tokens {busy['itl_max'] * 1e3:.0f} ms while a {x['prompt']}-token prompt was read, "
            f"{quiet['itl_max'] * 1e3:.0f} ms without one", soft=busy["ok"])

    codes = [p.code() for _ in range(b.max_seqs * 3)]
    got = parallel([lambda k=k: c.chat(f"Repeat this number and nothing else: {k}", 12) for k in codes])
    right = sum(x["ok"] and k in x["text"] for x, k in zip(got, codes))
    r.check(right == len(codes), "three_times_oversubscribed", f"{right}/{len(codes)} right, TTFT p50 {pct([x['ttft'] for x in got], .5):.2f}s, worst {max(x['ttft'] for x in got):.2f}s")

    # Wrong and unusual requests.
    tally, odd = collections.Counter(), []
    for name, path, body, want in fuzz_cases(b):
        if any(s and s in name for s in b.a.skip.split(",")):
            r.add("SKIP", "fuzz: " + name, "asked for by --skip")
            continue
        streaming = isinstance(body, dict) and body.get("stream") is True
        code, reply = c.post(path, body, timeout=90)
        tally[code // 100 if code else 0] += 1
        said = reply if isinstance(reply, str) else json.dumps(reply)
        if code == 0 or code >= 500:
            r.add("FAIL", "fuzz: " + name, f"status {code or 'none'}: {short(said)}")
            time.sleep(0.5)
            b.steady()
        elif code == 200 and not streaming and not (isinstance(reply, dict) and reply.get("choices")):
            r.add("FAIL", "fuzz: " + name, f"200 without choices: {short(said)}")
        elif code >= 400 and not (isinstance(reply, dict) and reply.get("error")):
            odd.append(name)
            r.add("WARN", "fuzz: " + name, f"{code}, but not as a JSON error: {short(said)}")
        elif want and code // 100 != want:
            r.add("WARN", "fuzz: " + name, f"expected {want}xx, got {code}: {short(said)}")
    r.check(not tally[5] and not tally[0], "fuzz_statuses", ", ".join(f"{n}x {k}xx" if k else f"{n}x no answer" for k, n in sorted(tally.items())), **{str(k): n for k, n in tally.items()})

    # Bytes that are not good HTTP. A closed connection is a fair answer to these.
    ok = json.dumps({"messages": [{"role": "user", "content": "Say ok."}], "max_tokens": 2, **NO_THINK}).encode()
    post = f"POST {c.prefix}/chat/completions HTTP/1.1\r\nHost: x\r\n".encode()
    for name, data, half, fine in [
        ("GET on a POST route", f"GET {c.prefix}/chat/completions HTTP/1.1\r\nHost: x\r\n\r\n".encode(), False, {404, 405}),
        ("unknown path", b"GET /nope HTTP/1.1\r\nHost: x\r\n\r\n", False, {404}),
        ("chunked body", post + b"Transfer-Encoding: chunked\r\n\r\n" + f"{len(ok):x}\r\n".encode() + ok + b"\r\n0\r\n\r\n", False, {200}),
        ("expect 100-continue", post + f"Expect: 100-continue\r\nContent-Length: {len(ok)}\r\n\r\n".encode() + ok, False, {100, 200}),
        ("not HTTP", b"\x16\x03\x01\x02\x00\x01\x00" * 20 + b"\r\n\r\n", False, {0, 400}),
        ("negative length", post + b"Content-Length: -5\r\n\r\n", False, {0, 400}),
        ("two lengths", post + b"Content-Length: 5\r\nContent-Length: 7\r\n\r\nhello", False, {0, 400}),
        ("length and chunked", post + b"Content-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n", False, {0, 400}),
        ("body cut short", post + b"Content-Length: 500\r\n\r\n" + ok[:20], True, {0, 400}),
        ("200 KB header", b"GET /health HTTP/1.1\r\nHost: x\r\nX-A: " + b"a" * 200000 + b"\r\n\r\n", False, {0, 400, 413, 431}),
    ]:
        try:
            code = raw(c, data, half)
        except OSError as e:
            r.add("FAIL", "http: " + name, str(e))
            continue
        r.check(code < 500 and code != -1, "http: " + name, "no answer in 15s" if code == -1 else "connection closed" if code == 0 else f"status {code}", soft=code == 501) if code not in fine else r.add("PASS", "http: " + name, f"status {code}" if code else "connection closed")

    # Clients that open a connection and say nothing must not keep others out.
    idle = [socket.create_connection((c.host, c.port), timeout=5) for _ in range(200)]
    try:
        for s in idle[:100]:
            s.sendall(post + b"Content-Length: 100\r\n\r\n{")
        b.alive("200_silent_connections")
    finally:
        for s in idle:
            s.close()
    took = b.idle()
    r.check(took is not None, "server_ends_idle", f"idle after {took:.2f}s" if took is not None else "work is still open")
    b.alive("server_healthy_after_chaos")


def soak(b):
    c, r, p = b.c, b.r, b.p
    kinds = [("short", 0.4), ("chat", 0.25), ("2k", 0.15), ("8k", 0.1), ("abort", 0.1)]
    stop_at = time.perf_counter() + b.a.soak_sec
    lock, done, failures = threading.Lock(), [], []
    shared, shared_code = p.needle(min(8192, b.max_ctx - 100), 0.3)

    def one(rng, pr):
        kind = rng.choices([k for k, _ in kinds], [w for _, w in kinds])[0]
        if kind == "abort":
            drop(c, {"messages": [{"role": "user", "content": "Tell a long story."}], "max_tokens": 500}, reset=rng.random() < 0.5)
            return kind, None, True
        if kind == "short":
            x, y = rng.randint(100, 999), rng.randint(100, 999)
            res, want = c.chat(f"What is {x} + {y}? Number only.", 12), str(x + y)
        elif kind == "chat":
            res, want = c.chat(f"Explain in one paragraph how a {rng.choice(THINGS)} works.", 160), ""
        elif kind == "2k":
            text, want = pr.needle(2048, rng.random())
            res = c.chat(text, 24)
        elif rng.random() < 0.5:
            res, want = c.chat(shared, 24), shared_code
        else:
            text, want = pr.needle(min(8192, b.max_ctx - 100), rng.random())
            res = c.chat(text, 24)
        return kind, res, want in res["text"].replace(",", "")

    def worker(i):
        rng = random.Random(b.a.seed * 1000 + i)
        pr = object.__new__(Prompts)
        pr.c, pr.rng, pr.per_line = c, rng, p.per_line
        while time.perf_counter() < stop_at:
            at = time.perf_counter()
            try:
                kind, res, right = one(rng, pr)
            except OSError as e:
                time.sleep(0.2)
                kind, res, right = "socket", {"ok": False, "error": str(e), "text": ""}, False
            with lock:
                if res is not None:
                    done.append((at, kind, res, right))
                    if not res["ok"]:
                        failures.append(f"{kind}: {res['error'][:120]}")
                else:
                    done.append((at, kind, None, True))

    def probe():
        """Median seconds of one fixed request on an otherwise idle server."""
        b.idle(60)
        return pct([c.chat("Count from 1 to 40, separated by spaces.", 100)["total"] for _ in range(5)], .5)

    fresh = probe()
    stop_at = time.perf_counter() + b.a.soak_sec
    begin, base = time.perf_counter(), b.machine.read()
    r.add("INFO", "soak", f"{b.a.soak_sec}s with {b.a.soak_c} clients")
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(b.a.soak_c)]
    for t in threads:
        t.start()
    samples, lost = [], None
    while any(t.is_alive() for t in threads):
        time.sleep(max(0.2, min(10, stop_at - time.perf_counter())))
        now, m = {"t_s": round(time.perf_counter() - begin), **b.machine.read()}, c.metrics()
        for key, name in (("dshost_requests_running", "running"), ("dshost_requests_waiting", "waiting"), ("dshost_decode_tokens_per_second", "decode_tok_s"),
                          ('dshost_ttft_seconds_recent{quantile="0.95"}', "ttft_p95_s")):
            if key in m:
                now[name] = round(m[key], 2)
        now["requests"], now["failed"] = len(done), len(failures)
        try:
            b.steady()
        except ServerLost as e:
            lost, stop_at = e, 0
        samples.append(now)
        r.row("soak telemetry", **now)
        if time.perf_counter() >= stop_at:
            for t in threads:
                t.join()
    if lost:
        raise lost
    real = [d for d in done if d[2] is not None]
    r.check(real and not failures, "soak_no_failures", f"{len(done)} requests in {time.perf_counter() - begin:.0f}s, {len(done) - len(real)} of them aborted on purpose, {len(failures)} failed" + (f": {failures[:3]}" if failures else ""))
    wrong = [(k, x["text"][:40]) for _, k, x, ok in real if x["ok"] and not ok]
    r.check(not wrong, "soak_right_answers", f"{len(real) - len(wrong)}/{len(real)} right" + (f", wrong: {wrong[:4]}" if wrong else ""))
    third = b.a.soak_sec / 3
    for kind in ("short", "chat", "2k", "8k"):
        mine = [(at - begin, x) for at, k, x, _ in real if k == kind and x["ok"]]
        early, late = [x["total"] for t, x in mine if t < third], [x["total"] for t, x in mine if t >= 2 * third]
        r.row("soak latency", kind=kind, n=len(mine), ttft_p50_s=round(pct([x["ttft"] for _, x in mine], .5), 3), ttft_p95_s=round(pct([x["ttft"] for _, x in mine], .95), 3),
              total_p50_s=round(pct([x["total"] for _, x in mine], .5), 2), total_p95_s=round(pct([x["total"] for _, x in mine], .95), 2),
              early_p50_s=round(pct(early, .5), 2), late_p50_s=round(pct(late, .5), 2))
        # Latency depends on which prompts happen to run together, so a few requests say nothing about a trend.
        if min(len(early), len(late)) >= 30:
            a, z = pct(early, .5), pct(late, .5)
            r.check(z < 1.5 * a + 0.25, f"soak_steady_{kind}", f"median total {a:.2f}s in the first third, {z:.2f}s in the last")
        else:
            r.add("INFO", f"soak_steady_{kind}", f"only {len(early)} early and {len(late)} late requests, too few to compare")
    used = probe()
    r.check(used < 1.2 * fresh + 0.05, "soak_no_slowdown", f"a fixed request takes {fresh:.3f}s before the soak and {used:.3f}s after it")
    if "vram_mib" in base and samples:
        grown = max(s["vram_mib"] for s in samples) - base["vram_mib"]
        r.check(grown <= 64, "soak_no_vram_growth", f"{grown:+.0f} MiB at most, over all GPUs; hottest {max(s['temp_max_c'] for s in samples):.0f} C, {max(s['power_w'] for s in samples)} W together")
    if "rss_mib" in base and samples and "rss_mib" in samples[-1]:
        r.check(samples[-1]["rss_mib"] - base["rss_mib"] < 256, "soak_no_host_growth", f"{samples[-1]['rss_mib'] - base['rss_mib']:+d} MiB of host memory", soft=True)
    took = b.idle(60)
    r.check(took is not None, "soak_ends_idle", f"idle after {took:.2f}s" if took is not None else "work is still open")
    b.alive("server_healthy_after_soak")


def tic(b):
    c, r, p = b.c, b.r, b.p

    def wave(label, prompts, out):
        start = time.perf_counter()
        got = parallel([lambda t=t: c.chat(t, out) for t in prompts])
        wall = time.perf_counter() - start
        good = [x for x in got if x["ok"]]
        r.row("speed", load=label, ok=f"{len(good)}/{len(got)}", prompt=round(pct([x["prompt"] for x in good], .5)), out_tokens=sum(x["tokens"] for x in good), ttft_p50_s=round(pct([x["ttft"] for x in good], .5), 3),
              ttft_p95_s=round(pct([x["ttft"] for x in good], .95), 3), per_request_tok_s=round(pct([x["tps"] for x in good], .5), 1), total_tok_s=round(sum(x["tokens"] for x in good) / wall, 1), itl_p50_ms=round(pct([x["gap"] for x in good], .5) * 1e3, 2))
        r.check(len(good) == len(got), "speed " + label, f"{len(good)}/{len(got)} ok, {pct([x['tps'] for x in good], .5):.0f} tok/s each, {sum(x['tokens'] for x in good) / wall:.0f} tok/s together, TTFT p50 {pct([x['ttft'] for x in good], .5):.3f}s")
    for n in (1, 2, 4, 8, 16):
        wave(f"short c={n}", [f"Explain the {t} in detail, with an example." for t in p.rng.sample(THINGS, n)], 256)
    size = min(8000, b.max_ctx - 200)
    prompt = p.filler(size) + "\nDescribe the records above in detail."
    wave("8K cold", [prompt], 256)
    wave("8K repeated", [prompt], 256)
    wave("8K c=4", [p.filler(size) + "\nDescribe the records above in detail." for _ in range(4)], 128)


# ---------------------------------------------------------------- report

def cell(v):
    return "yes" if v is True else "NO" if v is False else "-" if v is None else str(v).replace("|", "\\|").replace("\n", " ")


def write_report(path, b, r, command):
    out = ["# Stress results", "", f"`{command}`, {time.strftime('%Y-%m-%d %H:%M', time.gmtime(r.started))} UTC. Server: {b.max_seqs} sequences of {b.server_ctx or '?'} tokens.", "",
           "| Suite | Passed | Failed | Warnings | Seconds |", "|---|---:|---:|---:|---:|"]
    out += [f"| {s} | {r.count('PASS', s)} | {r.count('FAIL', s)} | {r.count('WARN', s)} | {r.seconds.get(s, 0):.0f} |" for s in r.seconds]
    for title, status in (("Failures", "FAIL"), ("Warnings", "WARN"), ("Skipped", "SKIP")):
        rows = [x for x in r.checks if x["status"] == status]
        if rows:
            out += ["", "## " + title, ""] + [f"- **{x['suite']}: {x['name']}**: {x['detail']}" for x in rows]
    for name, rows in r.tables.items():
        keys = list(collections.OrderedDict((k, 0) for row in rows for k in row))
        out += ["", "## " + name[0].upper() + name[1:], "", "| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
        out += ["| " + " | ".join(cell(row.get(k)) for k in keys) + " |" for row in rows]
    out += ["", "## Every check", "", "| Suite | Check | Result | Detail |", "|---|---|---|---|"]
    out += [f"| {x['suite']} | {cell(x['name'])} | {x['status']} | {cell(x['detail'])} |" for x in r.checks]
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--suite", default="all", help="all, or some of " + ",".join(SUITES))
    ap.add_argument("--max-ctx", type=int, default=28000, help="longest prompt to try; capped by what the server reports")
    ap.add_argument("--timeout", type=int, default=300, help="per-request HTTP timeout in seconds (auto-scaled to >=600s for >=60K prompts)")
    ap.add_argument("--max-seqs", type=int, default=0, help="sequences the server runs at once; asked from /health by default")
    ap.add_argument("--soak-sec", type=int, default=60)
    ap.add_argument("--soak-c", type=int, default=8)
    ap.add_argument("--require-cache", action="store_true", help="fail, not just warn, when repeated prompts are not served from a prefix cache")
    ap.add_argument("--skip", default="", help="parts of names of fuzz cases to leave out, comma separated")
    ap.add_argument("--gpus", default="", help="GPUs to watch, as nvidia-smi -i takes them; asked from /health by default")
    ap.add_argument("--seed", type=int, default=0, help="0 picks one, so that nothing is in the server's cache yet")
    ap.add_argument("--json-out", default="stress.json")
    ap.add_argument("--report", default="stress_report.md")
    a = ap.parse_args()
    a.seed = a.seed or time.time_ns() % 10 ** 9
    wanted = SUITES if a.suite == "all" else a.suite.split(",")
    if set(wanted) - set(SUITES):
        ap.error("unknown suite in " + a.suite)
    c, r = Client(a.url, a.api_key, timeout=a.timeout), Results()
    try:
        c.model = json.loads(c.get(c.prefix + "/models")[1])["data"][0]["id"]
        b = Bench(a, c, r)
    except (OSError, ValueError, KeyError, RuntimeError, http.client.HTTPException) as e:
        print(f"{a.url} is not usable: {e}", file=sys.stderr)
        return 2
    print(f"{c.model} at {a.url}, seed {a.seed}", flush=True)
    for s in wanted:
        r.suite = s
        print(f"\n== {s}", flush=True)
        start = time.perf_counter()
        lost = None
        try:
            b.steady()
            globals()[s](b)
            b.steady()
        except ServerLost as e:
            lost = e
            r.add("FAIL", "server_lost", f"{e}. It crashed or was restarted; its log knows which. The rest of this suite did not run.")
        except Exception as e:  # one broken suite must not hide the others
            traceback.print_exc()
            r.add("FAIL", "suite_crashed", f"{type(e).__name__}: {e}")
        r.seconds[s] = time.perf_counter() - start
        with open(a.json_out, "w") as f:
            json.dump({"url": a.url, "model": c.model, "seed": a.seed, "max_ctx": b.max_ctx, "server_max_seq_len": b.server_ctx, "max_seqs": b.max_seqs, "started": r.started,
                       "seconds": r.seconds, "failed": r.count("FAIL"), "checks": r.checks, "tables": r.tables}, f, indent=1)
        write_report(a.report, b, r, "run_stress.py " + " ".join(sys.argv[1:]))
        if lost and not b.recover():
            print("the server did not come back", file=sys.stderr)
            break
    print(f"\n{r.count('PASS')} passed, {r.count('FAIL')} failed, {r.count('WARN')} warnings. {a.report}, {a.json_out}")
    return 1 if r.count("FAIL") else 0


if __name__ == "__main__":
    sys.exit(main())
