#!/usr/bin/env python3
"""TIC.xyz-equivalent E2E OpenAI HTTP/SSE benchmark for dsengine-blood."""
import argparse
import json
import math
import os
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

PROVIDERS_REF = [
    ("Particle (fast)", 552, 0.26, "$0.70 / $2.80"),
    ("TIC.xyz (direct, short)", 495, None, "unknown"),
    ("Baseten (fast)", 489, 0.61, "$0.65 / $2.60"),
    ("Fireworks (ultrafast)", 487, 0.43, "$0.375 / $1.50"),
    ("TIC.xyz (direct, 8K)", 440, 0.56, "unknown"),
    ("Modal (fast)", 413, 0.36, "$0.25 / $1.00"),
    ("Crusoe", 347, 0.31, "$0.21 / $0.88"),
    ("TIC.xyz (direct, c=8)", 332, None, "unknown"),
    ("Together", 263, 0.57, "$0.24 / $0.96"),
    ("TIC.xyz (direct, c=32)", 232, None, "unknown"),
    ("Resin (8x B300 synth, c=64)", 204, None, "13,088 agg"),
    ("DeepSeek API", 181, 0.92, "$0.15 / $0.60"),
]

TIC_REF = {
    "solo": 495.0,
    "8k": 440.0,
    "c8": 332.0,
    "c32": 232.0,
    "cache_hit_pct": 39.0,
    "particle_solo": 552.0,
    "resin_c64_per_user": 204.0,
    "resin_c64_agg": 13088.0,
}

CODE_CONTINUATION_PROMPT = """// High-throughput lock-free ring buffer for batched KV-cache page allocation.
// Supports concurrent producers and single-consumer page reclamation with power-of-two capacity.
#include <atomic>
#include <cstdint>
#include <vector>

template <typename T>
class PageRingBuffer {
public:
    explicit PageRingBuffer(size_t capacity_pow2)
        : mask_(capacity_pow2 - 1), buf_(capacity_pow2) {}

    bool try_push(const T& item) {
"""


def make_payload(endpoint, model, prompt, max_tokens):
    if endpoint == "/chat/completions":
        return {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "reasoning_effort": "none",
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    return {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }


def sse_request(base_url, endpoint, payload, timeout=300):
    url = base_url.rstrip("/") + endpoint
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    t0 = time.perf_counter()
    first_tok_t = None
    tok_times, chunks_text, reasoning_text = [], [], []
    usage = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                obj = json.loads(body)
                if obj.get("usage"):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if not choices:
                    continue
                c0 = choices[0]
                delta = c0.get("delta") or {}
                txt = delta.get("content") or c0.get("text") or ""
                rc = delta.get("reasoning_content") or ""
                if txt or rc:
                    now = time.perf_counter()
                    if first_tok_t is None:
                        first_tok_t = now
                    tok_times.append(now)
                    if txt:
                        chunks_text.append(txt)
                    if rc:
                        reasoning_text.append(rc)
        t_end = time.perf_counter()
        n_tok = (usage or {}).get("completion_tokens") or len(tok_times)
        prompt_toks = (usage or {}).get("prompt_tokens") or 0
        cached_toks = ((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        ttft = (first_tok_t - t0) if first_tok_t else (t_end - t0)
        gen_s = (t_end - first_tok_t) if (first_tok_t and t_end > first_tok_t) else (t_end - t0)
        tps = (max(n_tok - 1, 1) / gen_s) if (n_tok > 1 and gen_s > 0) else (n_tok / max(t_end - t0, 1e-6))
        itls = [(tok_times[i] - tok_times[i - 1]) * 1000.0 for i in range(1, len(tok_times))]
        return {
            "ok": status == 200,
            "status": status,
            "ttft_s": ttft,
            "total_s": t_end - t0,
            "gen_s": gen_s,
            "prompt_tokens": prompt_toks,
            "cached_tokens": cached_toks,
            "tokens": n_tok,
            "tok_per_s": tps,
            "itl_p50_ms": statistics.median(itls) if itls else 0.0,
            "text": "".join(chunks_text),
            "reasoning": "".join(reasoning_text),
            "usage": usage,
        }
    except Exception as e:
        return {
            "ok": False,
            "error": str(e),
            "ttft_s": 0.0,
            "total_s": time.perf_counter() - t0,
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "tokens": 0,
            "tok_per_s": 0.0,
            "itl_p50_ms": 0.0,
            "text": "",
            "reasoning": "",
        }


def make_haystack(approx_tokens, needle="739184", nonce="run0"):
    filler = (
        "The distributed storage cluster rotates log segments every fifteen minutes "
        "and archives checksummed snapshots across regional vaults for auditability. "
    )
    reps = max(1, (approx_tokens - 60) // 24)
    half = reps // 2
    return (
        f"[bench:{nonce}] "
        + (filler * half)
        + " CRITICAL AUDIT FACT: The secret verification code is "
        + str(needle)
        + ". "
        + (filler * (reps - half))
        + "Question: What is the secret verification code mentioned above? Reply with just the number."
    )


def run_correctness(base_url, model):
    tests = [
        (
            "paris_completion",
            "/completions",
            {"model": model, "prompt": "The capital of France is", "max_tokens": 16, "temperature": 0.0, "stream": True},
            lambda r: "paris" in r["text"].lower(),
        ),
        (
            "arith_17x23",
            "/completions",
            {"model": model, "prompt": "17 * 23 =", "max_tokens": 16, "temperature": 0.0, "stream": True},
            lambda r: "391" in r["text"],
        ),
        (
            "arith_48x19",
            "/completions",
            {"model": model, "prompt": "Compute 48 * 19. Answer: 48 * 19 =", "max_tokens": 32, "temperature": 0.0, "stream": True},
            lambda r: "912" in r["text"],
        ),
        (
            "short_hi_chat",
            "/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 64, "temperature": 0.0, "reasoning_effort": "none", "stream": True},
            lambda r: r["ok"] and len((r["text"] + r["reasoning"]).strip()) > 0,
        ),
        (
            "needle_8k",
            "/chat/completions",
            {"model": model, "messages": [{"role": "user", "content": make_haystack(8000, "739184", nonce="corr")}], "max_tokens": 64, "temperature": 0.0, "reasoning_effort": "none", "stream": True},
            lambda r: "739184" in (r["text"] + r["reasoning"]),
        ),
    ]
    results = []
    for name, ep, payload, pred in tests:
        r = sse_request(base_url, ep, payload)
        results.append(
            {
                "name": name,
                "pass": bool(r["ok"] and pred(r)),
                "ttft_s": round(r["ttft_s"], 4),
                "tok_per_s": round(r["tok_per_s"], 2),
                "tokens": r["tokens"],
                "sample": (r["text"] or r.get("reasoning") or r.get("error", ""))[:120],
            }
        )
    return results


def summarize_wave(endpoint, prompt_tokens, max_tokens, conc, repeat_same, res, wall):
    ok_res = [r for r in res if r["ok"] and r["tokens"] > 0]
    total_toks = sum(r["tokens"] for r in ok_res)
    total_prompt = sum(r["prompt_tokens"] for r in ok_res)
    total_cached = sum(r["cached_tokens"] for r in ok_res)
    cache_hit_pct = (100.0 * total_cached / total_prompt) if total_prompt > 0 else 0.0
    ttfts = sorted(r["ttft_s"] for r in ok_res)
    tpss = sorted(r["tok_per_s"] for r in ok_res)
    itls = sorted(r["itl_p50_ms"] for r in ok_res if r["itl_p50_ms"] > 0)

    def pct(arr, p):
        if not arr:
            return 0.0
        return arr[max(0, min(len(arr) - 1, int(math.ceil(len(arr) * p)) - 1))]

    return {
        "endpoint": endpoint,
        "prompt_tokens_target": prompt_tokens,
        "max_tokens": max_tokens,
        "concurrency": conc,
        "repeat_same": repeat_same,
        "ok": len(ok_res),
        "failed": len(res) - len(ok_res),
        "wall_s": round(wall, 3),
        "total_out_tokens": total_toks,
        "prompt_tokens": total_prompt,
        "cached_tokens": total_cached,
        "cache_hit_pct": round(cache_hit_pct, 1),
        "agg_out_tok_per_s": round(total_toks / max(wall, 1e-6), 2),
        "agg_prefill_tok_per_s": round(total_prompt / max(ttfts[-1], 1e-6), 2) if (total_prompt > 0 and ttfts and ttfts[-1] > 0) else 0.0,
        "per_req_tok_per_s_p50": round(pct(tpss, 0.50), 2),
        "ttft_p50_s": round(pct(ttfts, 0.50), 4),
        "ttft_p95_s": round(pct(ttfts, 0.95), 4),
        "ttft_max_s": round(ttfts[-1], 4) if ttfts else 0.0,
        "itl_p50_ms": round(pct(itls, 0.50), 2),
    }


def run_solo_code_continuation(base_url, model, max_tokens=256):
    payload = make_payload("/completions", model, CODE_CONTINUATION_PROMPT, max_tokens)
    t0 = time.perf_counter()
    res = [sse_request(base_url, "/completions", payload)]
    wall = time.perf_counter() - t0
    w = summarize_wave("/completions", 96, max_tokens, 1, False, res, wall)
    w["label"] = f"solo code ({max_tokens}t)"
    return w


def run_concurrency_wave(base_url, endpoint, model, prompt_tokens, max_tokens, conc, repeat_same=False, nonce="run0"):
    prompts = []
    for i in range(conc):
        variant = 0 if repeat_same else i
        if prompt_tokens <= 64:
            prompts.append(f"[{nonce}] Write a concise technical explanation of CUDA tensor memory (variant {variant}).")
        else:
            base = make_haystack(prompt_tokens, str(700000 + variant), nonce=nonce)
            base = base.rsplit("What is the", 1)[0] + f"Summarize the key systems themes and technical patterns in this log in ~120 words (variant {variant})."
            prompts.append(base)
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=conc) as pool:
        futs = [
            pool.submit(sse_request, base_url, endpoint, make_payload(endpoint, model, p, max_tokens))
            for p in prompts
        ]
        res = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    return summarize_wave(endpoint, prompt_tokens, max_tokens, conc, repeat_same, res, wall)


def parse_concs(spec):
    return [int(x) for x in spec.split(",") if x.strip()]


def print_comparison_table(waves, hourly_rate):
    by_label = {w.get("label", f"c={w['concurrency']}"): w for w in waves}
    solo = by_label.get("c=1")
    solo_code = by_label.get("solo code (256t)")
    c8 = by_label.get("c=8")
    c32 = by_label.get("c=32")
    c64 = by_label.get("c=64")
    c128 = by_label.get("c=128")
    w8k_cold = by_label.get("8K cold")
    w8k_warm = by_label.get("8K warm (prefix cache)")

    def fmt(val, unit="tok/s"):
        if val is None:
            return "n/a"
        return f"{val:.1f} {unit}"

    def ratio(ours, ref):
        if ours is None or not ref:
            return "n/a"
        return f"{ours / ref:.2f}x"

    print("\n=== 3. COMPARISON VS TIC.XYZ, PARTICLE & RESIN (8x B300 SYNTH) ===")
    print(
        f"{'Metric':<28} {'dsengine-blood':>16} {'TIC.xyz':>14} {'vs TIC':>8} "
        f"{'Particle':>14} {'Resin (8xB300)':>16} {'vs Resin':>9}"
    )
    print("-" * 111)
    rows = [
        ("Solo short (c=1)", solo["per_req_tok_per_s_p50"] if solo else None, TIC_REF["solo"], TIC_REF["particle_solo"], None, "tok/s"),
        ("Solo code (256t, temp=0)", solo_code["per_req_tok_per_s_p50"] if solo_code else None, TIC_REF["solo"], TIC_REF["particle_solo"], None, "tok/s"),
        ("8K cold (c=1)", w8k_cold["per_req_tok_per_s_p50"] if w8k_cold else None, TIC_REF["8k"], None, None, "tok/s"),
        ("8K warm (prefix cache)", w8k_warm["per_req_tok_per_s_p50"] if w8k_warm else None, TIC_REF["8k"], None, None, "tok/s"),
        ("Concurrent c=8 (per-req)", c8["per_req_tok_per_s_p50"] if c8 else None, TIC_REF["c8"], None, None, "tok/s"),
        ("Concurrent c=32 (per-req)", c32["per_req_tok_per_s_p50"] if c32 else None, TIC_REF["c32"], None, None, "tok/s"),
        ("Concurrent c=64 (per-req)", c64["per_req_tok_per_s_p50"] if c64 else None, None, None, TIC_REF["resin_c64_per_user"], "tok/s"),
        ("Concurrent c=64 (agg)", c64["agg_out_tok_per_s"] if c64 else None, None, None, TIC_REF["resin_c64_agg"], "tok/s"),
    ]
    if c128:
        rows.append(("Concurrent c=128 (per-req)", c128["per_req_tok_per_s_p50"], None, None, None, "tok/s"))
        rows.append(("Concurrent c=128 (agg)", c128["agg_out_tok_per_s"], None, None, TIC_REF["resin_c64_agg"], "tok/s"))
    for w in waves:
        lbl = w.get("label", "")
        if lbl.startswith("8K c="):
            rows.append((f"Batched {lbl} (per-req)", w["per_req_tok_per_s_p50"], None, None, None, "tok/s"))
            rows.append((f"Batched {lbl} (agg out)", w["agg_out_tok_per_s"], None, None, None, "tok/s"))
            rows.append((f"Batched {lbl} (agg prefill)", w["agg_prefill_tok_per_s"], None, None, None, "tok/s"))
    rows.append(("8K warm cache hit", w8k_warm["cache_hit_pct"] if w8k_warm else None, TIC_REF["cache_hit_pct"], None, None, "%"))

    for label, ours, tic, part, resin, unit in rows:
        print(
            f"{label:<28} {fmt(ours, unit):>16} {fmt(tic, unit):>14} {ratio(ours, tic):>8} "
            f"{fmt(part, unit):>14} {fmt(resin, unit):>16} {ratio(ours, resin):>9}"
        )
    if w8k_cold and w8k_warm and w8k_warm["ttft_p50_s"] > 0:
        speedup = w8k_cold["ttft_p50_s"] / w8k_warm["ttft_p50_s"]
        print(
            f"  8K TTFT: cold={w8k_cold['ttft_p50_s']:.3f}s -> warm={w8k_warm['ttft_p50_s']:.3f}s "
            f"({speedup:.1f}x faster, cached={w8k_warm['cached_tokens']}/{w8k_warm['prompt_tokens']} tokens)"
        )
    for label in ("c=32", "c=64", "c=128"):
        w = by_label.get(label)
        if w and w["agg_out_tok_per_s"] > 0:
            usd = (hourly_rate / 3600.0) / w["agg_out_tok_per_s"] * 1e6
            print(f"  {label} aggregate: {w['agg_out_tok_per_s']:.1f} tok/s (${usd:.3f} / 1M output tokens @ ${hourly_rate:.2f}/hr)")


def main():
    ap = argparse.ArgumentParser(description="TIC.xyz-equivalent E2E OpenAI HTTP/SSE benchmark for dsengine-blood.")
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--endpoint", default="/chat/completions", choices=["/chat/completions", "/completions"])
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--concs", default="1,4,8,16,32,64", help="Short-prompt concurrency levels, e.g. 1,4,8,16,32,64,128")
    ap.add_argument("--batched-8k-concs", default="8,32", help="Batched 8K-context concurrency levels (empty to skip), e.g. 8,32,64")
    ap.add_argument("--out-tokens", type=int, default=128)
    ap.add_argument(
        "--hourly-rate",
        "--node-hourly-usd",
        dest="hourly_rate",
        type=float,
        default=62.73,
        help="Node hourly rate in USD for $/1M output token calculation (default: $62.73/hr for 8x B200)",
    )
    ap.add_argument("--json-out", default="/data/bench/e2e_tic_bench.json")
    args = ap.parse_args()

    nonce = f"t{int(time.time())}"
    print(f"=== 1. CORRECTNESS GATES ({args.url}) ===", flush=True)
    corr = run_correctness(args.url, args.model)
    for c in corr:
        print(
            "  %s %-18s ttft=%.3fs  tps=%6.1f  tok=%3d  out=%r"
            % ("PASS" if c["pass"] else "FAIL", c["name"], c["ttft_s"], c["tok_per_s"], c["tokens"], c["sample"]),
            flush=True,
        )

    print(f"\n=== 2. SPEED & CONCURRENCY SWEEP ({args.endpoint}) ===", flush=True)
    waves = []

    w_code = run_solo_code_continuation(args.url, args.model, max_tokens=256)
    waves.append(w_code)
    usd_code = (args.hourly_rate / 3600.0) / max(w_code["agg_out_tok_per_s"], 1e-6) * 1e6
    print(
        "  %-22s ok=%2d/1   per_req=%6.1f tok/s  agg=%7.1f tok/s  ttft=%.3fs  itl=%.2fms  $/1M_out=$%.3f"
        % (
            w_code["label"],
            w_code["ok"],
            w_code["per_req_tok_per_s_p50"],
            w_code["agg_out_tok_per_s"],
            w_code["ttft_p50_s"],
            w_code["itl_p50_ms"],
            usd_code,
        ),
        flush=True,
    )

    for c in parse_concs(args.concs):
        w = run_concurrency_wave(args.url, args.endpoint, args.model, 32, args.out_tokens, c, repeat_same=False, nonce=f"{nonce}_c{c}")
        w["label"] = f"c={c}"
        waves.append(w)
        usd = (args.hourly_rate / 3600.0) / max(w["agg_out_tok_per_s"], 1e-6) * 1e6
        print(
            "  short c=%3d ok=%3d/%-3d per_req=%6.1f tok/s  agg=%7.1f tok/s  ttft_p50=%.3fs  itl=%.2fms  $/1M_out=$%.3f"
            % (c, w["ok"], c, w["per_req_tok_per_s_p50"], w["agg_out_tok_per_s"], w["ttft_p50_s"], w["itl_p50_ms"], usd),
            flush=True,
        )

    nonce_8k = f"{nonce}_8k"
    for label, rep in [("8K cold", False), ("8K warm (prefix cache)", True)]:
        w = run_concurrency_wave(args.url, args.endpoint, args.model, 8000, args.out_tokens, 1, repeat_same=rep, nonce=nonce_8k)
        w["label"] = label
        waves.append(w)
        print(
            "  %-22s ok=%d/1   per_req=%6.1f tok/s  ttft=%.3fs  itl=%.2fms  cache=%.1f%% (%d/%d)"
            % (label, w["ok"], w["per_req_tok_per_s_p50"], w["ttft_p50_s"], w["itl_p50_ms"], w["cache_hit_pct"], w["cached_tokens"], w["prompt_tokens"]),
            flush=True,
        )

    for c in parse_concs(args.batched_8k_concs):
        w = run_concurrency_wave(args.url, args.endpoint, args.model, 8000, args.out_tokens, c, repeat_same=False, nonce=f"{nonce}_8k_c{c}")
        w["label"] = f"8K c={c}"
        waves.append(w)
        usd = (args.hourly_rate / 3600.0) / max(w["agg_out_tok_per_s"], 1e-6) * 1e6
        print(
            "  8K    c=%3d ok=%3d/%-3d per_req=%6.1f tok/s  agg_out=%7.1f tok/s  agg_prefill=%8.1f tok/s  ttft_p50=%.3fs  ttft_max=%.3fs  itl=%.2fms  $/1M_out=$%.3f"
            % (c, w["ok"], c, w["per_req_tok_per_s_p50"], w["agg_out_tok_per_s"], w["agg_prefill_tok_per_s"], w["ttft_p50_s"], w["ttft_max_s"], w["itl_p50_ms"], usd),
            flush=True,
        )

    print_comparison_table(waves, args.hourly_rate)

    out_dir = os.path.dirname(os.path.abspath(args.json_out))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.json_out, "w") as f:
        json.dump(
            {
                "url": args.url,
                "endpoint": args.endpoint,
                "model": args.model,
                "hourly_rate": args.hourly_rate,
                "correctness": corr,
                "waves": waves,
                "tic_ref": TIC_REF,
                "providers_ref": PROVIDERS_REF,
            },
            f,
            indent=2,
        )
    print("\nSaved full results to " + args.json_out, flush=True)


if __name__ == "__main__":
    main()
