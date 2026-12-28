#!/usr/bin/env python3
"""TIC.xyz-equivalent E2E OpenAI HTTP/SSE benchmark for dsengine-blood."""
import argparse, json, math, statistics, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

PROVIDERS_REF = [
    ("Particle (fast)", 552, 0.26, "$0.70 / $2.80"),
    ("TIC (direct, short)", 495, None, "unknown"),
    ("Baseten (fast)", 489, 0.61, "$0.65 / $2.60"),
    ("Fireworks (ultrafast)", 487, 0.43, "$0.375 / $1.50"),
    ("TIC (direct, 8K)", 440, 0.56, "unknown"),
    ("Modal (fast)", 413, 0.36, "$0.25 / $1.00"),
    ("Crusoe", 347, 0.31, "$0.21 / $0.88"),
    ("Together", 263, 0.57, "$0.24 / $0.96"),
    ("DeepSeek API", 181, 0.92, "$0.15 / $0.60"),
]

def sse_request(base_url, endpoint, payload, timeout=180):
    url = base_url.rstrip("/") + endpoint
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", "Accept": "text/event-stream"}, method="POST")
    t0 = time.perf_counter()
    first_tok_t = None
    tok_times, chunks_text, reasoning_text = [], [], []
    usage = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"): continue
                body = line[5:].strip()
                if body == "[DONE]": break
                obj = json.loads(body)
                if obj.get("usage"): usage = obj["usage"]
                choices = obj.get("choices") or []
                if not choices: continue
                c0 = choices[0]
                delta = c0.get("delta") or {}
                txt = delta.get("content") or c0.get("text") or ""
                rc = delta.get("reasoning_content") or ""
                if txt or rc:
                    now = time.perf_counter()
                    if first_tok_t is None: first_tok_t = now
                    tok_times.append(now)
                    if txt: chunks_text.append(txt)
                    if rc: reasoning_text.append(rc)
        t_end = time.perf_counter()
        n_tok = (usage or {}).get("completion_tokens") or len(tok_times)
        ttft = (first_tok_t - t0) if first_tok_t else (t_end - t0)
        gen_s = (t_end - first_tok_t) if (first_tok_t and t_end > first_tok_t) else (t_end - t0)
        tps = (max(n_tok - 1, 1) / gen_s) if (n_tok > 1 and gen_s > 0) else (n_tok / max(t_end - t0, 1e-6))
        itls = [(tok_times[i] - tok_times[i - 1]) * 1000.0 for i in range(1, len(tok_times))]
        return {"ok": status == 200, "status": status, "ttft_s": ttft, "total_s": t_end - t0, "gen_s": gen_s, "tokens": n_tok, "tok_per_s": tps, "itl_p50_ms": statistics.median(itls) if itls else 0.0, "text": "".join(chunks_text), "reasoning": "".join(reasoning_text), "usage": usage}
    except Exception as e:
        return {"ok": False, "error": str(e), "ttft_s": 0.0, "total_s": time.perf_counter() - t0, "tokens": 0, "tok_per_s": 0.0, "text": "", "reasoning": ""}

def make_haystack(approx_tokens, needle="739184"):
    filler = "The distributed storage cluster rotates log segments every fifteen minutes and archives checksummed snapshots across regional vaults for auditability. "
    reps = max(1, (approx_tokens - 60) // 24)
    half = reps // 2
    return (filler * half) + " CRITICAL AUDIT FACT: The secret verification code is " + str(needle) + ". " + (filler * (reps - half)) + "Question: What is the secret verification code mentioned above? Reply with just the number."

def run_correctness(base_url, model):
    tests = [
        ("paris_completion", "/completions", {"model": model, "prompt": "The capital of France is", "max_tokens": 16, "temperature": 0.0, "stream": True}, lambda r: "paris" in r["text"].lower()),
        ("arith_17x23", "/completions", {"model": model, "prompt": "17 * 23 =", "max_tokens": 16, "temperature": 0.0, "stream": True}, lambda r: "391" in r["text"]),
        ("arith_48x19", "/completions", {"model": model, "prompt": "Compute 48 * 19. Answer: 48 * 19 =", "max_tokens": 16, "temperature": 0.0, "stream": True}, lambda r: "912" in r["text"]),
        ("short_hi_chat", "/chat/completions", {"model": model, "messages": [{"role": "user", "content": "Hi"}], "max_tokens": 64, "temperature": 0.0, "stream": True}, lambda r: r["ok"] and len((r["text"] + r["reasoning"]).strip()) > 0),
        ("needle_8k", "/chat/completions", {"model": model, "messages": [{"role": "user", "content": make_haystack(8000, "739184")}], "max_tokens": 64, "temperature": 0.0, "stream": True}, lambda r: "739184" in (r["text"] + r["reasoning"])),
    ]
    results = []
    for name, ep, payload, pred in tests:
        r = sse_request(base_url, ep, payload)
        results.append({"name": name, "pass": bool(r["ok"] and pred(r)), "ttft_s": round(r["ttft_s"], 4), "tok_per_s": round(r["tok_per_s"], 2), "tokens": r["tokens"], "sample": (r["text"] or r.get("reasoning") or r.get("error", ""))[:120]})
    return results

def run_concurrency_wave(base_url, model, prompt_tokens, max_tokens, conc, repeat_same=False):
    prompts = []
    for i in range(conc):
        if prompt_tokens <= 64:
            prompts.append("Write a concise technical explanation of CUDA tensor memory (variant %d)." % (0 if repeat_same else i))
        else:
            prompts.append(make_haystack(prompt_tokens, str(700000 + (0 if repeat_same else i))))
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=conc) as pool:
        futs = [pool.submit(sse_request, base_url, "/completions", {"model": model, "prompt": p, "max_tokens": max_tokens, "temperature": 0.0, "stream": True}) for p in prompts]
        res = [f.result() for f in futs]
    wall = time.perf_counter() - t0
    ok_res = [r for r in res if r["ok"] and r["tokens"] > 0]
    total_toks = sum(r["tokens"] for r in ok_res)
    ttfts = sorted(r["ttft_s"] for r in ok_res)
    tpss = sorted(r["tok_per_s"] for r in ok_res)
    itls = sorted(r["itl_p50_ms"] for r in ok_res if r["itl_p50_ms"] > 0)
    def pct(arr, p):
        if not arr: return 0.0
        return arr[max(0, min(len(arr) - 1, int(math.ceil(len(arr) * p)) - 1))]
    return {"prompt_tokens_target": prompt_tokens, "max_tokens": max_tokens, "concurrency": conc, "repeat_same": repeat_same, "ok": len(ok_res), "failed": len(res) - len(ok_res), "wall_s": round(wall, 3), "total_out_tokens": total_toks, "agg_out_tok_per_s": round(total_toks / max(wall, 1e-6), 2), "per_req_tok_per_s_p50": round(pct(tpss, 0.50), 2), "ttft_p50_s": round(pct(ttfts, 0.50), 4), "ttft_p95_s": round(pct(ttfts, 0.95), 4), "itl_p50_ms": round(pct(itls, 0.50), 2)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--concs", default="1,4,8,16")
    ap.add_argument("--out-tokens", type=int, default=128)
    ap.add_argument("--node-hourly-usd", type=float, default=48.49)
    ap.add_argument("--json-out", default="/data/bench/e2e_tic_bench.json")
    args = ap.parse_args()
    print("=== 1. CORRECTNESS GATES ===", flush=True)
    corr = run_correctness(args.url, args.model)
    for c in corr:
        print("  %s %-18s ttft=%.3fs  tps=%6.1f  tok=%3d  out=%r" % ("PASS" if c["pass"] else "FAIL", c["name"], c["ttft_s"], c["tok_per_s"], c["tokens"], c["sample"]), flush=True)
    print("\n=== 2. SPEED & CONCURRENCY SWEEP ===", flush=True)
    waves = []
    for c in [int(x) for x in args.concs.split(",") if x.strip()]:
        w = run_concurrency_wave(args.url, args.model, 32, args.out_tokens, c, repeat_same=False)
        waves.append(w)
        usd = (args.node_hourly_usd / 3600.0) / max(w["agg_out_tok_per_s"], 1e-6) * 1e6
        print("  short c=%2d ok=%d/%d  per_req=%6.1f tok/s  agg=%7.1f tok/s  ttft_p50=%.3fs  itl=%.2fms  $/1M_out=$%.3f" % (c, w["ok"], c, w["per_req_tok_per_s_p50"], w["agg_out_tok_per_s"], w["ttft_p50_s"], w["itl_p50_ms"], usd), flush=True)
    for label, rep in [("8K cold", False), ("8K warm (repeat)", True)]:
        w = run_concurrency_wave(args.url, args.model, 8000, args.out_tokens, 1, repeat_same=rep)
        w["label"] = label
        waves.append(w)
        print("  %-16s ok=%d/1  per_req=%6.1f tok/s  ttft=%.3fs  itl=%.2fms" % (label, w["ok"], w["per_req_tok_per_s_p50"], w["ttft_p50_s"], w["itl_p50_ms"]), flush=True)
    with open(args.json_out, "w") as f:
        json.dump({"url": args.url, "model": args.model, "correctness": corr, "waves": waves, "providers_ref": PROVIDERS_REF}, f, indent=2)
    print("\nSaved full results to " + args.json_out, flush=True)

if __name__ == "__main__":
    main()
