#!/usr/bin/env python3
"""Prints the measured speed of every kernel next to what one B300 can do. Used by hot.sh scorecard.

It only reads results that a benchmark on a GPU wrote, and says how old each one is:

    kernels/baselines/last.json        ./bench_layer.sh in kernels
    scripts/build/score/*.jsonl        hot.sh scorecard --gpu N, or any other output of bench_fused --json put there
    benches/b300_gemm_ceilings.json    cuBLASLt on the same GPU, for comparison
"""
import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HBM = 6.574  # TB/s
CEILING = {"FP8": 4490, "MXFP8": 4055, "NVFP4": 7809, "BF16": 2173}  # TFLOPS
# Arithmetic that bounds a kernel, by a part of its name. MXFP4 weights times FP8 activations run at the MXFP8 rate.
KIND = [("moe", "MXFP8"), ("dense", "MXFP8"), ("wq", "MXFP8"), ("wo", "MXFP8"), ("wkv", "MXFP8")]


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True).stdout.strip()


def age(path):
    """Of a committed result, the commit's: a checkout sets new file times."""
    clean = git("log", "-1", "--format=%ct", "--", str(path)) if not git("status", "--porcelain", "--ignored", "--", str(path)) else ""
    s = time.time() - (int(clean) if clean else path.stat().st_mtime)
    return f"{s / 60:.0f} min ago" if s < 7200 else f"{s / 3600:.0f} h ago" if s < 172800 else f"{s / 86400:.0f} d ago"


def row(name, us, tbs, tflops, when, dtype=None):
    dtype = dtype or next((d for part, d in KIND if part in name.lower()), "BF16")
    hbm, math = tbs / HBM * 100, tflops / CEILING[dtype] * 100
    traffic = f"{tbs:.3f} | {hbm:.1f}%" if tbs else "- | -"
    return max(hbm, math), f"| {name} | {us:,.1f} | {traffic} | {tflops:,.0f} | {math:.1f}% of {dtype} | {when} |"


def main():
    rows = []
    path = ROOT / "kernels/baselines/last.json"
    if path.exists():
        for key, r in json.loads(path.read_text()).items():
            us = r["us"]["median"]
            name = "kernels: " + key.split("-")[0] + ("" if r["pass"] else " (WRONG RESULTS)")
            rows.append(row(name, us, r["hbm_bytes"] / us / 1e6, r["flops"] / us / 1e6, age(path)))
    for path in sorted((ROOT / "scripts/build/score").glob("*.jsonl")):
        for line in path.read_text().splitlines():
            r = json.loads(line)
            rows.append(row(f"{path.stem}: {r['kernel']} T={r['tokens']}", r["us_median"], r["tb_per_s"], r["tflops"], age(path)))
    path = ROOT / "benches/b300_gemm_ceilings.json"
    if path.exists():
        for r in json.loads(path.read_text())["benchmarks"]:
            if r["label"] in ("dense_prefill_8k", "peak_16k_sq", "attn_wqb_8k"):
                dtype = {"FP8_E4M3": "FP8"}.get(r["dtype"], r["dtype"])
                rows.append(row(f"cuBLASLt: {r['label']} {dtype}", r["us"], 0.0, r["tflops"], age(path), dtype))
    print(f"Ceilings measured on a B300: HBM {HBM} TB/s, NVLink-5 776.6 GB/s one way, "
          + ", ".join(f"{k} {v:,} TFLOPS" for k, v in CEILING.items()) + ".\n")
    print("| kernel | median us | TB/s | of HBM | TFLOPS | of compute | measured |\n|---|---:|---:|---:|---:|---:|---:|")
    for _, line in sorted(rows, key=lambda r: -r[0]):
        print(line)


main()
