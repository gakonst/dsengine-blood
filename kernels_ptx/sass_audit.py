#!/usr/bin/env python3
"""Audits what ptxas emitted for each kernel and writes a JSON hardware-efficiency report.

    python3 sass_audit.py build/*.cubin                  # report to stdout, exit 1 on a failure
    python3 sass_audit.py --json build/audit.json build/*.cubin
    python3 sass_audit.py --loops build/x.cubin          # also print the instruction mix of each loop

For every x.cubin it reassembles the x.ptx next to it with `ptxas -v` (registers, spills, shared memory), checks that the
result is the same cubin, and reads the SASS with `nvdisasm -c -gi -hex`.

A kernel fails on spills, a stack frame, local-memory instructions, code that exceeds its setmaxnreg budget, a stale
cubin, or a missing instruction from EXPECT.

"model" numbers are arithmetic on the static instruction stream, not measurements: the HBM bandwidth at which a loop would
fill every issue slot of every SM. A loop whose ceiling is below the HBM bandwidth cannot be memory bound.
"""
import argparse
import collections
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# NVIDIA B300: SMs, assumed SM clock (set SM_CLOCK_GHZ), measured HBM read bandwidth, per-SM register file (32-bit), shared memory, thread slots.
SMS, CLOCK_GHZ, HBM_TBS = 148, float(os.environ.get("SM_CLOCK_GHZ", "1.92")), float(os.environ.get("HBM_TBS", "6.574"))
SM_REGS, SM_SMEM, SM_THREADS, ISSUE = 65536, 228 * 1024, 2048, 4

# Instructions each kernel exists for: the audit fails if ptxas stops emitting them.
EXPECT = {
    "mxfp4_gemv_k5120": {"bulk_copy": 2, "lds_128": 5, "hfma2": 1},
    "mxfp4_gemv_k2304": {"bulk_copy": 2, "lds_128": 5, "hfma2": 1},
    "mhc_collapse_rmsnorm_fp8": {"ldg_256": 1},
    "mhc_expand": {"ldg_256": 1, "stg_256": 1},
    **{f"mxf4_{n}_{w}": {"mma": 1, "mma_2cta": w == "cluster", "tma_load": 1, "tmem_load": 1, "setmaxnreg": 3, "stg_256": 1}
       for n in ("glu", "down") for w in ("cluster", "decode")},
    "p2p_push": {"ldg_128": 1, "stg_128": 1, "membar_sys": 1},
    "p2p_pop": {"ldg_128": 1, "stg_128": 1, "membar_sys": 1},
    "p2p_pingpong": {"membar_sys": 1},
}
THREADS = {**{f"mxf4_{n}_{w}": 512 for n in ("glu", "down") for w in ("cluster", "decode")}, "p2p_pingpong": 1}  # launch sizes PTX does not state
COUNT = {
    "mma": r"UTC\w*MMA", "mma_2cta": r"UTC\w*MMA\S*\.2CTA", "tma_load": r"UTMALDG", "bulk_copy": r"U\w*(BLKCP|BULKCP|TMA\w*CP)|UBLKCP", "lds_128": r"LDS\.128", "tmem_load": r"LDTM\b",
    "ldg_128": r"LDG\.\S*\.128", "ldg_256": r"LDG\.\S*\.256", "stg_128": r"STG\.\S*\.128", "stg_256": r"STG\.\S*\.256",
    "ldg_no_allocate": r"LDG\.E\.NA\b", "l2_evict_first": r"(LDG|STG)\.\S*EFL2", "l2_evict_last": r"(LDG|STG)\.\S*ELL2",
    "local_mem": r"(LDL|STL)\b", "hfma2": r"HFMA2\b", "membar_sys": r"MEMBAR\.\S*SYS", "call": r"CALL\b", "setmaxnreg": r"USETMAXREG\b",
}


def tool(name):
    for root in (os.environ.get("CUDA_HOME"), "/usr/local/cuda"):
        if root and os.access(f"{root}/bin/{name}", os.X_OK):
            return f"{root}/bin/{name}"
    return shutil.which(name) or sys.exit(f"sass_audit: {name} not found; set CUDA_HOME")


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"sass_audit: {' '.join(map(str, cmd))}\n{r.stderr}")
    return r.stdout + r.stderr


def ptxas_info(ptx, cubin):
    """{entry: numbers from ptxas -v}, and whether the cubin on disk is what this PTX assembles to."""
    arch = re.search(r"^\s*\.target\s+(sm_\w+)", ptx.read_text(), re.M).group(1)
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "a.cubin"
        log = run([tool("ptxas"), "-O3", f"-arch={arch}", "-v", ptx, "-o", out])
        fresh = out.read_bytes() == cubin.read_bytes()
    info = {}
    for part in re.split(r"Function properties for ", log)[1:]:
        name = part.split()[0]
        num = lambda pat: int(m.group(1)) if (m := re.search(pat, part)) else 0
        info[name] = {"registers": num(r"Used (\d+) registers"), "smem_bytes": num(r"(\d+) bytes smem"),
                      "stack_bytes": num(r"(\d+) bytes stack frame"), "spill_store_bytes": num(r"(\d+) bytes spill stores"),
                      "spill_load_bytes": num(r"(\d+) bytes spill loads")}
    return info, fresh


def threads_of(ptx_text, entry):
    body = ptx_text.split(f".entry {entry}(", 1)[-1].split("{", 1)[0]
    m = re.search(r"\.(?:reqntid|maxntid)\s+(\d+)(?:\s*,\s*(\d+))?(?:\s*,\s*(\d+))?", body)
    n = 1
    for g in m.groups() if m else ():
        n *= int(g or 1)
    return n if m else None


def parse_sass(text):
    """{function: [(address, instruction, stall cycles)]} and {function: {label: address}}."""
    funcs, labels, cur, pend = {}, {}, None, []
    for line in text.splitlines():
        if m := re.match(r"\s*\.text\.([\w$.]+):", line):
            cur, pend = m.group(1), []
            funcs[cur], labels[cur] = [], {}
        elif cur and (m := re.match(r"\s*(\.L_\w+):", line)):
            pend.append(m.group(1))
        elif cur and (m := re.match(r"\s*/\*([0-9a-f]{4,})\*/\s+(.*?);\s*/\* 0x([0-9a-f]+) \*/", line)):
            at = int(m.group(1), 16)
            for p in pend:
                labels[cur][p] = at
            pend = []
            funcs[cur].append([at, " ".join(m.group(2).split()), 0])
        elif cur and funcs[cur] and (m := re.match(r"\s*/\* 0x([0-9a-f]+) \*/", line)):
            # High half of the 128-bit instruction: bits 105..108 hold the cycles to wait before issuing the next one.
            funcs[cur][-1][2] = (int(m.group(1), 16) >> 41) & 15
    return funcs, labels


def opcode(ins):
    return re.sub(r"^@!?U?P\w+\s+", "", ins).split(" ")[0]


def count(ins):
    ops = [opcode(i) for _, i, _ in ins]
    return {k: sum(1 for o in ops if re.match(p, o)) for k, p in COUNT.items()}


def global_bytes(ins):
    """Bytes per thread read from global memory by one pass over these instructions."""
    n = 0
    for _, i, _ in ins:
        o = opcode(i)
        if o.startswith("LDG"):
            w = re.search(r"\.(256|128|64|U8|S8|U16|S16)\b", o)
            n += {None: 4, "U8": 1, "S8": 1, "U16": 2, "S16": 2}.get(w and w.group(1)) or int(w.group(1)) // 8
    return n


def register_budgets(ins):
    """After each setmaxnreg, the highest register the following code touches. Exceeding the budget corrupts other warps."""
    out, cur = [], None
    for _, i, _ in ins:
        o = opcode(i)
        if o.startswith("USETMAXREG"):
            cur = {"budget": int(re.search(r"0x([0-9a-f]+)", i).group(1), 16), "used": 0}
            out.append(cur)
        elif cur:
            regs = [int(n) for n in re.findall(r"\bR(\d+)\b", i)]
            wide = re.search(r"\.(256|128|64)\b", o)  # these name the first register of a group
            extra = int(o.split(".x")[1]) - 1 if o.startswith("LDTM") else {"256": 3, "128": 3, "64": 1}.get(wide and wide.group(1), 0)
            cur["used"] = max([cur["used"], *(n + 1 + extra for n in regs)])
        if o == "EXIT" and not i.startswith("@"):
            cur = None
    return out


def loops_of(ins, labels):
    """Bodies of backward branches. Code after the last EXIT is out-of-line slow paths that jump back; not loops."""
    out, end = [], max((at for at, i, _ in ins if opcode(i) == "EXIT"), default=0)
    for at, i, _ in ins:
        if at > end:
            break
        m = re.search(r"BRA\S* .*?(\.L_\w+)", i)
        if m and m.group(1) in labels and labels[m.group(1)] < at:
            body = [x for x in ins if labels[m.group(1)] <= x[0] <= at]
            out.append(body)
    return out


def loop_report(body, show, tma):
    b = 0 if tma else global_bytes(body)  # TMA reads weights without instructions, so counting loads would say nothing
    r = {"instructions": len(body), "stall_cycles": sum(s for *_, s in body), "global_read_bytes_per_thread": b}
    if b >= 64:  # a streaming loop: the bandwidth at which its instructions alone fill all issue slots
        per_clk = b * 32 / len(body) * ISSUE
        r["model_issue_ceiling_tbs"] = round(per_clk * CLOCK_GHZ * SMS / 1000, 2)
        r["model_issue_ceiling_vs_hbm"] = round(per_clk * CLOCK_GHZ * SMS / 1000 / HBM_TBS, 2)
    if show:
        r["mix"] = dict(collections.Counter(opcode(i).split(".")[0] for _, i, _ in body).most_common(16))
    return r


def audit(cubin, show):
    ptx = cubin.with_suffix(".ptx")
    if not ptx.is_file():
        sys.exit(f"sass_audit: {ptx} is missing; build with build_ptx.sh")
    info, fresh = ptxas_info(ptx, cubin)
    funcs, labels = parse_sass(run([tool("nvdisasm"), "-c", "-gi", "-hex", cubin]))
    text, out = ptx.read_text(), {}
    for name, ins in funcs.items():
        if name not in info:
            continue
        i, c = info[name], count(ins)
        t = threads_of(text, name) or THREADS.get(name)
        k = {**i, "threads": t, "instructions": len(ins), "counts": {a: n for a, n in c.items() if n}}
        if t:
            regs = (i["registers"] + 7) // 8 * 8 * t
            k["ctas_per_sm"] = min(SM_REGS // max(regs, 1), SM_THREADS // t, SM_SMEM // max(i["smem_bytes"], 1), 32)
        k["loops"] = [loop_report(b, show, c["tma_load"]) for b in loops_of(ins, labels[name])]
        k["register_budgets"] = register_budgets(ins)
        fail = [f"{r['used']} registers used after setmaxnreg {r['budget']}" for r in k["register_budgets"] if r["used"] > r["budget"]]
        fail += [f"{n}={i[n]}" for n in ("stack_bytes", "spill_store_bytes", "spill_load_bytes") if i[n]]
        if c["local_mem"]:
            fail.append(f"{c['local_mem']} local-memory instructions")
        if not fresh:
            fail.append("cubin does not match its PTX: rebuild")
        if t and k["ctas_per_sm"] < 1:
            fail.append("does not fit on an SM")
        fail += [f"{e}: {c[e]} < {n}" for e, n in EXPECT.get(name, {}).items() if c[e] < n]
        k["fail"] = fail
        out[name] = k
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cubin", nargs="+", type=Path, help="build/x.cubin, or build/x")
    ap.add_argument("--json", type=Path, help="write the full report here and print one line per kernel")
    ap.add_argument("--loops", action="store_true", help="include the instruction mix of each loop")
    a = ap.parse_args()
    rep = {"hardware": {"sms": SMS, "clock_ghz": CLOCK_GHZ, "hbm_tbs": HBM_TBS}, "ptxas": run([tool("ptxas"), "--version"]).split("\n")[-3],
           "kernels": {}}
    for c in a.cubin:
        rep["kernels"].update(audit(c.with_suffix(".cubin"), a.loops))
    bad = {n: k["fail"] for n, k in rep["kernels"].items() if k["fail"]}
    rep["ok"] = not bad
    if a.json:
        a.json.write_text(json.dumps(rep, indent=1) + "\n")
        for n, k in rep["kernels"].items():
            top = max((l.get("model_issue_ceiling_vs_hbm", 0) for l in k["loops"]), default=0)
            show = " ".join(f"{x}={y}" for x, y in k["counts"].items())
            for r in k["register_budgets"]:
                show += f" regs:{r['used']}/{r['budget']}"
            print(f"{'FAIL' if k['fail'] else 'ok  '} {n}: {k['registers']} regs, {k['spill_store_bytes'] + k['spill_load_bytes']} B spill, "
                  f"{k['smem_bytes']} B smem, {k.get('ctas_per_sm', '?')} CTA/SM" + (f", issue ceiling {top}x HBM (model)" if top else "") + f" | {show}")
    else:
        print(json.dumps(rep, indent=1))
    for n, f in bad.items():
        print(f"sass_audit: {n}: {'; '.join(f)}", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
