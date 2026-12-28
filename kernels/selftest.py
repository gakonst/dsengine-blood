"""python3 bench_layer.py --cpu-selftest: checks the harness and runs all three plugins on the CPU emulator.

What it proves: the number formats, roofline arithmetic, safetensors reader, result diffs, the ABI path through a dlopened
.so, hot reload, and that the kernel source computes the right answer under our model of the hardware.
What it cannot prove: speed, and that a real tensor core agrees with the emulated one. That takes a GPU run."""
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

import bench_layer as B
import ds_oracle as O

FAILS = []


def check(name, ok, detail=""):
    print(f"{'PASS' if ok else 'FAIL'} {name}{'  ' + detail if detail else ''}", flush=True)
    if not ok:
        FAILS.append(name)


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(abs(a), abs(b))


def formats():
    c = np.array([i for i in range(256) if i & 127 != 127], np.uint8)
    check("E4M3 round trip, all 254 codes", np.array_equal(O.e4m3_enc(O.E4M3[c]), c))
    check("E2M1 round trip, all 16 codes", np.array_equal(O.e2m1_enc(O.E2M1), np.arange(16)))
    x = np.random.default_rng(0).uniform(-448, 448, 20000).astype(np.float32) * np.float32(0.7) ** np.arange(20000).__mod__(40)
    t = O.E4M3[:127].astype(np.float64)
    best = np.abs(np.abs(x)[:, None] - t[None]).min(1)
    check("E4M3 encoder picks the nearest value", np.array_equal(np.abs(np.abs(x) - np.abs(O.E4M3[O.e4m3_enc(x)]).astype(np.float64)), best))
    check("row sizes", (O.win_rows(np.ones((1, 512))).shape[1], O.lat_rows(np.ones((1, 512))).shape[1], O.idx_rows(np.ones((1, 128))).shape[1])
          == (528, 288, 68))
    check("cone_rows: 2414 at layer 21, 128 at layer 39", (O.cone_rows(21), O.cone_rows(39)) == (2414, 128))


def roofline():
    w = B.attn_work(8192, 640, 0)
    check("attention 8192 tokens x 640 slots = 687.2 GFLOP", close(w["flops_bf16"], 4 * 8192 * 64 * 640 * 512) and round(w["flops_bf16"] / 1e9, 1) == 687.2)
    check("  compute-bound at 305.4 us (2.25 PFLOPS)", round(B.ideal_us(w, B.PEAK), 1) == 305.4)
    m = B.moe_work(64, 64 * 7, 243, B.REAL_DIMS)
    one = 2 * 2304 * (2560 + 160) + 5120 * (1152 + 72)
    check("one MXFP4 expert = 18.80 MB", one == 18_800_640)
    check("  decode MoE is HBM-bound", close(B.ideal_us(m, B.PEAK), m["hbm_bytes"] / 8e6) and close(B.ideal_us(m, B.MEASURED), m["hbm_bytes"] / 6.574e6))
    r = B.score({"us": {"median": 611.0}, "hbm_bytes": w["hbm_bytes"], "flops": w["flops_bf16"]}, {"work": w})
    check("  611 us scores 50.0% of peak", round(r["roofline"]["pct_of_peak"], 1) == 50.0 and r["work_matches_plugin"])
    a = {"us": {"median": 200.0}, "roofline": {"pct_of_measured": 30.0}}
    b = {"us": {"median": 160.0}, "roofline": {"pct_of_measured": 37.5}}
    check("diff: -40 us, 1.25x, +7.5 points", B.diff(a, b) == {"delta_us": -40.0, "speedup_x": 1.25, "delta_roofline_pct": 7.5} and B.diff(None, b) is None)


def write_st(path, tensors):
    head, at = {}, 0
    for k, (dt, a) in tensors.items():
        head[k] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [at, at + a.nbytes]}
        at += a.nbytes
    h = json.dumps(head).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + b"".join(a.tobytes() for _, a in tensors.values()))


def safetensors(tmp):
    d = tmp / "ckpt"
    d.mkdir()
    rng = np.random.default_rng(1)
    w, s = rng.integers(0, 126, (64, 96)).astype(np.uint8), rng.integers(120, 130, (2, 3)).astype(np.uint8)
    p, q = rng.integers(0, 256, (8, 32)).astype(np.uint8), rng.integers(120, 130, (8, 2)).astype(np.uint8)
    sink = rng.standard_normal(64).astype(np.float32)
    write_st(d / "model-00001-of-00002.safetensors", {"layers.20.a.weight": ("F8_E4M3", w), "layers.20.a.scale": ("F8_E8M0", s), "layers.20.sink": ("F32", sink)})
    write_st(d / "model-00002-of-00002.safetensors", {"model.layers.21.e.weight": ("I8", p), "model.layers.21.e.scale": ("F8_E8M0", q)})
    ck = O.Checkpoint(d)
    check("safetensors: layers.N.* names, FP8 with 32 x 32 scales", ck.f32("layers.20.a.weight")[40, 70] == O.E4M3[w[40, 70]] * 2.0 ** (int(s[1, 2]) - 127))
    check("safetensors: model.layers.N.* names, packed FP4", ck.f32("layers.21.e.weight")[3, 37] == O.E2M1[p[3, 18] >> 4] * 2.0 ** (int(q[3, 1]) - 127))
    f, off, n, _, shape = ck.where("model.layers.20.sink")
    check("safetensors: file offsets", np.array_equal(np.fromfile(f, np.float32, n // 4, offset=off), sink) and shape == [64])
    bad = tmp / "bad"
    bad.mkdir()
    (bad / "x.safetensors").write_bytes(struct.pack("<Q", 1 << 50) + b"{}")
    try:
        O.Checkpoint(bad)
        check("safetensors: a corrupt header is refused", False)
    except ValueError:
        check("safetensors: a corrupt header is refused", True)


def kernels(tmp, build):
    class A:
        synthetic, x20, x21, weights_dir, seed, cache = True, None, None, None, 7, str(tmp / "cache")
        seq_lens, tokens, decode_tokens, batch, context, draft_k, oracle_rows = [560, 37, 129], 90, 24, 5, 700, 3, 64
        warmup, iters, flush_mb, device, dump = 0, 1, 4, 0, None

    cases = [*B.DEFAULT_CASES, "decode_stale"]
    dirs = B.prepare(A, cases, True)
    for case, d in dirs.items():
        for impl in ("ref", "tcgen05"):
            r = B.run_case(build, d, case, impl, A)
            if case == "decode_stale":  # the same step without ring rehydration
                check(f"{case} {impl}: skipping rehydration is caught", not r["pass"] and r["status"] == 0)
                continue
            worst = max((k.get("rel_l2", 1 - k.get("match", 1)) for k in r.get("checks", [])), default=1)
            ok = r["pass"] and r["work_matches_plugin"] and r["us"]["iters"] == 1
            check(f"{case} {impl}", ok, f"{len(r.get('checks', []))} checks, worst error {worst:.2g}" + (r.get("error", "") if not ok else ""))
    for tile in (64, 128):
        os.environ["DS_MOE_TILE"] = str(tile)
        r = B.run_case(build, dirs["l20_moe"], "l20_moe", "tcgen05", A)
        check(f"l20_moe tcgen05, {tile}-token tiles", r["pass"])
    del os.environ["DS_MOE_TILE"]
    return dirs, A


def hot_reload(tmp, build, d):
    so = tmp / "hot.so"
    good = (build / "libds_decode_kv_swa.so").read_bytes()
    so.write_bytes(good)
    p = subprocess.Popen([str(build / "libds_micro_bench"), "--case", str(d), "--plugin", str(so), "--iters", "0", "--flush-mb", "0", "--watch"],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        first = json.loads(p.stdout.readline())

        def swap(data, how):
            t = tmp / "next.so"
            t.write_bytes(data)
            os.replace(t, so)
            if how:
                p.send_signal(how)

        swap(b"not an ELF file", None)
        time.sleep(0.3)
        t0 = time.time()
        swap(good, None)
        second = json.loads(p.stdout.readline())
        ms = 1e3 * (time.time() - t0)
        p.send_signal(1)  # SIGHUP reloads without a file change
        third = json.loads(p.stdout.readline())
    finally:
        p.terminate()
        err = p.communicate(timeout=10)[1]
    check("hot reload: file change", second["generation"] == 1 and first["pass"] and second["pass"], f"{ms:.0f} ms from new file to checked result")
    check("hot reload: SIGHUP", third["generation"] == 2 and third["pass"])
    check("hot reload: a broken build leaves the old one running", "keeping the old build" in err)


def main():
    build = B.ROOT / "build/cpu"
    if not (B.ROOT / "build.ninja").exists():
        subprocess.run([sys.executable, "gen_ninja.py"], cwd=B.ROOT, check=True)
    if not os.environ.get("DS_NO_BUILD"):  # set by ninja, which has just built them
        subprocess.run(["ninja", "--quiet", "cpu"], cwd=B.ROOT, check=True)
    tmp = Path(tempfile.mkdtemp(prefix="ds_selftest_"))
    try:
        formats()
        roofline()
        safetensors(tmp)
        dirs, _ = kernels(tmp, build)
        hot_reload(tmp, build, dirs["verify"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\nSELFTEST {'FAIL: ' + ', '.join(FAILS) if FAILS else 'PASS'}")
    return 1 if FAILS else 0
