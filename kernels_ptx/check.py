#!/usr/bin/env python3
"""Correctness and speed of the kernels in this directory. Build first: ./build_ptx.sh

    python3 check.py                 # every kernel against FP64 math on the PTX interpreter; no GPU needed
    python3 check.py --gpu           # the same cases on a GPU, through ptx_loader.c
    python3 check.py --gpu --bench   # and full-size timings: HBM and NVLink bandwidth, latency, reload time
    python3 check.py --only glu --seeds 20

Shapes are the model's (K = 5120 and 2304, hidden 5120) with fewer rows, so that the interpreter finishes in seconds.
"""
import argparse
import ctypes as C
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import ptx_emu as E

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
SOURCE = {"mxfp4_gemv_k5120": "mxfp4_decode_gemv", "mxfp4_gemv_k2304": "mxfp4_decode_gemv",
          "mhc_collapse_rmsnorm_fp8": "fused_mhc_rmsnorm_fp8", "mhc_expand": "fused_mhc_rmsnorm_fp8",
          "mxf4_glu_cluster": "tcgen05_mxf4_cluster", "mxf4_down_cluster": "tcgen05_mxf4_cluster",
          "p2p_push": "nvlink_p2p_push", "p2p_pop": "nvlink_p2p_push", "p2p_pingpong": "nvlink_p2p_push"}
HBM_TBS = float(os.environ.get("HBM_TBS", "6.574"))
F32, F64, U8, U16, U32 = np.float32, np.float64, np.uint8, np.uint16, np.uint32


# ----------------------------------------------------------------------------------------------------------- FP64 math
def fp4(nib, sf):
    v = np.stack([E.E2M1[nib & 15], E.E2M1[nib >> 4]], -1).reshape(*nib.shape[:-1], -1)
    return v * np.repeat(2.0 ** (sf.astype(F64) - 127), 32, -1)


def fp8(code, sf):
    return E.e4m3_dec(code) * np.repeat(2.0 ** (sf.astype(F64) - 127), 32, -1)


def act_quant(x):
    """E4M3 with one UE8M0 scale per 32: 2^ceil(log2(max(amax, 1e-4) / 448)), computed in FP32 like the official code."""
    b = x.reshape(*x.shape[:-1], -1, 32)
    m = np.maximum(np.abs(b).max(-1), F32(1e-4)).astype(F32) * F32(1 / 448)
    man, ex = np.frexp(m)
    code = (np.where(man == 0.5, ex - 1, ex) + 127).astype(U8)
    q = np.clip(b / 2.0 ** (code[..., None].astype(F64) - 127), -448, 448)
    return E.e4m3_enc(q).reshape(x.shape), code


def bf16(u):
    return (u.astype(U32) << 16).view(F32).astype(F64)


def code_steps(a, b):
    """Distance between E4M3 codes, counted in representable values."""
    v = lambda c: np.where(c & 128, -(c & 127).astype(int), (c & 127).astype(int))
    return np.abs(v(a) - v(b))


def rand_fp4(rng, rows, k):
    return rng.integers(0, 256, (rows, k // 2), U8), rng.integers(116, 124, (rows, k // 32), U8)


# ------------------------------------------------------------------------------------------------------------- backends
class Emu:
    name = "interpreter"

    def __init__(self, seed=0):
        self.m = E.Machine(E.Memory(1 << 27), seed)
        self.k = {}
        for src in sorted(set(SOURCE.values())):
            self.k.update(E.parse((BUILD / f"{src}.ptx").read_text()))
        self.put, self.get = self.m.mem.put, self.m.mem.get
        self.alloc = lambda n, fill=None: self.m.mem.alloc(n, fill)

    def tensor_map(self, base, rows, cols, box_rows, packed):
        return self.m.tensor_map("b4x16_p64" if packed else "u8", base, (cols, rows), cols // 2 if packed else cols, (128, box_rows))

    def run(self, *streams):
        """Each stream is a list of (kernel, grid, threads, args), run in order; streams run at the same time."""
        self.m.run(*[[E.Launch(self.k[n], g, a, t) for n, g, t, a in s] for s in streams])


class Kernel(C.Structure):
    _fields_ = [("module", C.c_uint64), ("function", C.c_uint64), ("stamp", C.c_uint64 * 3), ("load_us", C.c_double),
                ("generation", C.c_uint32), ("reserved", C.c_uint32), ("path", C.c_char * 256), ("entry", C.c_char * 128)]


class Gpu:
    name = "GPU"

    def __init__(self, seed=0, device=0, libcuda="libcuda.so.1"):
        so = BUILD / "libptx_loader.so"
        subprocess.run([os.environ.get("CC", "cc"), "-std=c11", "-O2", "-shared", "-fPIC", HERE / "ptx_loader.c", "-o", so, "-ldl"], check=True)
        self.cu, self.ld = C.CDLL(libcuda), C.CDLL(str(so))
        self.ok(self.ld.ptx_open(libcuda.encode()), "ptx_open")
        self.ld.ptx_tensor_map.argtypes = [C.c_void_p, C.c_uint64, C.c_uint64, C.c_uint64, C.c_uint32, C.c_int32]
        self.ld.ptx_launch.argtypes = [C.c_void_p, C.c_uint64, C.c_void_p, C.c_void_p, C.c_void_p, C.c_int32]
        self.ld.ptx_reload.argtypes = [C.c_void_p, C.c_uint64, C.c_void_p]
        self.call("cuInit", 0)
        dev, self.ctx = C.c_int(), C.c_void_p()
        self.call("cuDeviceGet", C.byref(dev), device)
        self.call("cuDevicePrimaryCtxRetain", C.byref(self.ctx), dev)
        self.use()
        self.streams, self.k = [self.stream()], {}

    @staticmethod
    def ok(r, what):
        if r:
            raise RuntimeError(f"{what} failed with {r}")

    def call(self, fn, *a):
        self.ok(getattr(self.cu, fn)(*a), fn)

    def use(self):
        self.call("cuCtxSetCurrent", self.ctx)

    def stream(self):
        s = C.c_void_p()
        self.call("cuStreamCreate", C.byref(s), 0)
        return s

    def kernel(self, name):
        if name not in self.k:
            self.k[name] = Kernel()
            self.ok(self.ld.ptx_load(C.byref(self.k[name]), str(BUILD / f"{SOURCE[name]}.cubin").encode(), name.encode()), f"loading {name}")
        return self.k[name]

    def alloc(self, n, fill=None):
        p = C.c_uint64()
        self.call("cuMemAlloc_v2", C.byref(p), C.c_size_t(n))
        if fill is not None:
            self.call("cuMemsetD8_v2", p, C.c_ubyte(fill), C.c_size_t(n))
        return p.value

    def put(self, a):
        a = np.ascontiguousarray(a)
        p = self.alloc(max(a.nbytes, 1))
        self.call("cuMemcpyHtoD_v2", C.c_uint64(p), a.ctypes.data_as(C.c_void_p), C.c_size_t(a.nbytes))
        return p

    def get(self, p, dtype, shape):
        a = np.empty(shape, dtype)
        self.call("cuMemcpyDtoH_v2", a.ctypes.data_as(C.c_void_p), C.c_uint64(p), C.c_size_t(a.nbytes))
        return a

    def free(self, *ps):
        for p in ps:
            self.call("cuMemFree_v2", C.c_uint64(p))

    def tensor_map(self, base, rows, cols, box_rows, packed):
        raw = C.create_string_buffer(256)
        at = (C.addressof(raw) + 127) // 128 * 128
        self.ok(self.ld.ptx_tensor_map(at, base, rows, cols, box_rows, packed), "cuTensorMapEncodeTiled")
        return C.string_at(at, 128)

    def launch(self, stream, name, grid, threads, args, overlap=0):
        # The driver knows each parameter's size; 8 bytes hold every scalar.
        bufs = [C.create_string_buffer(a, len(a)) if isinstance(a, bytes) else C.c_uint64(a) for a in args]
        ptrs = (C.c_void_p * len(bufs))(*[C.addressof(b) for b in bufs])
        g, b = (C.c_uint32 * 3)(grid, 1, 1), (C.c_uint32 * 3)(threads or 128, 1, 1)
        self.ok(self.ld.ptx_launch(C.byref(self.kernel(name)), stream.value, g, b, ptrs, overlap), f"launching {name}")

    def sync(self, stream=None):
        self.call("cuStreamSynchronize", stream or self.streams[0])

    def run(self, *streams):
        while len(self.streams) < len(streams):
            self.streams.append(self.stream())
        for q, s in zip(self.streams, streams):
            for name, grid, threads, args in s:
                self.launch(q, name, grid, threads, args)
        for q in self.streams[:len(streams)]:
            self.sync(q)

    def time_us(self, reps, name, grid, threads, args):
        """Mean of back-to-back launches, launch gaps included."""
        self.launch(self.streams[0], name, grid, threads, args)
        self.sync()
        t0 = time.perf_counter()
        for _ in range(reps):
            self.launch(self.streams[0], name, grid, threads, args)
        self.sync()
        return (time.perf_counter() - t0) / reps * 1e6


# ---------------------------------------------------------------------------------------------------------------- cases
def gemv(b, rng, K):
    rows, experts, tokens, items = 46, 3, 4, np.array([[2, 1], [0, 3], [2, 0], [1, 1]], U32)
    w, wsf = rand_fp4(rng, experts * rows, K)
    x8, xsf = act_quant((rng.standard_normal((tokens, K)) * np.exp(rng.normal(0, 2, (tokens, K)))).astype(F32))
    y = b.alloc(len(items) * rows * 2)
    parts = 3  # 46 rows do not divide by it
    args = [b.put(items), b.put(w), b.put(wsf), b.put(x8), b.put(xsf), y, rows, parts, int(rng.integers(0, 4))]
    b.run([(f"mxfp4_gemv_k{K}", len(items) * parts, 128, args)])
    got = bf16(b.get(y, U16, (len(items), rows)))
    W, X = fp4(w, wsf).reshape(experts, rows, K), fp8(x8, xsf)
    ref = np.stack([W[e] @ X[t] for e, t in items])
    size = np.stack([np.abs(W[e]) @ np.abs(X[t]) for e, t in items])  # the scale rounding errors live on
    err = np.abs(got - ref)
    assert (err <= np.abs(ref) * 2.0 ** -8 + size * 2.0 ** -11).all(), f"error {(err / size).max():.2e} of |W||x|"
    return f"rms error {np.sqrt((err ** 2).mean() / (ref ** 2).mean()):.1e} of the output, bf16 alone gives " \
           f"{np.sqrt(((bf16(E.bf16_bits(ref.astype(F32))) - ref) ** 2).mean() / (ref ** 2).mean()):.1e}"


def mhc(b, rng):
    T, D = 4, 5120
    h = (rng.standard_normal((T, 4, D)) * np.exp(rng.normal(0, 1.5, (T, 1, D)))).astype(F32)
    h[1] *= F32(1e-6)
    h[2] = 0
    pre, w = rng.uniform(0, 1, (T, 4)).astype(F32), rng.uniform(.2, 2, D).astype(F32)
    x8, xsf = b.alloc(T * D), b.alloc(T * D // 32)
    b.run([("mhc_collapse_rmsnorm_fp8", T, 128, [b.put(h), b.put(pre), b.put(w), x8, xsf])])
    x = np.einsum("tc,tcd->td", pre.astype(F64), h.astype(F64))
    ref, sf = act_quant((x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-20) * w).astype(F32))
    got, got_sf = b.get(x8, U8, (T, D)), b.get(xsf, U8, (T, D // 32))
    assert (got_sf == sf).all(), "scales differ"
    d = code_steps(got, ref)
    assert d.max() <= 1 and (d > 0).mean() < 1e-3, f"{(d > 0).sum()} codes differ, by up to {d.max()}"
    return f"scales exact, {(d > 0).sum()} of {d.size} codes one step off"


def expand(b, rng):
    T, D = 3, 5120
    h, f = rng.standard_normal((T, 4, D)).astype(F32), rng.standard_normal((T, D)).astype(F32)
    post, comb = rng.uniform(0, 2, (T, 4)).astype(F32), rng.uniform(0, 1, (T, 4, 4)).astype(F32)
    out = b.alloc(T * 4 * D * 4)
    b.run([("mhc_expand", T, 128, [b.put(h), b.put(f), b.put(post), b.put(comb), out])])
    ref = post[:, :, None].astype(F64) * f[:, None] + np.einsum("tcj,tcd->tjd", comb.astype(F64), h.astype(F64))
    err = np.abs(b.get(out, F32, (T, 4, D)) - ref).max()
    assert err < 2e-6, err
    return f"max error {err:.1e}"


def cluster_args(b, w_map, x_map, wsf, xsf, groups, route_w, out, out_sf, M, K):
    return w_map + x_map + struct.pack("<7Q2i64x", wsf, xsf, b.put(groups), b.put(np.array([len(groups)], np.int32)), route_w, out, out_sf, M, K)


def cluster(b, rng, glu):
    # 10 steps along K wrap the 4 stages; 7 tiles for 2 clusters wrap both accumulators.
    M, K, experts, tiles = (512, 1280, 4, 2) if glu else (512, 1280, 4, 1)
    rows = [32, 1, 7, 20]
    groups = np.array([[e, sum(rows[:i]), rows[i]] for i, e in enumerate([3, 0, 1, 2])], np.int32)
    R = sum(rows)
    w, wsf = rand_fp4(rng, experts * M * tiles, K)
    x8, xsf = act_quant(rng.standard_normal((R, K)).astype(F32))
    rw = rng.uniform(.05, 1, R).astype(F32)
    n = R * M * (1 if glu else 2)
    out, out_sf = b.alloc(n), b.alloc(R * M // 32)
    a = cluster_args(b, b.tensor_map(b.put(w), experts * M * tiles, K, 128, 1), b.tensor_map(b.put(x8), R, K, 16, 0),
                     b.put(wsf), b.put(xsf), groups, b.put(rw), out, out_sf, M, K)
    b.run([("mxf4_glu_cluster" if glu else "mxf4_down_cluster", 4, 384, [a])])
    W, X, y = fp4(w, wsf).reshape(experts, tiles, M, K), fp8(x8, xsf), np.empty((R, M))
    for e, r, k in groups:
        d = [X[r:r + k] @ W[e, j].T for j in range(tiles)]
        if glu:
            g = np.minimum(d[0], 10)
            y[r:r + k] = g / (1 + np.exp(-g)) * np.clip(d[1], -10, 10) * rw[r:r + k, None]
        else:
            y[r:r + k] = d[0]
    if not glu:
        got = b.get(out, U16, (R, M))
        ref = E.bf16_bits(y.astype(F32))
        off = np.abs(got.astype(int) - ref.astype(int))
        assert off.max() <= 1 and (off > 0).mean() < 1e-3, f"{(off > 0).sum()} of {off.size} differ, by up to {off.max()}"
        return f"{(off > 0).sum()} of {off.size} bf16 values off by one"
    ref, sf = act_quant(y.astype(F32))
    got_sf = b.get(out_sf, U8, sf.shape)
    d = code_steps(b.get(out, U8, ref.shape), ref)
    assert (got_sf == sf).all() and d.max() <= 1 and (d > 0).mean() < 1e-3, f"{(got_sf != sf).sum()} scales, {(d > 0).sum()} codes, max {d.max()}"
    return f"scales exact, {(d > 0).sum()} of {d.size} codes one step off"


def ring_args(slots, ready, freed, count, error, slot_bytes, num, timeout_ns=0):
    return struct.pack("<8Q", slots, ready, freed, count, error, slot_bytes, num, timeout_ns)


def p2p(b, rng):
    # Five messages through two slots, both ends running at once: the producer must wait for the consumer.
    n, size, slots = 5, 40000 // 16 * 16, 2
    msg, slot = rng.integers(0, 256, (n, size), U8), 40960
    src, dst = b.put(msg), b.alloc(n * size)
    ring, ready, freed = b.alloc(slots * slot), b.alloc(8, 0), b.alloc(8, 0)
    counts, err = [b.alloc(4, 0), b.alloc(4, 0)], b.alloc(4, 0)
    sides = [ring_args(ring, ready, freed, c, err, slot, slots) for c in counts]
    b.run([("p2p_push", 3, 256, [sides[0], src + i * size, size, i]) for i in range(n)],
          [("p2p_pop", 3, 256, [sides[1], dst + i * size, size, i]) for i in range(n)])
    assert (b.get(dst, U8, msg.shape) == msg).all(), "payload differs"
    assert b.get(ready, np.uint64, 1)[0] == b.get(freed, np.uint64, 1)[0] == n and b.get(err, U32, 1)[0] == 0
    a, c, t = b.alloc(8, 0), b.alloc(8, 0), [b.alloc(8), b.alloc(8)]
    b.run([("p2p_pingpong", 1, 1, [a, c, 20, 1, t[0], 0])], [("p2p_pingpong", 1, 1, [c, a, 20, 0, t[1], 0])])
    assert b.get(t[0], np.uint64, 1)[0] > 0
    return f"{n} messages through {slots} slots intact, flags and ping-pong complete"


CASES = {"gemv_k5120": lambda b, r: gemv(b, r, 5120), "gemv_k2304": lambda b, r: gemv(b, r, 2304), "mhc": mhc, "expand": expand,
         "glu": lambda b, r: cluster(b, r, True), "down": lambda b, r: cluster(b, r, False), "p2p": p2p}


# ---------------------------------------------------------------------------------------------------------------- bench
def bench(libcuda, experts):
    g = Gpu(libcuda=libcuda)
    H, I, sms = 5120, 2304, int(os.environ.get("SMS", "148"))
    print(f"full-size timings: {experts} distinct experts per step; HBM reference {HBM_TBS} TB/s")
    k = g.kernel("mxfp4_gemv_k5120")
    os.utime(BUILD / "mxfp4_decode_gemv.cubin")
    swapped = C.c_int32()
    g.ok(g.ld.ptx_reload(C.byref(k), g.streams[0].value, C.byref(swapped)), "reload")
    print(f"  reload                 {k.load_us / 1000:.2f} ms, weights untouched, generation {k.generation}")
    items = np.stack([np.arange(experts), np.arange(experts)], 1).astype(U32)
    for name, rows, K in (("mxfp4_gemv_k5120", 2 * I, H), ("mxfp4_gemv_k2304", H, I)):
        # Zero nibbles with valid scales: the kernels have no data-dependent path.
        ps = [g.put(items), g.alloc(experts * rows * K // 2, 0), g.alloc(experts * rows * K // 32, 120), g.alloc(experts * K, 0x38),
              g.alloc(experts * K // 32, 120), g.alloc(experts * rows * 2)]
        size = experts * rows * (K // 2 + K // 32)
        for parts in sorted({max(1, -(-3 * sms * f // experts)) for f in (1, 2, 4)}):
            us = g.time_us(20, name, experts * parts, 128, [*ps, rows, parts, 0])
            print(f"  {name:22s} {us:8.1f} us, {parts:3d} CTAs per expert: {size / us / 1e6:.2f} TB/s, {100 * size / us / 1e6 / HBM_TBS:.0f}% of HBM")
        g.free(*ps)
    for name, M, K, tiles in (("mxf4_glu_cluster", I, H, 2), ("mxf4_down_cluster", H, I, 1)):
        for per in (1, 32):
            R = experts * per
            groups = np.array([[e, e * per, per] for e in range(experts)], np.int32)
            w, wsf = g.alloc(experts * M * tiles * K // 2, 0), g.alloc(experts * M * tiles * K // 32, 120)
            x, xsf, rw = g.alloc(R * K, 0x38), g.alloc(R * K // 32, 120), g.put(np.ones(R, F32))
            out, osf = g.alloc(R * M * 2), g.alloc(R * M // 32)
            a = cluster_args(g, g.tensor_map(w, experts * M * tiles, K, 128, 1), g.tensor_map(x, R, K, 16, 0), wsf, xsf, groups, rw, out, osf, M, K)
            us = g.time_us(20, name, sms // 2 * 2, 384, [a])
            size = experts * M * tiles * (K // 2 + K // 32)
            print(f"  {name:22s} {us:8.1f} us, {per:2d} tokens per expert: {size / us / 1e6:.2f} TB/s of weights, {100 * size / us / 1e6 / HBM_TBS:.0f}% of HBM")
            g.free(w, wsf, x, xsf, rw, out, osf)
    for T in (32, 2048):
        h, pre, w, x8, xsf = g.alloc(T * 4 * H * 4, 0), g.alloc(T * 16, 0), g.alloc(H * 4, 0), g.alloc(T * H), g.alloc(T * H // 32)
        f, post, comb, out = g.alloc(T * H * 4, 0), g.alloc(T * 16, 0), g.alloc(T * 64, 0), g.alloc(T * 4 * H * 4)
        for name, a, size in (("mhc_collapse_rmsnorm_fp8", [h, pre, w, x8, xsf], T * H * 16), ("mhc_expand", [h, f, post, comb, out], T * H * 36)):
            us = g.time_us(50, name, T, 128, a)
            print(f"  {name:24s} {T:5d} tokens {us:7.1f} us, {size / us / 1e6:.2f} TB/s")
        g.free(h, pre, w, x8, xsf, f, post, comb, out)
    n = C.c_int()
    g.call("cuDeviceGetCount", C.byref(n))
    if n.value > 1:
        bench_p2p(g, Gpu(device=1, libcuda=libcuda))


def bench_p2p(a, b):
    """GPU a pushes to GPU b."""
    for me, peer in ((a, b), (b, a)):
        me.use()
        me.call("cuCtxEnablePeerAccess", peer.ctx, 0)
    n, slots, reps = 64 << 20, 4, 64
    a.use()
    src, freed, ca, ea, fa, ta = a.alloc(n, 1), a.alloc(8, 0), a.alloc(4, 0), a.alloc(4, 0), a.alloc(8, 0), a.alloc(8, 0)
    b.use()
    dst, ring, ready, cb, eb, fb, tb = b.alloc(n), b.alloc(n * slots), b.alloc(8, 0), b.alloc(4, 0), b.alloc(4, 0), b.alloc(8, 0), b.alloc(8, 0)
    wait = 2_000_000_000
    push, pop = ring_args(ring, ready, freed, ca, ea, n, slots, wait), ring_args(ring, ready, freed, cb, eb, n, slots, wait)
    t0 = time.perf_counter()
    for i in range(reps):
        a.use()
        a.launch(a.streams[0], "p2p_push", 592, 256, [push, src, n, i])
        b.use()
        b.launch(b.streams[0], "p2p_pop", 592, 256, [pop, dst, n, i])
    for x in (a, b):
        x.use()
        x.sync()
    dt = time.perf_counter() - t0
    bad = int(b.get(eb, U32, 1)[0])
    a.use()
    bad += int(a.get(ea, U32, 1)[0])
    print(f"  p2p_push               {n * reps / dt / 1e9:.0f} GB/s sustained in {n >> 20} MB messages" + (", WITH TIMEOUTS" if bad else ""))
    rounds = 10000
    b.use()
    b.launch(b.streams[0], "p2p_pingpong", 1, 1, [fb, fa, rounds, 0, tb, wait])
    a.use()
    a.launch(a.streams[0], "p2p_pingpong", 1, 1, [fa, fb, rounds, 1, ta, wait])
    a.sync()
    print(f"  p2p_pingpong           {int(a.get(ta, np.uint64, 1)[0]) / (2 * rounds):.0f} ns one way (0 = timed out)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--only", help="run the cases whose name contains this")
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--libcuda", default="libcuda.so.1")
    ap.add_argument("--experts", type=int, default=192, help="experts hit per step in the benchmark (each is 18.8 MB)")
    a = ap.parse_args()
    if a.bench and (not a.gpu or a.only):
        ap.error("--bench needs --gpu and every case: a speed counts only for kernels that computed the right answer there")
    names, failed = [n for n in CASES if not a.only or a.only in n], 0
    if not names:
        ap.error(f"no case matches {a.only!r}; there are {', '.join(CASES)}")
    print(f"cases on the {(Gpu if a.gpu else Emu).name}, {a.seeds} seeds")
    for name in names:
        t0 = time.time()
        try:
            for seed in range(a.seeds):
                b = Gpu(libcuda=a.libcuda) if a.gpu else Emu(seed)
                note = CASES[name](b, np.random.default_rng(seed))
            print(f"  ok    {name}: {note} ({time.time() - t0:.1f} s)")
        except (AssertionError, E.Fault, RuntimeError) as e:
            failed += 1
            print(f"  FAIL  {name}, seed {seed}: {e}")
    if a.bench and failed:
        print("no timings: some kernels gave wrong answers on this GPU")
    elif a.bench:
        bench(a.libcuda, a.experts)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
