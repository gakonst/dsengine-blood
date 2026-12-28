#!/usr/bin/env python3
"""Layer 20 + layer 21 kernel benchmark: oracle check first, then timing, roofline and the change since the last run.

    python3 bench_layer.py                             # real layer 20 / 21 weights, all cases, both implementations
    python3 bench_layer.py --synthetic                 # no checkpoint needed
    python3 bench_layer.py --cases l20_csa --impl tcgen05 --tokens 2048
    python3 bench_layer.py --cases l20_csa --watch     # rebuild and rerun on every source edit, weights stay on the GPU
    python3 bench_layer.py --cpu-selftest              # everything above on the CPU emulator, no GPU needed

Cases
  l20_csa  layer 20, KV and index source: pack latents + index keys, FP4 indexer, top-k, sparse attention
  l21_csa  layer 21, consumer: the last cone_rows(21) = 2414 rows against layer 20's KV and top-k
  l20_moe  layer 20 routed + shared experts at decode size (64 tokens), l20_moe_prefill at --tokens
  decode   decode attention with prefix-cache ring rehydration and draft positions; verify = draft acceptance
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import ds_oracle as O

ROOT = Path(__file__).resolve().parent
F32 = np.float32
PLUGIN = {"l20_csa": "csa_prefill", "l21_csa": "csa_prefill", "l20_moe": "mxfp4_moe", "l20_moe_prefill": "mxfp4_moe",
          "decode": "decode_kv_swa", "decode_stale": "decode_kv_swa", "verify": "decode_kv_swa"}
DEFAULT_CASES = ["l20_csa", "l21_csa", "l20_moe", "l20_moe_prefill", "decode", "verify"]
# One B300: nominal peaks, and what we measured (streaming copy, dense GEMMs). FP4 measured is an NVFP4 GEMM.
PEAK = {"hbm": 8.0e12, "bf16": 2.25e15, "mxfp8": 4.5e15, "fp4": 13.5e15}
MEASURED = {"hbm": 6.574e12, "bf16": 2.173e15, "mxfp8": 4.055e15, "fp4": 7.809e15}
# ds_batch_plan.h / ds_kernel_io.h
BF16, FP32, FP8, FP4, SCALE, I32, U8 = 1, 2, 3, 4, 5, 6, 7
W13, W13_SF, W2, W2_SF = 1, 2, 3, 4
IO = dict(q=0x100, sink=0x101, out=0x102, chunk=0x103, cu_chunk=0x104, chunk_pos=0x105, qidx=0x106, latent=0x107, index_k=0x108,
          index_q=0x109, index_w=0x10A, ring_pos=0x10B, ckpt=0x10C, ckpt_page=0x10D, prefix_len=0x10E, target=0x10F, verify=0x110,
          x=0x120, y=0x121, s13=0x122, s13_sf=0x123, s2=0x124, s2_sf=0x125)
FLAG_FP4_KV, FLAG_REINIT = 2, 32
BLOCK = 128
EMU_DIMS = dict(hidden=512, inter=256, experts=8)
REAL_DIMS = dict(hidden=5120, inter=2304, experts=384)


# ---------------------------------------------------------------------------------------------------- roofline
def ideal_us(work, ceil):
    """The later of 'all bytes at full HBM speed' and 'all flops at each precision's full rate'."""
    comp = sum(work.get("flops_" + p, 0) / ceil[p] for p in ("bf16", "mxfp8", "fp4"))
    return 1e6 * max(comp, work["hbm_bytes"] / ceil["hbm"])


def attn_work(T, k_slots, rows_bytes):
    """QK and PV over k_slots rows for 64 heads, q in and o out in BF16."""
    return dict(flops_bf16=4 * T * O.H * k_slots * O.D, hbm_bytes=4 * T * O.H * O.D + rows_bytes)


def index_work(T, S, N):
    """FP4 scores over the causal triangle, scores written then read once, top-k out."""
    pairs = T * N // 2
    return dict(flops_fp4=2 * pairs * O.IH * O.ID,
                hbm_bytes=S * N * O.IDX_ROW + T * (O.IH * (O.IDX_ROW + 4) + O.TOPK * 4) + pairs * 8)


def moe_work(T, rows, hit, d):
    h, i = d["hidden"], d["inter"]
    one = 2 * i * (h // 2 + h // 32) + h * (i // 2 + i // 32)
    shared = 3 * i * h + 2 * (i // 32) * (h // 32) + (h // 32) * (i // 32)
    return dict(flops_mxfp8=2 * rows * 3 * i * h, hbm_bytes=hit * one + shared + 6 * T * h)


def add_work(*ws):
    out = {}
    for w in ws:
        for k, v in w.items():
            out[k] = out.get(k, 0) + int(v)
    return out


# ------------------------------------------------------------------------------------------------- case writer
class Case:
    def __init__(self, d, **layer):
        self.dir, self.lines, self.n = d, [], 0
        L = dict(layer_idx=21, kv_source_layer=20, index_source_layer=20, is_engram=0, hidden_size=5120, q_heads=64, head_dim=512,
                 qk_rope_dim=64, q_lora=1280, o_lora=1024, o_groups=8, experts=384, topk=6, moe_inter=2304, swa_window=128,
                 yoco_role=2, yoco_compact_rows=0, expert_base=0)
        L.update(layer)
        self.idx = L["layer_idx"]
        self.lines.append("layer " + " ".join(str(v) for v in L.values()))

    def plan(self, **kw):
        self.lines += [f"plan {k} {int(v)}" for k, v in kw.items()]

    def buf(self, name, arr=None, nbytes=0, reset=False):
        if arr is not None:
            arr = np.ascontiguousarray(arr)
            nbytes = arr.nbytes
        self.lines.append(f"buf {name} {nbytes} {'reset' if reset else 'keep'}")
        if arr is not None:
            arr.tofile(self.dir / f"{name}.bin")
            self.lines.append(f"seg {name} {name}.bin 0 {nbytes} 0")
        return name

    def segs(self, name, parts):
        """parts: [(file, offset, bytes)], laid end to end."""
        self.lines.append(f"buf {name} {sum(p[2] for p in parts)} keep")
        at = 0
        for f, o, b in parts:
            self.lines.append(f"seg {name} {f} {o} {b} {at}")
            at += b

    def ptr(self, field, name):
        self.lines.append(f"ptr {field} {name}")

    def io(self, kind, dtype, name, row=0):
        self.lines.append(f"weight {name} {kind if isinstance(kind, int) else IO[kind]} {dtype} {self.idx} {row}")

    def expect(self, buf, name, dtype, arr, mode, tol, row, rows=None):
        arr = np.ascontiguousarray(arr)
        arr.tofile(self.dir / f"want_{name}.bin")
        rf = "-"
        if rows is not None:
            rf = f"rows_{name}.bin"
            np.asarray(rows, np.int32).tofile(self.dir / rf)
        self.lines.append(f"expect {buf} {name} {dtype} want_{name}.bin {mode} {tol} {row} {rf}")

    def finish(self, work, **meta):
        (self.dir / "meta.json").write_text(json.dumps(dict(work=work, **meta)))
        (self.dir / "case.txt").write_text("\n".join(self.lines) + "\n")  # last: its presence means the case is complete


# ------------------------------------------------------------------------------------------------- attention cases
def attn_inputs(ck, layer, lens, rng, need_index, x=None):
    """Everything the attention kernels read, per token. From real weights: x through the layer's own projections.
    Synthetic: unit-variance stand-ins with the same formats."""
    T = sum(lens)
    pos = np.concatenate([np.arange(n) for n in lens]).astype(np.int32)
    out = dict(pos=pos)
    if ck is None:
        q = rng.standard_normal((T, O.H, O.D), F32)
        kv = rng.standard_normal((T, O.D), F32)
        lat = rng.standard_normal((T, O.D), F32)
        out["sink"] = rng.standard_normal(O.H, F32) * 2
        if need_index:
            out.update(ik=rng.standard_normal((T, O.ID), F32), iq=rng.standard_normal((T, O.IH, O.ID), F32),
                       iw=rng.standard_normal((T, O.IH), F32) * F32(0.02), lat=O.rope(lat, pos))
            # uneven block scales, and a fifth of the keys identical so that exact ties fall on the top-k cut
            out["ik"] *= np.repeat(F32([1, 4, 0.5, 2]), 32)
            out["iq"] *= np.repeat(F32([2, 0.5, 4, 1]), 32)
            out["ik"][1::5] = out["ik"][1]
            hot = np.arange(5, T, 11)  # heads aligned with a mid-context row: the peak moves after the first KV tile
            q[hot, ::3] = 4 * O.lat_vals(O.lat_rows(out["lat"][hot // 2]))[:, None]
        out.update(q=q, kv=kv)
    else:
        a = f"layers.{layer}.attn."
        if x is None:
            x = O.rms_norm(rng.standard_normal((T, 5120), F32), ck.f32(f"layers.{layer}.attn_norm.weight"))
        qr = O.rms_norm(ck.linear(x, a + "wq_a.weight"), ck.f32(a + "q_norm.weight"))
        out["q"] = O.rope(ck.linear(qr, a + "wq_b.weight").reshape(T, O.H, O.D), pos)
        out["kv"] = O.rope(O.rms_norm(ck.linear(x, a + "wkv.weight"), ck.f32(a + "kv_norm.weight")), pos)
        out["sink"] = ck.f32(a + "attn_sink")
        if need_index:
            lat = O.rms_norm(ck.linear(x, a + "compressor.wkv.weight"), ck.f32(a + "compressor.norm.weight"))
            out["ik"] = O.rope(O.rms_norm(ck.linear(lat, a + "indexer.wk.weight"), ck.f32(a + "indexer.k_norm.weight")), pos)
            out["lat"] = O.rope(lat, pos)
            out["iq"] = O.rope(ck.linear(qr, a + "indexer.wq_b.weight").reshape(T, O.IH, O.ID), pos)
            out["iw"] = ck.linear(x, a + "indexer.weights_proj.weight") * F32(O.ID**-0.5 * O.IH**-0.5)
    out["q"] = O.bf16_bits(out["q"])
    out["win"] = O.win_rows(out.pop("kv"))
    return out


def slabs(lens, rng):
    """A shuffled 1-based block table [S, max_blocks], the slab row of every token, and the block count with block 0."""
    mb = (max(lens) + BLOCK - 1) // BLOCK
    need = [(n + BLOCK - 1) // BLOCK for n in lens]
    ids = rng.permutation(sum(need)) + 1
    table = np.zeros((len(lens), mb), np.int32)
    slot, at = [], 0
    for s, n in enumerate(lens):
        table[s, : need[s]] = ids[at : at + need[s]]
        at += need[s]
        p = np.arange(n)
        slot.append(table[s, p // BLOCK] * BLOCK + p % BLOCK)
    return table, np.concatenate(slot).astype(np.int32), sum(need) + 1


def pick(n, k, rng):
    """k sampled rows of n: always the ends, the rest spread."""
    if n <= k:
        return np.arange(n)
    return np.unique(np.concatenate([[0, 1, n - 2, n - 1], rng.choice(n, k - 4, replace=False)]))


def attn_oracle(rows, a, cu, topk, lat, win, win_first, sink):
    """lat, win: per-sequence value arrays; win_first[s]: position of win[s][0]."""
    out = []
    for t in rows:
        s = int(np.searchsorted(cu, t, "right") - 1)
        p = int(a["pos"][t])
        w = np.arange(p - O.WINDOW + 1, p + 1)
        ok = (w >= win_first[s]) & (w >= 0)
        c = topk[t]
        kv = np.concatenate([win[s][np.where(ok, w - win_first[s], 0)], lat[s][np.maximum(c, 0)]])
        out.append(O.sparse_attention(O.bf16_val(a["q"][t]), kv, np.concatenate([ok, c >= 0]), sink))
    return np.stack(out)


def common_plan(c, cu_q, cu_k, table, phase, T, max_len, **kw):
    c.plan(phase=phase, num_tokens=T, num_seqs=len(cu_q) - 1, max_seq_len=max_len, max_kv_len=max_len, swa_window=O.WINDOW,
           kv_block_size=BLOCK, num_kv_blocks=int(table.max()) + 1, flags=FLAG_FP4_KV | kw.pop("flags", 0), **kw)
    for f, n, v in (("cu_seqlens_q_ptr", "cu_q", cu_q), ("cu_seqlens_k_ptr", "cu_k", cu_k), ("block_table_ptr", "table", table)):
        c.ptr(f, c.buf(n, np.asarray(v, np.int32)))


def build_csa(dirs, ck, lens, sample, seed, x20=None, x21=None):
    """Writes l20_csa and l21_csa together: layer 21 reads what layer 20 produced."""
    rng = np.random.default_rng(seed)
    S, T = len(lens), sum(lens)
    cu = np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)
    a = attn_inputs(ck, 20, lens, rng, True, x20)
    table, slot, nblk = slabs(lens, rng)
    lat_r, idx_r = O.lat_rows(a["lat"]), O.idx_rows(a["ik"])
    iq_r = O.idx_rows(a["iq"])
    iq, ik, lat = O.idx_vals(iq_r), O.idx_vals(idx_r), O.lat_vals(lat_r)
    topk = np.concatenate([O.index_topk(iq[cu[s] : cu[s + 1]], a["iw"][cu[s] : cu[s + 1]], ik[cu[s] : cu[s + 1]],
                                        a["pos"][cu[s] : cu[s + 1]] + 1) for s in range(S)])
    lat_s = [lat[cu[s] : cu[s + 1]] for s in range(S)]

    d = dirs["l20_csa"]
    c = Case(d, layer_idx=20, kv_source_layer=20, index_source_layer=20, yoco_role=1)
    common_plan(c, cu, cu, table, 0, T, max(lens), num_prefill_seqs=S)
    c.ptr("positions_ptr", c.buf("pos", a["pos"]))
    c.ptr("slot_mapping_ptr", c.buf("slot", slot))
    c.ptr("indexer_topk_ptr", c.buf("topk", nbytes=T * O.TOPK * 4))
    c.ptr("kv_pool_base_ptr", c.buf("kv_pool", nbytes=nblk * BLOCK * O.LAT_ROW))
    c.ptr("indexer_pool_base_ptr", c.buf("idx_pool", nbytes=nblk * BLOCK * O.IDX_ROW))
    for k, dt, v in (("q", BF16, a["q"]), ("sink", FP32, a["sink"]), ("chunk", FP8, a["win"]), ("latent", FP32, a["lat"]),
                     ("index_k", FP32, a["ik"]), ("index_q", FP4, iq_r), ("index_w", FP32, a["iw"]),
                     ("chunk_pos", I32, np.zeros(S, np.int32))):
        c.io(k, dt, c.buf(k, v))
    c.io("out", BF16, c.buf("out", nbytes=T * O.H * O.D * 2))
    N = (max(lens) + 127) // 128 * 128
    c.lines.append(f"scratch {T * N * 4 + 4096}")
    c.expect("kv_pool", "kv_rows", "u8", lat_r, "exact", 0, O.LAT_ROW, slot)
    c.expect("idx_pool", "index_rows", "u8", idx_r, "exact", 0, O.IDX_ROW, slot)
    # FP32 scores may swap two keys that differ in the last bits; on short runs that must not happen
    c.expect("topk", "topk", "i32", topk, "match", 1.0 if T <= 1000 else 0.995, O.TOPK)
    rows = pick(T, sample, rng)
    win_s = [O.win_vals(a["win"][cu[s] : cu[s + 1]]) for s in range(S)]
    want = attn_oracle(rows, a, cu, topk, lat_s, win_s, [0] * S, a["sink"])
    c.expect("out", "attn_out", "bf16", want, "rel", 3e-3, O.H * O.D, rows)
    pack = dict(hbm_bytes=T * (O.D * 4 + O.ID * 4 + O.LAT_ROW + O.IDX_ROW))
    att = attn_work(T, O.WINDOW + O.TOPK, T * O.TOPK * 4 + T * O.WIN_ROW + T * O.LAT_ROW)
    c.finish(add_work(pack, index_work(T, S, max(lens)), att), T=T, S=S, seqs=lens[:8])

    # layer 21: only the last cone_rows(21) rows of each sequence get here
    keep = [min(n, O.cone_rows(21)) for n in lens]
    b = attn_inputs(ck, 21, lens, rng, False, x21)
    sel = np.concatenate([np.arange(cu[s + 1] - keep[s], cu[s + 1]) for s in range(S)])
    b = {k: (v if k == "sink" else v[sel]) for k, v in b.items()}
    cu2, T2 = np.concatenate([[0], np.cumsum(keep)]).astype(np.int32), sum(keep)
    first = np.array([lens[s] - keep[s] for s in range(S)], np.int32)
    c = Case(dirs["l21_csa"])
    common_plan(c, cu2, cu, table, 0, T2, max(lens), num_prefill_seqs=S)
    c.ptr("positions_ptr", c.buf("pos", b["pos"]))
    c.ptr("indexer_topk_ptr", c.buf("topk", topk))
    pool = np.zeros((nblk * BLOCK, O.LAT_ROW), np.uint8)
    pool[slot] = lat_r
    c.ptr("kv_pool_base_ptr", c.buf("kv_pool", pool))
    for k, dt, v in (("q", BF16, b["q"]), ("sink", FP32, b["sink"]), ("chunk", FP8, b["win"]), ("chunk_pos", I32, first),
                     ("qidx", I32, sel.astype(np.int32))):
        c.io(k, dt, c.buf(k, v))
    c.io("out", BF16, c.buf("out", nbytes=T2 * O.H * O.D * 2))
    rows = pick(T2, sample, rng)
    win_s = [O.win_vals(b["win"][cu2[s] : cu2[s + 1]]) for s in range(S)]
    want = attn_oracle(rows, b, cu2, topk[sel], lat_s, win_s, first, b["sink"])
    c.expect("out", "attn_out", "bf16", want, "rel", 3e-3, O.H * O.D, rows)
    kv_bytes = T2 * O.WIN_ROW + T2 * O.LAT_ROW if T2 >= O.WINDOW else T2 * (O.WINDOW * O.WIN_ROW + O.TOPK * O.LAT_ROW)
    c.finish(attn_work(T2, O.WINDOW + O.TOPK, T2 * O.TOPK * 4 + kv_bytes), T=T2, S=S, seqs=keep[:8])


def build_decode(dirs, batch, ctx, draft, sample, seed):
    """decode: prefix-hit sequences (every other one) start with a ring full of another request's rows at the same
    positions, so only the rehydration step makes them right. decode_stale is the same step without the reinit flag and
    must fail. verify: draft acceptance and ring rollback."""
    rng = np.random.default_rng(seed)
    S, Q, R = batch, draft + 1, 256
    lens = [int(ctx - rng.integers(0, max(1, ctx // 4))) for _ in range(S)]
    lens[-1] = min(lens[-1], 57)  # shorter than the window
    T = S * Q
    cu = (np.arange(S + 1) * Q).astype(np.int32)
    table, slot, nblk = slabs(lens, rng)
    lat_r = np.concatenate([O.lat_rows(rng.standard_normal((n, O.D), F32)) for n in lens])
    pool = np.zeros((nblk * BLOCK, O.LAT_ROW), np.uint8)
    pool[slot] = lat_r
    cul = np.concatenate([[0], np.cumsum(lens)])
    pos = np.concatenate([n + np.arange(Q) for n in lens]).astype(np.int32)
    topk = np.full((T, O.TOPK), -1, np.int32)
    for t in range(T):
        n = lens[t // Q]
        k = min(n, O.TOPK - (t % 7))
        topk[t, :k] = np.sort(rng.choice(n, k, replace=False))
    q = O.bf16_bits(rng.standard_normal((T, O.H, O.D), F32))
    sink = rng.standard_normal(O.H, F32)
    new = O.win_rows(rng.standard_normal((T, O.D), F32))
    mask = np.array([s % 2 == 0 for s in range(S)], np.uint8)
    ring = O.win_rows(rng.standard_normal((S * R, O.D), F32)).reshape(S, R, O.WIN_ROW)
    ring_pos = np.full((S, R), -1, np.int32)
    ckpt = np.zeros((S + 1, BLOCK, O.WIN_ROW), np.uint8)
    page = (rng.permutation(S) + 1).astype(np.int32)
    win, first = [], []
    want_pos = np.full((S, R), -1, np.int32)
    for s, n in enumerate(lens):
        have = min(n, R)
        p = np.arange(n - have, n)
        truth = O.win_rows(rng.standard_normal((have, O.D), F32))
        ring_pos[s, p % R] = p  # a masked ring claims the right positions but holds another request's rows
        if mask[s]:
            w = p[-O.WINDOW :]
            ckpt[page[s], w % BLOCK] = truth[-O.WINDOW :]
            want_pos[s, w % R] = w
        else:
            ring[s, p % R] = truth
            want_pos[s, p % R] = p
        np_ = n + np.arange(Q)
        want_pos[s, np_ % R] = np_
        in_ring = min(n, O.WINDOW)
        if s == 1 and n > 100:  # a ring that starts late: older slots hold junk and are marked empty
            in_ring = 50
            gone = p[p < n - 50] % R
            ring_pos[s, gone] = -1
            want_pos[s, gone[~np.isin(gone, np_ % R)]] = -1
            ring[s, gone] = O.win_rows(rng.standard_normal((len(gone), O.D), F32))
        win.append(O.win_vals(np.concatenate([truth[-in_ring:], new[s * Q : (s + 1) * Q]])))
        first.append(n - in_ring)
    base = dict(pos=pos, q=q)
    rows = pick(T, sample, rng)
    lat_s = [O.lat_vals(lat_r[cul[s] : cul[s + 1]]) for s in range(S)]
    want = attn_oracle(rows, base, cu, topk, lat_s, win, first, sink)
    kv_bytes = T * (O.WINDOW * O.WIN_ROW + O.TOPK * O.LAT_ROW)
    work = attn_work(T, O.WINDOW + O.TOPK, T * O.TOPK * 4 + kv_bytes)
    for name, flag in (("decode", FLAG_REINIT), ("decode_stale", 0)):
        c = Case(dirs[name])
        common_plan(c, cu, cul, table, 3 if draft else 1, T, max(lens), num_decode_seqs=S, draft_k=draft, flags=flag)
        c.ptr("positions_ptr", c.buf("pos", pos))
        c.ptr("indexer_topk_ptr", c.buf("topk", topk))
        c.ptr("kv_pool_base_ptr", c.buf("kv_pool", pool))
        c.ptr("swa_pool_base_ptr", c.buf("ring", ring, reset=True))
        c.ptr("swa_reinit_mask_ptr", c.buf("mask", mask))
        for k, dt, v in (("q", BF16, q), ("sink", FP32, sink), ("chunk", FP8, new), ("chunk_pos", I32, np.array(lens, np.int32)),
                         ("ckpt", FP8, ckpt), ("ckpt_page", I32, page), ("prefix_len", I32, np.array(lens, np.int32))):
            c.io(k, dt, c.buf(k, v))
        c.io("ring_pos", I32, c.buf("ring_pos", ring_pos, reset=True))
        c.io("out", BF16, c.buf("out", nbytes=T * O.H * O.D * 2))
        c.expect("out", "attn_out", "bf16", want, "rel", 3e-3, O.H * O.D, rows)
        if flag:
            c.expect("ring_pos", "ring_positions", "i32", want_pos, "exact", 0, R)
            slots = np.concatenate([s * R + (lens[s] + np.arange(Q)) % R for s in range(S)])
            c.expect("ring", "ring_new_rows", "u8", new, "exact", 0, O.WIN_ROW, slots)
        c.finish(work, T=T, S=S, seqs=lens[:8])

    # verify: sequence s accepts exactly s % (draft + 1) drafts
    tok = rng.integers(0, 129280, T).astype(np.int32)
    tgt = rng.integers(0, 129280, T).astype(np.int32)
    res = np.zeros((S, 2), np.int32)
    vpos = want_pos.copy()
    for s in range(S):
        n_ok = s % Q
        a, b = s * Q, (s + 1) * Q
        tgt[a : b - 1] = tok[a + 1 : b]
        if n_ok < draft:
            tgt[a + n_ok] = (tok[a + n_ok + 1] + 1) % 129280
        res[s] = n_ok, tgt[a + n_ok]
        vpos[s][vpos[s] > lens[s] + n_ok] = -1
    c = Case(dirs["verify"])
    common_plan(c, cu, cul, table, 3, T, max(lens), num_decode_seqs=S, draft_k=draft)
    c.ptr("token_ids_ptr", c.buf("tok", tok))
    c.ptr("positions_ptr", c.buf("pos", pos))
    c.io("target", I32, c.buf("target", tgt))
    c.io("verify", I32, c.buf("verify", nbytes=S * 8))
    c.io("ring_pos", I32, c.buf("ring_pos", want_pos, reset=True))
    c.expect("verify", "accepted", "i32", res, "exact", 0, 2)
    c.expect("ring_pos", "ring_rollback", "i32", vpos, "exact", 0, R)
    c.finish(dict(hbm_bytes=T * 12 + S * (8 + R * 4)), T=T, S=S, seqs=lens[:8])


# ------------------------------------------------------------------------------------------------------- MoE case
def build_moe(d, ck, T, sample, seed, layer, dims, x=None):
    rng = np.random.default_rng(seed)
    h, i, E, k = dims["hidden"], dims["inter"], dims["experts"], 6
    c = Case(d, layer_idx=layer, hidden_size=h, moe_inter=i, experts=E)
    p = f"layers.{layer}.ffn."
    if ck is None:
        x = rng.standard_normal((T, h), F32)
        g = rng.standard_normal((E, h), F32) * F32(h**-0.5)
        bias = np.zeros(E, F32)
        w13 = rng.integers(0, 256, (E, 2 * i, h // 2), np.uint8)
        w2 = rng.integers(0, 256, (E, h, i // 2), np.uint8)
        f13, f2 = rng.integers(119, 125, (E, 2 * i, h // 32)).astype(np.uint8), rng.integers(117, 122, (E, h, i // 32)).astype(np.uint8)
        s13, s2 = O.e4m3_enc(rng.standard_normal((2 * i, h), F32)), O.e4m3_enc(rng.standard_normal((h, i), F32))
        g13, g2 = rng.integers(120, 125, (2 * i // 32, h // 32)).astype(np.uint8), rng.integers(120, 125, (h // 32, i // 32)).astype(np.uint8)
        for n, v in (("w13", w13), ("w13_sf", f13), ("w2", w2), ("w2_sf", f2), ("s13", s13), ("s13_sf", g13), ("s2", s2), ("s2_sf", g2)):
            c.buf(n, v)

        def routed(e):
            return O.fp4_weight(w13[e], f13[e]), O.fp4_weight(w2[e], f2[e])

        shared = O.fp8_weight(s13, g13), O.fp8_weight(s2, g2)
    else:
        if x is None:
            x = O.rms_norm(rng.standard_normal((T, h), F32), ck.f32(f"layers.{layer}.ffn_norm.weight"))
        g, bias = ck.f32(p + "gate.weight"), ck.f32(p + "gate.bias")

        def at(e, w, part):
            return ck.where(f"{p}experts.{e}.{w}.{part}")[:3]

        # the checkpoint's own bytes, stacked by the loader: no copies on disk
        c.segs("w13", [at(e, w, "weight") for e in range(E) for w in ("w1", "w3")])
        c.segs("w13_sf", [at(e, w, "scale") for e in range(E) for w in ("w1", "w3")])
        c.segs("w2", [at(e, "w2", "weight") for e in range(E)])
        c.segs("w2_sf", [at(e, "w2", "scale") for e in range(E)])
        sh = p + "shared_experts."
        c.segs("s13", [ck.where(f"{sh}{w}.weight")[:3] for w in ("w1", "w3")])
        c.segs("s13_sf", [ck.where(f"{sh}{w}.scale")[:3] for w in ("w1", "w3")])
        c.segs("s2", [ck.where(sh + "w2.weight")[:3]])
        c.segs("s2_sf", [ck.where(sh + "w2.scale")[:3]])

        def routed(e):
            return (np.concatenate([ck.f32(f"{p}experts.{e}.{w}.weight") for w in ("w1", "w3")]), ck.f32(f"{p}experts.{e}.w2.weight"))

        shared = np.concatenate([ck.f32(sh + "w1.weight"), ck.f32(sh + "w3.weight")]), ck.f32(sh + "w2.weight")
    x = O.bf16(x)
    ids, w = O.gate(x, g, bias, k)
    for kind, dt, n in ((W13, FP4, "w13"), (W13_SF, SCALE, "w13_sf"), (W2, FP4, "w2"), (W2_SF, SCALE, "w2_sf"), ("s13", FP8, "s13"),
                        ("s13_sf", SCALE, "s13_sf"), ("s2", FP8, "s2"), ("s2_sf", SCALE, "s2_sf")):
        c.io(kind, dt, n, h // 2 if n == "w13" else (i // 2 if n == "w2" else 0))
    c.io("x", BF16, c.buf("x", O.bf16_bits(x)))
    c.io("y", FP32, c.buf("y", nbytes=T * h * 4))
    c.plan(phase=1 if T <= 1024 else 0, num_tokens=T, num_seqs=1, swa_window=O.WINDOW)
    c.ptr("moe_expert_ids_ptr", c.buf("ids", ids))
    c.ptr("moe_expert_weights_ptr", c.buf("route_w", w))
    R = T * (k + 1)
    c.lines.append(f"scratch {T * h * 33 // 32 + R * (4 * i + i * 33 // 32 + 2 * h + 8) + (1 << 16)}")
    rows = pick(T, sample, rng)
    y = np.zeros((len(rows), h), F32)
    sub, wsub = ids[rows], w[rows]
    for e in np.unique(sub):  # ascending ids, FP32 sums, shared expert last: the official order
        a13, a2 = routed(e)
        r, j = np.nonzero(sub == e)
        y[r] += O.expert(x[rows[r]], a13, a2, wsub[r, j][:, None])
    y += O.expert(x[rows], *shared, np.ones((len(rows), 1), F32))
    c.expect("y", "moe_out", "f32", y, "rel", 3e-3, h, rows)
    c.finish(moe_work(T, R, len(np.unique(ids)), dims), T=T, S=1, experts_hit=len(np.unique(ids)))


# ---------------------------------------------------------------------------------------------------- the runner
def prepare(args, cases, cpu):
    """Builds missing cases in the cache and returns {case: dir}. The key covers the parameters and this code."""
    ck = None if args.synthetic else O.Checkpoint(args.weights_dir)
    code = hashlib.sha256((ROOT / "ds_oracle.py").read_bytes() + Path(__file__).read_bytes()).hexdigest()[:12]
    src = "synthetic" if ck is None else str(Path(args.weights_dir).resolve())
    lens = args.seq_lens or [args.tokens]
    if ck:
        (i, h), e = ck.where("layers.20.ffn.experts.0.w1.scale")[4], ck.where("layers.20.ffn.gate.weight")[4][0]
        dims = dict(hidden=h * 32, inter=i, experts=e)
    else:
        dims = EMU_DIMS if cpu else REAL_DIMS
    x20 = np.load(args.x20) if args.x20 else None
    x21 = np.load(args.x21) if args.x21 else None

    def slot(name, *key):
        h = hashlib.sha256(repr((name, code, src, args.seed, args.oracle_rows, args.x20, args.x21, *key)).encode()).hexdigest()[:12]
        return Path(args.cache) / f"{name}-{h}"

    dirs = {"l20_csa": slot("l20_csa", lens), "l21_csa": slot("l21_csa", lens),
            "l20_moe": slot("l20_moe", args.decode_tokens, dims), "l20_moe_prefill": slot("l20_moe_prefill", args.tokens, dims)}
    dec = (args.batch, args.context, args.draft_k)
    dirs.update({n: slot(n, *dec) for n in ("decode", "decode_stale", "verify")})

    def fresh(names):
        if not set(names) & set(cases) or all((dirs[n] / "case.txt").exists() for n in names):
            return False
        for n in names:
            shutil.rmtree(dirs[n], ignore_errors=True)
            dirs[n].mkdir(parents=True)
        print(f"building {', '.join(names)} (cached for the next run)", file=sys.stderr)
        return True

    if fresh(["l20_csa", "l21_csa"]):
        build_csa(dirs, ck, lens, args.oracle_rows, args.seed, x20, x21)
    if fresh(["decode", "decode_stale", "verify"]):
        build_decode(dirs, *dec, args.oracle_rows, args.seed + 1)
    for n, t in (("l20_moe", args.decode_tokens), ("l20_moe_prefill", args.tokens)):
        if fresh([n]):
            build_moe(dirs[n], ck, t, min(args.oracle_rows, 8 if ck else 64), args.seed + 2, 20, dims)
    return {c: dirs[c] for c in cases}


def score(res, meta):
    """Adds roofline numbers to one micro_bench result."""
    if "us" not in res:
        return res
    us, work = res["us"]["median"], meta["work"]
    flops = sum(v for k, v in work.items() if k.startswith("flops_"))
    res["roofline"] = {
        "ideal_us_peak": ideal_us(work, PEAK), "pct_of_peak": 100 * ideal_us(work, PEAK) / us,
        "ideal_us_measured": ideal_us(work, MEASURED), "pct_of_measured": 100 * ideal_us(work, MEASURED) / us,
        "hbm_TBps": work["hbm_bytes"] / us / 1e6, "tflops": flops / us / 1e6,
        "bound": "compute" if ideal_us(work, PEAK) * PEAK["hbm"] / 1e6 > work["hbm_bytes"] * 1.0001 else "hbm"}
    # the plugin computes the same totals on its own
    res["work_matches_plugin"] = res["hbm_bytes"] == work["hbm_bytes"] and res["flops"] == flops
    return res


def diff(old, new):
    if not old or "us" not in old or "us" not in new:
        return None
    a, b = old["us"]["median"], new["us"]["median"]
    return {"delta_us": b - a, "speedup_x": a / b, "delta_roofline_pct": new["roofline"]["pct_of_measured"] - old["roofline"]["pct_of_measured"]}


def show(name, res, d, color):
    paint = (lambda s, c: f"\033[{c}m{s}\033[0m") if color else (lambda s, c: s)
    ok = paint("PASS", 32) if res["pass"] else paint("FAIL", 31)
    line = f"{ok} {name:<16} {res['impl']:<8}"
    if res["status"]:
        return print(line + f" run() returned status {res['status']}", flush=True)
    if "us" in res:
        r = res["roofline"]
        line += (f" {res['us']['median']:>10.1f} us  p10 {res['us']['p10']:.1f}  p90 {res['us']['p90']:.1f}  "
                 f"{r['pct_of_measured']:.1f}% of measured ceiling, {r['pct_of_peak']:.1f}% of peak ({r['bound']}-bound)  "
                 f"{r['hbm_TBps']:.2f} TB/s  {r['tflops']:.0f} TFLOPS")
    if d:
        c = 32 if d["speedup_x"] > 1.01 else (31 if d["speedup_x"] < 0.99 else 33)
        line += paint(f"  [{d['delta_us']:+.1f} us, {d['speedup_x']:.3f}x, {d['delta_roofline_pct']:+.2f} pt]", c)
    print(line)
    for k in res.get("checks", []):
        if k["mode"] == "rel":
            a, r, c = (float("nan") if k[n] is None else k[n] for n in ("max_abs_err", "rel_l2", "cosine_sim"))
            t = f"max_abs_err {a:.3g}  rel_l2 {r:.3g} (limit {k['tolerance']:g})  cosine {c:.8f}"
        else:
            t = f"{100 * k['match']:.4f}% equal ({'must be all' if k['mode'] == 'exact' else 'limit ' + format(100 * k['tolerance'], 'g') + '%'})"
        print(f"       {'ok  ' if k['pass'] else paint('BAD ', 31)} {k['name']:<16} {t}", flush=True)


def bench_cmd(build, d, case, impl, args):
    cmd = [str(build / "libds_micro_bench"), "--case", str(d), "--plugin", str(build / f"libds_{PLUGIN[case]}.so"), "--impl", impl,
           "--warmup", str(args.warmup), "--iters", str(args.iters), "--flush-mb", str(args.flush_mb), "--device", str(args.device)]
    return cmd + (["--dump", args.dump] if args.dump else [])


def run_case(build, d, case, impl, args):
    p = subprocess.run(bench_cmd(build, d, case, impl, args), capture_output=True, text=True)
    if p.returncode or not p.stdout.strip():
        return {"pass": False, "status": -1, "impl": impl, "error": p.stderr.strip()[-2000:]}
    meta = json.loads((d / "meta.json").read_text())
    return score(json.loads(p.stdout.strip().splitlines()[-1]), meta)


def gpu_state(device):
    """Clocks before timing: a GPU that is not at its top clock makes runs incomparable."""
    q = "name,clocks.sm,clocks.max.sm,clocks.mem,temperature.gpu,clocks_event_reasons.active"
    try:
        o = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits", "-i", str(device)],
                           capture_output=True, text=True, timeout=10)
        v = [s.strip() for s in o.stdout.strip().split(",")]
        return dict(zip(q.split(","), v)) if o.returncode == 0 and len(v) == 6 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def ncu(build, dirs, args):
    if not shutil.which("ncu"):
        sys.exit("--ncu needs Nsight Compute (ncu) on PATH")
    for case, d in dirs.items():
        for impl in args.impl:
            out = Path(args.cache) / f"ncu_{case}_{impl}"
            args2 = argparse.Namespace(**{**vars(args), "warmup": 0, "iters": 1, "flush_mb": 0})
            subprocess.run(["ncu", "-f", "-o", str(out), "--set", "detailed", *bench_cmd(build, d, case, impl, args2)], check=True)
            print(f"wrote {out}.ncu-rep")


def watch(build, dirs, args, color):
    """The edit loop: a source change rebuilds one plugin, the running micro_bench reloads it, buffers stay put."""
    if len(dirs) != 1 or len(args.impl) != 1:
        sys.exit("--watch takes one case and one --impl")
    (case, d), impl = next(iter(dirs.items())), args.impl[0]
    target = os.path.relpath(build / f"libds_{PLUGIN[case]}.so", ROOT)
    meta = json.loads((d / "meta.json").read_text())
    p = subprocess.Popen(bench_cmd(build, d, case, impl, args) + ["--watch"], stdout=subprocess.PIPE, text=True)
    os.set_blocking(p.stdout.fileno(), False)
    files = [*ROOT.glob("src/*.cu*"), *ROOT.glob("include/*.h")]

    def stamp():
        return max(f.stat().st_mtime_ns for f in files if f.exists())

    seen, prev, t0, buf = stamp(), None, time.time(), ""
    try:
        while p.poll() is None:
            now = stamp()
            if now != seen:
                seen, t0 = now, time.time()
                if subprocess.run(["ninja", target], cwd=ROOT).returncode:
                    print("build failed, still running the last good kernel", flush=True)
            buf += p.stdout.read() or ""
            *done, buf = buf.split("\n")
            for line in done:
                res = score(json.loads(line), meta)
                show(case, res, diff(prev, res), color)
                print(f"       edit to result: {time.time() - t0:.1f} s", flush=True)
                prev = res if res["pass"] else prev
            time.sleep(0.05)
    except KeyboardInterrupt:
        p.terminate()
    return p.wait()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights-dir", default=os.environ.get("DS_WEIGHTS_DIR", "/data/models/DeepSeek-V4.1-Flash-1214"))
    ap.add_argument("--synthetic", action="store_true", help="random inputs and weights, no checkpoint")
    ap.add_argument("--cases", default=",".join(DEFAULT_CASES))
    ap.add_argument("--impl", default="ref,tcgen05", help="ref (portable CUDA), tcgen05 (tensor cores), or both")
    ap.add_argument("--tokens", type=int, default=8192, help="prefill tokens")
    ap.add_argument("--seq-lens", type=lambda s: [int(v) for v in s.split(",")], help="several prefill sequences")
    ap.add_argument("--decode-tokens", type=int, default=64)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--context", type=int, default=8192)
    ap.add_argument("--draft-k", type=int, default=5)
    ap.add_argument("--x20", help=".npy with real layer-20 attention inputs [tokens, 5120], instead of random ones")
    ap.add_argument("--x21", help=".npy with real layer-21 attention inputs")
    ap.add_argument("--oracle-rows", type=int, default=48, help="output rows checked against the oracle")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--flush-mb", type=int, default=1024, help="written before every timed run to empty L2; 0 = off")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cache", default=os.environ.get("DS_BENCH_CACHE", str(ROOT / "bench_cache")))
    ap.add_argument("--baseline", default=str(ROOT / "baselines/last.json"), help="previous results, updated after a pass")
    ap.add_argument("--json", action="store_true", help="print one JSON document instead of the table")
    ap.add_argument("--dump", help="directory for raw kernel outputs")
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--ncu", action="store_true", help="profile with Nsight Compute instead of timing")
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--cpu", action="store_true", help="use the CPU emulator builds")
    ap.add_argument("--cpu-selftest", action="store_true")
    args = ap.parse_args()
    if args.cpu_selftest:
        import selftest
        return selftest.main()
    args.impl = args.impl.split(",")
    cases = args.cases.split(",")
    bad = [c for c in cases if c not in PLUGIN] + [i for i in args.impl if i not in ("ref", "tcgen05")]
    if bad:
        ap.error(f"unknown case or impl: {bad}")
    build = ROOT / "build" / ("cpu" if args.cpu else "")
    if not args.no_build:
        if not (ROOT / "build.ninja").exists():
            subprocess.run([sys.executable, "gen_ninja.py"], cwd=ROOT, check=True)
        subprocess.run(["ninja", "--quiet", "cpu" if args.cpu else "gpu"], cwd=ROOT, check=True)
    dirs = prepare(args, cases, args.cpu)
    if args.ncu:
        return ncu(build, dirs, args)
    color = sys.stdout.isatty() and not args.json
    if args.watch:
        return watch(build, dirs, args, color)
    base = Path(args.baseline)
    old = json.loads(base.read_text()) if base.exists() else {}
    state, out, ok = None if args.cpu else gpu_state(args.device), {}, True
    if state and not args.json:
        print("GPU " + "  ".join(f"{k} {v}" for k, v in state.items()))
    for case, d in dirs.items():
        for impl in args.impl if case != "verify" else args.impl[:1]:  # verify has one implementation
            res = run_case(build, d, case, impl, args)
            key = f"{d.name}/{impl}/{res.get('target', '?')}"
            res["diff"] = diff(old.get(key), res)
            out[key] = res
            ok &= res["pass"]
            if not args.json:
                show(case, res, res["diff"], color)
                if res.get("error"):
                    print("       " + res["error"].replace("\n", "\n       "))
    good = {k: v for k, v in out.items() if v["pass"] and "us" in v}
    if good:
        base.parent.mkdir(parents=True, exist_ok=True)
        base.write_text(json.dumps({**old, **good}, indent=1))
    if args.json:
        print(json.dumps({"gpu": state, "ok": ok, "results": out}, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
