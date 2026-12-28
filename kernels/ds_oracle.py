"""NumPy reference for the kernels in this directory: DeepSeek-V4.1-Flash number formats, attention, indexer and MoE,
plus a safetensors reader. No GPU, no deep-learning framework, no serving engine."""
import json
import mmap
import struct
from pathlib import Path

import numpy as np

F32, F64 = np.float32, np.float64
H, D, WINDOW, IH, ID, TOPK = 64, 512, 128, 32, 128, 512
WIN_ROW, LAT_ROW, IDX_ROW = 528, 288, 68
LAYERS, LAST_KV_SOURCE = 40, 20

# ------------------------------------------------------------------------------------------------------ formats


def _e4m3_table():
    c = np.arange(256)
    s, e, m = np.where(c & 128, -1.0, 1.0), (c >> 3) & 15, c & 7
    v = np.where(e == 0, m * 2.0**-9, (1 + m / 8) * 2.0 ** (e - 7.0)) * s
    v[(c & 127) == 127] = np.nan
    return v.astype(F32)


E4M3 = _e4m3_table()
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], F32)


def _enc(x, table, man_shift):
    """Nearest code in an ascending table of non-negative values, ties to the even code, sign in bit man_shift."""
    a = np.abs(x).astype(F64)
    hi = np.clip(np.searchsorted(table, a), 1, len(table) - 1)
    lo = hi - 1
    dl, dh = a - table[lo], table[hi] - a
    code = np.where((dl < dh) | ((dl == dh) & (lo % 2 == 0)), lo, hi)
    return (code | (np.signbit(x).astype(np.int64) << man_shift)).astype(np.uint8)


def e4m3_enc(x):
    return _enc(x, E4M3[:127].astype(F64), 7)


def e2m1_enc(x):
    return _enc(x, E2M1[:8].astype(F64), 3)


def ue8m0(c):
    return np.ldexp(F32(1), c.astype(np.int32) - 127).astype(F32)


def pow2_ceil_code(v):
    m, e = np.frexp(v.astype(F32))
    return (np.where(m == 0.5, e - 1, e) + 127).astype(np.uint8)


def bf16_bits(x):
    u = np.ascontiguousarray(x, F32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def bf16_val(b):
    return (b.astype(np.uint32) << 16).view(F32)


def bf16(x):
    return bf16_val(bf16_bits(x)).reshape(np.shape(x))


def nibbles(codes):
    return (codes[..., 0::2] | (codes[..., 1::2] << 4)).astype(np.uint8)


def unnibble(b):
    return np.stack([b & 15, b >> 4], -1).reshape(*b.shape[:-1], -1)


# ------------------------------------------------------------------------------------------- quantizers and rows


def act_quant(x):
    """-> E4M3 codes [..., n], UE8M0 codes [..., n / 32]"""
    x = np.asarray(x, F32)
    b = x.reshape(*x.shape[:-1], -1, 32)
    sc = pow2_ceil_code(np.maximum(np.abs(b).max(-1), F32(1e-4)) * F32(1 / 448))
    return e4m3_enc(np.clip(b / ue8m0(sc)[..., None], -448, 448)).reshape(x.shape), sc


def act_dequant(c, sc):
    return (E4M3[c].reshape(*c.shape[:-1], -1, 32) * ue8m0(sc)[..., None]).reshape(c.shape)


def act_qdq(x):
    return act_dequant(*act_quant(x))


def win_rows(x):
    c, sc = act_quant(x)
    return np.concatenate([c, sc], -1)


def win_vals(r):
    n = r.shape[-1] * 32 // 33
    return act_dequant(r[..., :n], r[..., n:])


def lat_rows(x):
    """Compressed KV: E2M1 with one E4M3 scale per 16."""
    b = np.asarray(x, F32).reshape(*x.shape[:-1], -1, 16)
    sc = e4m3_enc(np.minimum(np.maximum(np.abs(b).max(-1), F32(6 * 2.0**-9)) / F32(6), F32(448)))
    c = e2m1_enc(np.clip(b / E4M3[sc][..., None], -6, 6)).reshape(x.shape)
    return np.concatenate([nibbles(c), sc], -1)


def lat_vals(r):
    n = r.shape[-1] * 16 // 9
    v = E2M1[unnibble(r[..., : n // 2])].reshape(*r.shape[:-1], -1, 16)
    return (v * E4M3[r[..., n // 2 :]][..., None]).reshape(*r.shape[:-1], n)


def idx_rows(x):
    """Index queries and keys: E2M1 with one UE8M0 scale per 32."""
    b = np.asarray(x, F32).reshape(*x.shape[:-1], -1, 32)
    sc = pow2_ceil_code(np.maximum(np.abs(b).max(-1), F32(6 * 2.0**-126)) * F32(1 / 6))
    c = e2m1_enc(np.clip(b / ue8m0(sc)[..., None], -6, 6)).reshape(x.shape)
    return np.concatenate([nibbles(c), sc], -1)


def idx_vals(r):
    v = E2M1[unnibble(r[..., :64])].reshape(*r.shape[:-1], -1, 32)
    return (v * ue8m0(r[..., 64:])[..., None]).reshape(*r.shape[:-1], 128)


def fp8_weight(w, sc):
    n, k = w.shape
    return E4M3[w] * np.repeat(np.repeat(ue8m0(sc), 32, 0)[:n], 32, 1)[:, :k]


def fp4_weight(w, sc):
    return E2M1[unnibble(w)] * np.repeat(ue8m0(sc), 32, 1)


# --------------------------------------------------------------------------------------------------- model pieces


def rms_norm(x, w, eps=1e-20):
    x = x.astype(F64)
    return (w * (x / np.sqrt(np.mean(x * x, -1, keepdims=True) + eps))).astype(F32)


def rope_tables(pos, dim=64, theta=160000.0, orig=65536, factor=16.0, fast=32, slow=1):
    """cos, sin [len(pos), dim / 2] of the compressing layers (theta 160000 with YaRN)."""
    f = (F32(1) / (F32(theta) ** (np.arange(0, dim, 2, dtype=F32) / F32(dim)))).astype(F32)

    def at(rot):
        return dim * np.log(orig / (rot * 2 * np.pi)) / (2 * np.log(theta))

    lo, hi = max(int(np.floor(at(fast))), 0), min(int(np.ceil(at(slow))), dim - 1)
    ramp = np.clip((np.arange(dim // 2, dtype=F32) - F32(lo)) / F32(max(hi - lo, 1e-3)), 0, 1)
    f = (f / F32(factor) * ramp + f * (F32(1) - ramp)).astype(F32)
    a = (np.asarray(pos, F32)[:, None] * f[None]).astype(F32).astype(F64)
    return np.cos(a), np.sin(a)


def rope(x, pos):
    """Rotates the last 64 dims of x [n, ..., d], one position per row."""
    c, s = rope_tables(pos)
    if x.ndim == 3:
        c, s = c[:, None], s[:, None]
    y = x.astype(F32).copy()
    a, b = x[..., -64::2].astype(F64), x[..., -63::2].astype(F64)
    y[..., -64::2], y[..., -63::2] = a * c - b * s, a * s + b * c
    return y


def cone_rows(layer):
    """Prompt rows a consumer layer (21-39) must compute: its own output plus every window above it."""
    return 1 + (WINDOW - 1) * (LAYERS - layer)


def sparse_attention(q, rows, valid, sink):
    """q [h, d], rows [k, d], valid [k] -> [h, d], in float64."""
    if not valid.any():
        return np.zeros(q.shape, F32)
    kv = rows[valid].astype(F64)
    s = q.astype(F64) @ kv.T * D**-0.5
    m = s.max(-1, keepdims=True)
    p = np.exp(s - m)
    return (p @ kv / (p.sum(-1, keepdims=True) + np.exp(sink.astype(F64)[:, None] - m))).astype(F32)


def index_topk(iq, w, ik, vis, k=TOPK, chunk=512):
    """iq [t, 32, 128], w [t, 32], ik [n, 128], vis [t] -> [t, k] ascending positions, -1 padded."""
    out = np.full((len(iq), k), -1, np.int32)
    n = len(ik)
    for t0 in range(0, len(iq), chunk):
        qs, ws = iq[t0 : t0 + chunk].astype(F64), w[t0 : t0 + chunk].astype(F64)
        sc = np.zeros((len(qs), n))
        for h in range(IH):
            sc += np.maximum(qs[:, h] @ ik.T.astype(F64), 0) * ws[:, h, None]
        for i in range(len(qs)):
            v = int(vis[t0 + i])
            if v <= k:
                out[t0 + i, :v] = np.arange(v)
            else:
                order = np.argsort(-sc[i, :v], kind="stable")[:k]  # ties to the lower position
                out[t0 + i] = np.sort(order)
    return out


def gate(x, w, bias, k=6, scale=1.5):
    s = np.sqrt(np.logaddexp(0.0, x.astype(F64) @ w.T.astype(F64)))
    ids = np.argsort(-(s + bias), -1, kind="stable")[:, :k]
    p = np.take_along_axis(s, ids, -1)
    return ids.astype(np.int32), (p / (p.sum(-1, keepdims=True) + 1e-20) * scale).astype(F32)


def expert(x, w13, w2, rw):
    """x [n, h] raw activations, w13 = [w1 | w3], both dequantized; rw [n, 1]. The official precision and op order."""
    d1 = bf16((act_qdq(x).astype(F64) @ w13.T.astype(F64)).astype(F32))
    n = d1.shape[1] // 2
    g, u = np.minimum(d1[:, :n], 10.0), np.clip(d1[:, n:], -10.0, 10.0)
    h = bf16((rw * (g / (1 + np.exp(-g.astype(F64))) * u)).astype(F32))
    return bf16((act_qdq(h).astype(F64) @ w2.T.astype(F64)).astype(F32))


# ----------------------------------------------------------------------------------------------------- safetensors


class Checkpoint:
    """A sharded safetensors directory, read through mmap. Finds layers.N.* and model.layers.N.* names alike."""

    NP = {"F32": F32, "BF16": np.uint16, "I8": np.uint8, "U8": np.uint8, "F8_E4M3": np.uint8, "F8_E8M0": np.uint8, "I32": np.int32}

    def __init__(self, path):
        self.dir = Path(path)
        idx = self.dir / "model.safetensors.index.json"
        if idx.exists():
            self.map = json.loads(idx.read_text())["weight_map"]
        else:
            self.map = {k: f.name for f in sorted(self.dir.glob("*.safetensors")) for k in self._open(f.name)[0]}
        if not self.map:
            raise FileNotFoundError(f"no safetensors under {path}")

    _heads = None

    def _open(self, name):
        if self._heads is None:
            self._heads = {}
        if name not in self._heads:
            f = open(self.dir / name, "rb")
            size = (self.dir / name).stat().st_size
            n = struct.unpack("<Q", f.read(8))[0]
            if not 2 <= n <= min(size - 8, 100 << 20):
                raise ValueError(f"{name}: bad safetensors header length {n}")
            head = {k: v for k, v in json.loads(f.read(n)).items() if k != "__metadata__"}
            for k, v in head.items():
                a, b = v["data_offsets"]
                if not 0 <= a <= b <= size - 8 - n:
                    raise ValueError(f"{name}: {k} lies outside the file")
            self._heads[name] = (head, 8 + n, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
        return self._heads[name]

    def key(self, name):
        for k in (name, "model." + name, name.removeprefix("model.")):
            if k in self.map:
                return k
        raise KeyError(f"{name} is not in {self.dir}")

    def where(self, name):
        """(file, byte offset, bytes, dtype, shape)"""
        k = self.key(name)
        head, base, _ = self._open(self.map[k])
        t = head[k]
        a, b = t["data_offsets"]
        return str((self.dir / self.map[k]).resolve()), base + a, b - a, t["dtype"], t["shape"]

    def raw(self, name):
        k = self.key(name)
        head, base, m = self._open(self.map[k])
        t = head[k]
        a, b = t["data_offsets"]
        dt = np.dtype(self.NP[t["dtype"]])
        return np.frombuffer(m, dt, (b - a) // dt.itemsize, base + a).reshape(t["shape"])

    def f32(self, name):
        """A weight as float32, dequantized with its .scale companion if it has one."""
        w = self.raw(name)
        kind = self.where(name)[3]
        if kind == "BF16":
            return bf16_val(w)
        if kind == "F8_E4M3":
            return fp8_weight(w, self.raw(name.removesuffix(".weight") + ".scale"))
        if kind == "I8":
            return fp4_weight(w, self.raw(name.removesuffix(".weight") + ".scale"))
        return w

    def linear(self, x, name):
        """x W^T, with x through act_quant first when W is quantized."""
        w = self.f32(name)
        x = act_qdq(x) if self.where(name)[3] in ("F8_E4M3", "I8") else x
        return x.astype(F32) @ w.T
