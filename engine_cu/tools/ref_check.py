"""Run the checkpoint's own inference/model.py as an oracle for this engine (test only).

Its layers run unmodified, one at a time on one GPU, with inference/kernel.py's custom kernels
replaced by plain PyTorch equivalents. Compares each layer's output stream with the engine's
DS_DUMP files and prints the reference's next token.

  ref_check.py [--dump DIR] [--gpu N] [--layers A:B] ID [ID...]
"""
import argparse
import json
import math
import os
import struct
import sys
import types

import torch
from safetensors import safe_open

ap = argparse.ArgumentParser()
ap.add_argument("--model-dir", default="/data/models/DeepSeek-V4.1-Flash-1214")
ap.add_argument("--dump")
ap.add_argument("--gpu", type=int, default=7)
ap.add_argument("--layers", default="0:40")
ap.add_argument("--reseed", action="store_true",
                help="start every layer from the engine's own stream, isolating single-layer error")
ap.add_argument("--floor", action="store_true", help="also compare the reference with itself using fp64 sums in products and hc_pre")
ap.add_argument("--ops", action="store_true", help="also compare the products inside attention")
ap.add_argument("--wide-experts", action="store_true",
                help="sum expert outputs in fp32 as the engine does, instead of rounding each to bf16")
ap.add_argument("ids", type=int, nargs="+")
a = ap.parse_args()
dev = torch.device("cuda", a.gpu)

FP4 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], device=dev)


def pow2ceil(x):
    b = x.contiguous().view(torch.int32)
    return ((((b >> 23) & 255) + ((b & 0x7FFFFF) != 0).int()) << 23).view(torch.float32)


def blocks(x, n):
    return x.float().unflatten(-1, (-1, n))


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=None, inplace=False):
    b = blocks(x, block_size)
    s = pow2ceil(b.abs().amax(-1, keepdim=True).clamp_min(1e-4) * (1 / 448))
    q = (b / s).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    if inplace:
        return x.copy_((q * s).flatten(-2))
    return q.flatten(-2), s.squeeze(-1)


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    b = blocks(x, block_size)
    m = b.abs().amax(-1, keepdim=True)
    if scale_dtype == torch.float8_e4m3fn:
        s = (m.clamp_min(6 * 2**-9) / 6).to(torch.float8_e4m3fn).float()
    else:
        s = pow2ceil(m.clamp_min(6 * 2**-126) * (1 / 6))
    v = (b / s).clamp(-6, 6)
    p = v.abs()
    r = torch.where(p < 2, (p * 2).round() / 2, torch.where(p < 4, p.round(), (p / 2).round() * 2))
    assert inplace
    return x.copy_((torch.copysign(r, v) * s).flatten(-2))


ACC = torch.float32  # accumulator type; --floor reruns each layer with float64


def fp8_gemm(x, xs, w, ws, scale_dtype, block_size=128):
    dq = (blocks(x, 32) * xs.float().unsqueeze(-1)).flatten(-2)
    y = dq.to(ACC) @ w._dq.to(ACC).T
    return y.float() if a.wide_experts and w.is_w2 else y.to(torch.bfloat16)


def fp4_gemm(x, xs, w, ws, scale_dtype, act_block_size=128):
    return fp8_gemm(x, xs, w, ws, scale_dtype)


def sparse_attn(q, kv, sink, idx, scale):
    b, s, h, d = q.shape
    out = torch.empty_like(q)
    for t in range(s):
        ix = idx[0, t].long()
        v = kv[0, ix[ix >= 0]].float()
        sc = (q[0, t].to(ACC) @ v.to(ACC).T * scale).float()
        if a.ops and t == 1:
            terms = (q[0, t].float().abs() @ v.abs().T * scale).max().item()
            print(f"      token 1: largest |score| {sc.abs().max().item():.1f}, sum of |terms| {terms:.1f}, "
                  f"p of top position {[round(x, 3) for x in (sc.softmax(-1).amax(-1))[:4].tolist()]}")
        m = sc.amax(-1)
        p = (sc - m[:, None]).exp()
        out[0, t] = (p.to(torch.bfloat16).float() @ v) / (p.sum(-1) + (sink - m).exp())[:, None]
    return out


O = {}
_sparse = sparse_attn


def sparse_attn(q, kv, sink, idx, scale):
    O["kv"], O["o"], O["q"] = kv.clone(), _sparse(q, kv, sink, idx, scale), q.clone()
    O["sink"] = sink
    return O["o"].clone()


def hc_split_sinkhorn(mixes, scale, base, hc=4, iters=20, eps=1e-6):
    x = mixes * torch.cat([scale[0].repeat(hc), scale[1].repeat(hc), scale[2].repeat(hc * hc)]) + base
    pre, post = x[..., :hc].sigmoid() + eps, 2 * x[..., hc:2 * hc].sigmoid()
    c = x[..., 2 * hc:].unflatten(-1, (hc, hc)).softmax(-1) + eps
    c = c / (c.sum(-2, keepdim=True) + eps)
    for _ in range(iters - 1):
        c = c / (c.sum(-1, keepdim=True) + eps)
        c = c / (c.sum(-2, keepdim=True) + eps)
    return pre, post, c


k = types.ModuleType("kernel")
for f in (act_quant, fp4_act_quant, fp4_gemm, fp8_gemm, hc_split_sinkhorn, sparse_attn):
    setattr(k, f.__name__, f)
sys.modules["kernel"] = k
for name, attrs in {"image_processor": ("IMAGE", "IMAGE_END", "IMAGE_NEW_LINE", "IMAGE_START"), "vision": ("Aligner", "ViT")}.items():
    m = types.ModuleType(name)
    for x in attrs:
        setattr(m, x, object)
    sys.modules[name] = m
sys.path.insert(0, f"{a.model_dir}/inference")
import model as M  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

cfg = json.load(open(f"{a.model_dir}/inference/config.json"))
args = M.ModelArgs(**cfg)
args.max_batch_size, args.max_seq_len = 1, 4096
args.vision_n_layers = 0
index = json.load(open(f"{a.model_dir}/model.safetensors.index.json"))["weight_map"]
files = {}


def file(name):
    f = index[name]
    if f not in files:
        files[f] = safe_open(f"{a.model_dir}/{f}", framework="pt", device="cpu")
    return files[f]


def tensor(name):
    return file(name).get_tensor(name).to(dev)


def rows(name, ids):
    """Selected rows of a large tensor, read straight from the file."""
    path = f"{a.model_dir}/{index[name]}"
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        t = json.loads(f.read(n))[name]
        w = (t["data_offsets"][1] - t["data_offsets"][0]) // t["shape"][0]
        out = b""
        for i in ids:
            f.seek(8 + n + t["data_offsets"][0] + i * w)
            out += f.read(w)
    ty = {"BF16": torch.bfloat16, "F8_E4M3": torch.float8_e4m3fn, "F8_E8M0": torch.float8_e8m0fnu}[t["dtype"]]
    with torch.device("cpu"):
        return torch.frombuffer(bytearray(out), dtype=ty).view(len(ids), -1).to(dev)


def load(path, ty):
    with torch.device("cpu"):
        return torch.frombuffer(bytearray(open(path, "rb").read()), dtype=ty).to(dev)


def deq(base):
    w, s = tensor(base + ".weight"), tensor(base + ".scale").float()
    if w.dtype == torch.int8:
        u = w.view(torch.uint8)
        w = FP4[torch.stack([u & 15, u >> 4], -1).flatten(1).long()]
        return w * s.repeat_interleave(32, 1)
    return w.float() * s.repeat_interleave(32, 0).repeat_interleave(32, 1)


class Tok:  # what engram.py needs from a transformers tokenizer
    backend_tokenizer = Tokenizer.from_file(f"{a.model_dir}/tokenizer.json")

    def __len__(self):
        return self.backend_tokenizer.get_vocab_size(with_added_tokens=True)


class W:  # stands in for a quantised weight: the dtype picks the kernel, _dq is its exact value
    def __init__(self, base):
        self._dq = deq(base)
        self.dtype = torch.float4_e2m1fn_x2 if ".experts." in base else torch.float8_e4m3fn
        self.scale = None
        self.is_w2 = base.endswith(".w2")


def patch(mod, prefix):
    for n, c in mod.named_children():
        p = f"{prefix}.{n}"
        if isinstance(c, M.ParallelEngramEmbedding):
            wn, sn = f"{p}.weight", f"{p}.scale"

            def look(ix, wn=wn, sn=sn):
                ids = ix.flatten().tolist()
                v = rows(wn, ids).float().unflatten(-1, (-1, 32)) * rows(sn, ids).float().unsqueeze(-1)
                return v.view(*ix.shape, -1).to(torch.bfloat16)
            c.forward = look
        elif isinstance(c, M.Linear) and p + ".scale" in index:
            if ".experts." in p:
                c.forward = lambda x, p=p: M.linear(x, W(p))
            elif p.endswith("wo_a"):
                c.weight = torch.nn.Parameter(deq(p).to(torch.bfloat16), requires_grad=False)
            else:
                w = W(p)
                c.forward = lambda x, w=w: M.linear(x, w)
        else:
            for pn, q in list(c.named_parameters(recurse=False)):
                setattr(c, pn, torch.nn.Parameter(tensor(f"{p}.{pn}").to(q.dtype), requires_grad=False))
            for bn, b in list(c.named_buffers(recurse=False)):
                if b is not None and bn != "freqs_cis":
                    setattr(c, bn, torch.zeros(b.shape, dtype=b.dtype, device=dev))
            patch(c, p)
    return mod


torch.set_default_dtype(torch.bfloat16)
M.default_dtype = torch.float8_e4m3fn
lb, le = map(int, a.layers.split(":"))
with torch.inference_mode():
    layout = M.EngramLayout.from_args(args)
    hasher = M.NgramHashState(args, layout, Tok()).to(dev)
    ids = torch.tensor([a.ids], device=dev)
    torch.set_default_device(dev)
    hashes = hasher(ids, 0)
    h = rows("embed.weight", a.ids).unsqueeze(0)
    h = h.unsqueeze(2).repeat(1, 1, 4, 1)
    pre = M.make_identity_pre_mix(h, 4)
    for l in range(lb, le):
        torch.set_default_device("meta")
        M.precompute_freqs_cis.cache_clear()
        with torch.device("meta"):
            block = M.Block(l, args, layout)
        torch.set_default_device(dev)
        for pn, q in list(block.named_parameters(recurse=False)):
            setattr(block, pn, torch.nn.Parameter(tensor(f"layers.{l}.{pn}").to(q.dtype), requires_grad=False))
        patch(block, f"layers.{l}")
        for pn, q in list(block.attn.named_parameters(recurse=False)):
            setattr(block.attn, pn, torch.nn.Parameter(tensor(f"layers.{l}.attn.{pn}").to(q.dtype), requires_grad=False))
        r = args.compress_ratios[l]
        M.precompute_freqs_cis.cache_clear()
        block.attn.freqs_cis = M.precompute_freqs_cis(
            args.rope_head_dim, args.max_seq_len, args.original_seq_len if r else 0,
            args.compress_rope_theta if r else args.rope_theta, args.rope_factor, args.beta_fast, args.beta_slow).to(dev)
        M.get_window_topk_idxs.cache_clear()
        if block.engram is not None:
            h = block.engram(h, hashes[:, :, block.engram.layer_hash_index, :])
        floor = ""
        if a.floor:
            keep = vars(M.shared_attn).copy()
            ACC = torch.float64
            block.hc_pre = lambda x, w: (w.double().unsqueeze(-1) * x.double()).sum(2).float().to(x.dtype)
            f64 = {}
            attn = block.attn.forward
            block.attn.forward = lambda *x: f64.setdefault("attn", attn(*x))
            h64, _ = block(h, 0, pre, None)
            del block.attn.forward
            del block.hc_pre
            ACC = torch.float32
            vars(M.shared_attn).update(keep)
        parts = {}

        def grab(mod, key):
            f = mod.forward
            mod.forward = lambda *x: parts.setdefault(key, f(*x))
        grab(block.attn, "attn")
        grab(block.ffn, "moe")
        if block.engram is not None:
            parts["engram"] = h
        if a.ops:
            for sub in ("wq_a", "wkv", "wq_b"):
                grab(getattr(block.attn, sub), sub)
            grab(block.attn_norm, "x")
            wo_b = block.attn.wo_b.forward
            block.attn.wo_b.forward = lambda x: parts.setdefault("o1", x.clone()) is None or wo_b(x)
        routed = []
        gate_fwd = block.ffn.gate.forward
        block.ffn.gate.forward = lambda x, m: routed.append(gate_fwd(x, m)) or routed[-1]
        h, pre = block(h, 0, pre, None)
        if a.floor:
            d = (h64.float() - h.float()).flatten(2).norm(dim=-1) / h.float().flatten(2).norm(dim=-1)
            floor = " | reference f64 vs f32: " + " ".join(f"{e:.4f}" for e in d[0].tolist()[:12])
        line = f"L{l:02d} rms={h.float().square().mean().sqrt():.6f}{floor}"
        path = f"{a.dump}/h{l}.bin" if a.dump else ""
        if path and os.path.exists(path):
            mine = load(path, torch.bfloat16).view_as(h).float()
            ref = h.float()
            err = (mine - ref).flatten(2).norm(dim=-1) / ref.flatten(2).norm(dim=-1)
            line += " rel_err per token: " + " ".join(f"{e:.4f}" for e in err[0].tolist()[:12])
            if len(a.ids) > 12:
                e = err[0].sort().values
                line = f"L{l:02d} rel_err median {e[len(e) // 2]:.4f} p90 {e[len(e) * 9 // 10]:.4f} max {e[-1]:.4f}"
            es = load(f"{a.dump}/e{l}.bin", torch.int32).view(-1, 6).tolist()
            flips = [6 - len(set(x) & set(y)) for x, y in zip(es, routed[0][1].tolist())]
            line += f" | experts differing: {flips if len(flips) <= 12 else sum(flips)}"
            for key, ref in parts.items():
                got = load(f"{a.dump}/{key}{l}.bin", torch.bfloat16).view(1, len(a.ids), -1).float()
                ref = ref.view(1, len(a.ids), -1)[..., :got.size(-1)]  # rank 0's slice
                got, ref = got.unsqueeze(2), ref.unsqueeze(2)
                line += f" [{(got != ref.float()).sum().item()} of {got.numel()} differ]"
                if a.floor and key in f64:
                    r64 = f64[key].view(1, len(a.ids), -1).float().unsqueeze(2)
                    line += f" [reference f64 vs f32: {(r64 != ref.float()).sum().item()}; engine vs f64: {(got != r64).sum().item()}]"
                d = (got - ref.float()).flatten(2).norm(dim=-1) / ref.float().flatten(2).norm(dim=-1)
                line += f"\n      {key:6s} " + " ".join(f"{e:.4f}" for e in d[0].tolist()[:12])
            if a.ops:
                n, gl = len(a.ids), os.path.getsize(f"{a.dump}/ao{l}.bin") // (len(a.ids) * 4096)
                win = load(f"{a.dump}/win{l}.bin", torch.bfloat16).view(n, 512)
                line += f"\n      window kv differing: {(win != O['kv'][0, :n]).sum().item()}"
                if os.path.exists(f"{a.dump}/comp{l}.bin"):
                    c = load(f"{a.dump}/comp{l}.bin", torch.bfloat16).view(-1, 512).float()
                    r = O["kv"][0, n:].float()
                    line += f"\n      compressed kv differing per group {(c != r).sum(1).tolist()}, rel_err {[round(x, 4) for x in ((c - r).norm(dim=1) / r.norm(dim=1)).tolist()]}"
                    g16 = (c != r).view(len(c), 32, 16)
                    line += f"\n      groups of 16 touched (first latent): {g16[0].any(-1).nonzero().flatten().tolist()}"
                    i = int(g16[0].any(-1).float().argmax())
                    line += f"\n        engine {c[0, i * 16:i * 16 + 16].tolist()}\n        ref    {r[0, i * 16:i * 16 + 16].tolist()}"
                ref = O["o"].clone()
                M.apply_rotary_emb(ref[..., -64:], block.attn.freqs_cis[:n], True)
                ref = ref.view(1, n, 8, -1)
                act_quant(ref, 32, "ue8m0", None, True)
                v = load(f"{a.dump}/ao{l}.bin", torch.float8_e4m3fn).float().view(gl, n, 128, 4, 2, 4)
                v = v.permute(0, 1, 2, 4, 3, 5).reshape(gl, n, 128, 32)
                e = load(f"{a.dump}/sao{l}.bin", torch.uint8).float().view(gl, n, 128, 1)
                got = (v * torch.exp2(e - 127)).view(gl, n, 8, 512).transpose(0, 1)
                bad = (got != ref[0, :, :gl].float().view(n, gl, 8, 512))
                line += f"\n      quantised o differing per token {bad.sum((1, 2, 3)).tolist()} of {got[0].numel()}"
                line += f"\n      by head (token 5): {bad[5].sum(-1).flatten().tolist()}"
                line += f"\n      by dim block (token 5): {bad[5].flatten(0, 1).view(-1, 16, 32).sum((0, 2)).tolist()}"
                r = ref[0, 5, :gl].float().view(-1, 512)
                line += f"\n      ratio engine/ref per head: {[round(x, 4) for x in ((got[5].reshape(-1, 512) * r).sum(-1) / (r * r).sum(-1)).tolist()]}"
                line += f"\n      sink: {[round(x, 3) for x in O['sink'][:gl * 8].tolist()]}"
            if a.reseed:
                h = mine.to(h.dtype)
                pre = load(f"{a.dump}/p{l}.bin", torch.float32).view(1, -1, 24)[..., :4]
        print(line, flush=True)
    x = block.hc_pre(h, pre)
    norm = M.RMSNorm(args.dim, args.norm_eps)
    norm.weight = torch.nn.Parameter(tensor("norm.weight"), requires_grad=False)
    logits = norm(x)[0].float() @ tensor("head.weight").float().T
    top = logits.topk(5)
    for t in range(max(0, len(a.ids) - 12), len(a.ids)):
        print("pos", t, "top5", [(i, repr(Tok.backend_tokenizer.decode([i])), round(v, 3)) for i, v in zip(top.indices[t].tolist(), top.values[t].tolist())])
