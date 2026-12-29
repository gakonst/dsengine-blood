"""Fixed independent prefixes, one-token reference and ragged DSpark throughput.

Run --reference FILE first, then --compare FILE on the same GPU set.
--sweep with DS_DRAFTS=5 caps the returned width to test each proposal count.
"""
import argparse
import ctypes as c
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

from tokenizers import Tokenizer

from verify_step import Config, I, NO_DRAFT

ROOT = Path(__file__).resolve().parents[1]


def main(a):
    lib = c.CDLL(str(ROOT / a.library))
    lib.ds_engine_create.restype = c.c_void_p
    lib.ds_engine_last_error.restype = c.c_char_p
    tokenizer = Tokenizer.from_file(str(a.model_dir / "tokenizer.json"))

    def corpus(*paths):
        return tokenizer.encode("".join(p.read_text() for p in paths), add_special_tokens=False).ids

    code = corpus(a.model_dir / "inference/model.py", a.model_dir / "encoding/encoding.py")
    prose = corpus(ROOT.parent / "README.md", ROOT / "README.md",
                   ROOT.parent / "kv_cache/truncate_and_swa_spec.md", a.model_dir / "encoding/README.md")
    cfg = Config()
    cfg.size, cfg.model, cfg.guard = c.sizeof(cfg), os.fsencode(a.model_dir), 1
    cfg.max_seqs, cfg.chunk = max(a.batches), a.chunk
    cfg.max_seq_len = max(a.contexts) + 6 * (a.steps + a.warmup) + 128
    cfg.flags = NO_DRAFT if a.reference else 0
    devices = list(map(int, a.gpus.split(",")))
    cfg.gpus[:len(devices)], cfg.num_gpus = devices, len(devices)
    err = c.create_string_buffer(512)
    engine = c.c_void_p(lib.ds_engine_create(c.byref(cfg), err, len(err)))
    if not engine:
        raise RuntimeError(err.value.decode())

    def ok(rc):
        if rc < 0:
            raise RuntimeError(lib.ds_engine_last_error(engine).decode())
        return rc

    records = json.loads(a.compare.read_text()) if a.compare else {}
    checked = mismatches = 0
    print("kind ctx n stride ms/call committed/user/call tok/s/user tok/s/node checked mismatches", flush=True)
    try:
        for length in a.contexts:
            seeds = [None] * cfg.max_seqs
            for kind in a.kinds:
                times = []
                for n in sorted(set(a.batches)):
                    pending, prompts = [], []
                    for seq in range(n):
                        text = prose if kind == "mixed" and seq % 2 else code
                        if seeds[seq] and seeds[seq][0] is text:
                            continue
                        ok(lib.ds_engine_seq_reset(engine, seq))
                        offset = seq * 7919 % len(text)
                        ids = [0] + (text * (2 + length // len(text)))[offset:offset + length - 1]
                        pending.append(seq)
                        prompts.append((I * length)(*ids))
                        seeds[seq] = (text, None)
                    m = len(pending)
                    if m and a.batch_prefill:
                        ptrs = (c.POINTER(I) * m)(*prompts)
                        y = (I * m)()
                        start = perf_counter()
                        ok(lib.ds_engine_prefill_batch(engine, m, (I * m)(*pending), ptrs,
                                                       (I * m)(*([length] * m)), y, None))
                        elapsed = perf_counter() - start
                        print("batch prefill", kind, length, m, "ms", round(elapsed * 1000, 2),
                              "tok/s", round(length * m / elapsed), flush=True)
                        for seq, token in zip(pending, y):
                            seeds[seq] = (seeds[seq][0], token)
                    else:
                        for seq, tokens in zip(pending, prompts):
                            y = I()
                            start = perf_counter()
                            ok(lib.ds_engine_prefill(engine, seq, tokens, length, c.byref(y), None))
                            times.append(1000 * (perf_counter() - start))
                            seeds[seq] = (seeds[seq][0], y.value)
                    for stride in (range(2, 7) if a.sweep else [1 if a.reference else 6]):
                        seqs = (I * n)(*range(n))
                        x = (I * n)(*(v[1] for v in seeds[:n]))
                        out, counts = (I * (n * stride))(), (I * n)(*([1] * n))
                        trace = [[] for _ in range(n)]
                        generated = 0
                        for tick in range(a.warmup + a.steps):
                            if tick == a.warmup:
                                start = perf_counter()
                            if a.reference:
                                ok(lib.ds_engine_decode_step(engine, n, seqs, x, out, None))
                            else:
                                ok(lib.ds_engine_decode_step_multi(engine, n, seqs, x, stride, out, counts))
                            for i, k in enumerate(counts):
                                assert 1 <= k <= stride, (i, k)
                                trace[i].extend(out[i * stride:i * stride + k])
                                x[i] = trace[i][-1]
                                if tick >= a.warmup:
                                    generated += k
                        dt = perf_counter() - start
                        key = f"{kind}/{length}/{n}"
                        same = errors = 0
                        if a.reference:
                            records[key] = trace
                            a.reference.write_text(json.dumps(records))
                        elif a.compare:
                            assert len(records[key]) == n
                            for i, row in enumerate(trace):
                                ref = records[key][i]
                                for j, (got, want) in enumerate(zip(row, ref)):
                                    if got != want and not errors:
                                        print("first difference", key, i, j, got, want)
                                    errors += got != want
                                    same += 1
                            checked += same
                            mismatches += errors
                        print(kind, length, n, stride, f"{dt*1000/a.steps:.3f} {generated/n/a.steps:.3f}",
                              f"{generated/n/dt:.2f} {generated/dt:.1f}", same, errors, flush=True)
                        for seq, row in enumerate(trace):
                            assert ok(lib.ds_engine_seq_len(engine, seq)) == length + len(row)
                            assert ok(lib.ds_engine_seq_truncate(engine, seq, length)) == length
                if times:
                    print("prefill median ms", kind, length, f"{median(times):.2f}", flush=True)
    finally:
        lib.ds_engine_destroy(engine)
    print("compared", checked, "mismatches", mismatches)
    assert not mismatches


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, default=Path("/data/models/DeepSeek-V4.1-Flash-1214"))
    p.add_argument("--library", default="libds_engine.so")
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--contexts", type=int, nargs="+", default=[512, 8192])
    p.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8, 16, 32, 64, 128, 256])
    p.add_argument("--kinds", nargs="+", choices=["mixed", "code"], default=["mixed", "code"])
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--warmup", type=int, default=6)
    p.add_argument("--chunk", type=int, default=3968)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--reference", type=Path)
    mode.add_argument("--compare", type=Path)
    p.add_argument("--batch-prefill", action="store_true")
    p.add_argument("--sweep", action="store_true")
    args = p.parse_args()
    if args.sweep and (args.reference or os.environ.get("DS_DRAFTS") != "5"):
        p.error("--sweep requires DS_DRAFTS=5 and multi mode")
    if args.steps < 1 or args.warmup < 0 or min(args.batches) < 1 or any(n < 2 or n % 2 for n in args.contexts):
        p.error("use positive steps and batches, nonnegative warmup, and positive even contexts")
    main(args)
