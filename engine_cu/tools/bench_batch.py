"""Measure decode with real, distinct code and prose prefixes on a loaded model.

Run once with DS_DRAFTS=0 and once without it. Digests include every
greedy output, including warmup, so runs with the same corpus can be compared.
"""
import argparse
import ctypes as c
from hashlib import sha256
import os
from pathlib import Path
from statistics import median
from time import perf_counter

from tokenizers import Tokenizer

from verify_step import Config, I

ROOT = Path(__file__).resolve().parents[1]


def run(args):
    lib = c.CDLL(str(ROOT / "libds_engine.so"))
    lib.ds_engine_create.restype = c.c_void_p
    lib.ds_engine_last_error.restype = c.c_char_p
    tok = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))

    def corpus(*paths):
        return tok.encode("".join(p.read_text() for p in paths), add_special_tokens=False).ids

    sources = [
        corpus(args.model_dir / "inference/model.py", args.model_dir / "encoding/encoding.py"),
        corpus(ROOT.parent / "README.md", ROOT / "README.md", ROOT.parent / "kv_cache/truncate_and_swa_spec.md",
               args.model_dir / "encoding/README.md"),
    ]
    cfg = Config()
    cfg.size, cfg.model, cfg.guard = c.sizeof(cfg), os.fsencode(args.model_dir), 1
    cfg.max_seqs, cfg.chunk = max(args.batches), args.chunk
    cfg.max_seq_len = max(args.contexts) + args.steps + args.warmup + 128
    devices = list(map(int, args.gpus.split(",")))
    cfg.gpus[:len(devices)], cfg.num_gpus = devices, len(devices)
    err = c.create_string_buffer(512)
    engine = c.c_void_p(lib.ds_engine_create(c.byref(cfg), err, len(err)))
    if not engine:
        raise RuntimeError(err.value.decode())

    def check(rc):
        if rc < 0:
            raise RuntimeError(lib.ds_engine_last_error(engine).decode())
        return rc

    print("drafts:", os.getenv("DS_DRAFTS", "auto"))
    print("context batch median_prefill_ms ms/step tok/s/user tok/s/node digest")
    try:
        for length in args.contexts:
            seeds, times = [], []
            for n in sorted(set(args.batches)):
                for seq in range(len(seeds), n):
                    check(lib.ds_engine_seq_reset(engine, seq))
                    text = sources[seq % 2]
                    offset = seq * 7919 % len(text)
                    ids = [0] + (text * (2 + length // len(text)))[offset:offset + length - 1]
                    out = I()
                    start = perf_counter()
                    check(lib.ds_engine_prefill(engine, seq, (I * length)(*ids), length, c.byref(out), None))
                    times.append(1000 * (perf_counter() - start))
                    seeds.append(out.value)
                seqs = (I * n)(*range(n))
                x, y = (I * n)(*seeds), (I * n)()
                trace = []
                for i in range(args.warmup + args.steps):
                    if i == args.warmup:
                        start = perf_counter()
                    check(lib.ds_engine_decode_step(engine, n, seqs, x, y, None))
                    x, y = y, x
                    trace.append(bytes(x))
                dt = (perf_counter() - start) / args.steps
                digest = sha256(b"".join(trace)).hexdigest()[:16]
                print(length, n, f"{median(times):.2f} {1000 * dt:.3f} {1 / dt:.1f} {n / dt:.1f}", digest, flush=True)
                # Reuse exactly the original context, not generations from a smaller batch.
                for seq in range(n):
                    if check(lib.ds_engine_seq_truncate(engine, seq, length)) != length:
                        raise RuntimeError("prefix no longer resident; use an even length and a larger chunk")
    finally:
        lib.ds_engine_destroy(engine)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("/data/models/DeepSeek-V4.1-Flash-1214"))
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--contexts", type=int, nargs="+", default=[512, 8192])
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 4, 8, 16, 32, 64, 128, 256])
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=8)
    parser.add_argument("--chunk", type=int, default=3968)
    args = parser.parse_args()
    if args.steps < 1 or args.warmup < 0 or min(args.batches) < 1 or any(n < 2 or n % 2 for n in args.contexts):
        parser.error("use positive steps and batches, nonnegative warmup, and positive even contexts")
    run(args)
