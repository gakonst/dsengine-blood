"""Full-logit parity and failure atomicity for the multi-request prefill ABI."""
import argparse
import ctypes as c
import os
from pathlib import Path
from time import perf_counter

from tokenizers import Tokenizer

from verify_step import Config, I

ROOT = Path(__file__).resolve().parents[1]


class Stats(c.Structure):
    _fields_ = [(key, c.c_double) for key in ("load", "prefill", "decode")] + [
        (key, c.c_uint64) for key in ("prefill_tokens", "decode_tokens", "weights")]


def main(args):
    lib = c.CDLL(str(ROOT / "libds_engine.so"))
    lib.ds_engine_create.restype = c.c_void_p
    lib.ds_engine_last_error.restype = c.c_char_p
    tok = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    corpus = tok.encode((args.model_dir / "inference/model.py").read_text(), add_special_tokens=False).ids
    cfg = Config()
    cfg.size, cfg.model, cfg.guard = c.sizeof(cfg), os.fsencode(args.model_dir), 1
    cfg.num_gpus, cfg.gpus[:] = args.gpus, range(8)
    cfg.max_seqs, cfg.chunk, cfg.max_seq_len = 128, args.chunk, 8225
    err = c.create_string_buffer(512)
    engine = c.c_void_p(lib.ds_engine_create(c.byref(cfg), err, len(err)))
    if not engine:
        raise RuntimeError(err.value.decode())
    vocab = lib.ds_engine_vocab_size(engine)

    def ok(rc):
        if rc < 0:
            raise RuntimeError(lib.ds_engine_last_error(engine).decode())
        return rc

    def stats():
        s = Stats()
        lib.ds_engine_get_stats(engine, c.byref(s))
        return s

    def run(lengths):
        n = len(lengths)
        seq = (I * n)(*((i * 13 + 7) % 128 for i in range(n)))
        lens = (I * n)(*lengths)
        prompts = []
        for i, length in enumerate(lengths):
            start = i * 7919 % len(corpus)
            ids = [0] + (corpus * (2 + length // len(corpus)))[start:start + length - 1]
            prompts.append((I * length)(*ids))
        ptrs = (c.POINTER(I) * n)(*prompts)
        want = (I * n)()
        ref = (c.c_float * (vocab * n))()
        for s in seq:
            ok(lib.ds_engine_seq_reset(engine, s))
        t = perf_counter()
        for i, s in enumerate(seq):
            ok(lib.ds_engine_prefill(engine, s, ptrs[i], lens[i], c.byref(want, 4 * i), c.byref(ref, 4 * vocab * i)))
        serial = perf_counter() - t
        for s in seq:
            ok(lib.ds_engine_seq_reset(engine, s))
        got = (I * n)()
        logits = type(ref)()
        before = stats()
        t = perf_counter()
        ok(lib.ds_engine_prefill_batch(engine, n, seq, ptrs, lens, got, logits))
        batch = perf_counter() - t
        after = stats()
        assert after.prefill_tokens - before.prefill_tokens == sum(lens) and after.prefill > before.prefill
        assert all(lib.ds_engine_seq_len(engine, s) == lens[i] for i, s in enumerate(seq))
        print(n, sum(lens), "serial_ms", round(serial * 1000, 2), "batch_ms", round(batch * 1000, 2),
              "greedy_errors", sum(x != y for x, y in zip(want, got)), "exact_logits", bytes(ref) == bytes(logits))
        assert list(want) == list(got) and bytes(ref) == bytes(logits)
        if lengths == [8192] * 8:
            # Cross a ring wrap, restore the 4096 checkpoint on every
            # owner and replay the original second half in caller order.
            ok(lib.ds_engine_prefill_batch(engine, n, seq, ptrs, (I * n)(*([33] * n)), None, None))
            assert all(lib.ds_engine_seq_truncate(engine, s, 4096) == 4096 for s in seq)
            suffix = (c.POINTER(I) * n)(*(c.cast(c.byref(row, 4096 * 4), c.POINTER(I)) for row in prompts))
            ok(lib.ds_engine_prefill_batch(engine, n, seq, suffix, (I * n)(*([4096] * n)), got, logits))
            assert list(want) == list(got) and bytes(ref) == bytes(logits)
            print("all-rank checkpoint replay: exact logits")
        for s in seq:
            ok(lib.ds_engine_seq_reset(engine, s))
        for _ in range(3):
            t = perf_counter()
            ok(lib.ds_engine_prefill_batch(engine, n, seq, ptrs, lens, got, None))
            elapsed = perf_counter() - t
            print(n, sum(lens), "warm_ms", round(elapsed * 1000, 2), "tok/s", round(sum(lens) / elapsed))
            assert list(want) == list(got)
            for s in seq:
                ok(lib.ds_engine_seq_reset(engine, s))

    try:
        print("load_s", stats().load, "weights_GB/rank", stats().weights / cfg.num_gpus / 1000000000)
        run([8192] * 8)
        run([32] * 128)
        run([3, 64, 19, 128, 33, 8, 15, 43, 12, 77, 5])
        ids = (I * 2)(0, 42)
        ptrs = (c.POINTER(I) * 2)(ids, ids)
        for seq, lens, bad, rc in [([0, 0], [2, 2], 42, -1), ([0, 1], [1, 0], 42, -1),
                                   ([0, 1], [1, 2], vocab, -1), ([0, 1], [2, 8226], 42, -2)]:
            ids[1] = bad
            assert lib.ds_engine_prefill_batch(engine, 2, (I * 2)(*seq), ptrs, (I * 2)(*lens), None, None) == rc
            assert not any(lib.ds_engine_seq_len(engine, s) for s in seq)
        for _ in range(2):
            ok(lib.ds_engine_prefill_batch(engine, 2, (I * 2)(0, 1), ptrs, (I * 2)(1, 2), None, None))
        assert [lib.ds_engine_seq_len(engine, s) for s in range(2)] == [2, 4]
        print("atomic errors and optional outputs OK")
    finally:
        lib.ds_engine_destroy(engine)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("/data/models/DeepSeek-V4.1-Flash-1214"))
    parser.add_argument("--chunk", type=int, default=4096)
    parser.add_argument("--gpus", type=int, default=8)
    main(parser.parse_args())
