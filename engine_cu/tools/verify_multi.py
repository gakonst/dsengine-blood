"""Real-weight multi-token contract, independent rollback, and long-context checks."""
import argparse
import ctypes as c
import math
import os
from pathlib import Path
import random
from statistics import median
from time import perf_counter

from tokenizers import Tokenizer

from verify_step import Config, I, NO_DRAFT, PROMPTS


def verify(a):
    root = Path(__file__).resolve().parents[1]
    lib = c.CDLL(str(root / a.library))
    lib.ds_engine_create.restype = c.c_void_p
    lib.ds_engine_last_error.restype = c.c_char_p
    t = Tokenizer.from_file(str(a.model_dir / "tokenizer.json"))

    def encode(text):
        return t.encode(text, add_special_tokens=False).ids

    def chat(text):
        return [0, t.token_to_id("<｜User｜>"), *encode(text), t.token_to_id("<｜Assistant｜>"), t.token_to_id("</think>")]

    cfg = Config()
    cfg.size, cfg.model, cfg.guard = c.sizeof(cfg), os.fsencode(a.model_dir), 1
    cfg.max_seqs, cfg.max_seq_len, cfg.chunk = 27, 32777, a.chunk
    cfg.flags = NO_DRAFT if a.no_draft else 0
    devices = list(map(int, a.gpus.split(",")))
    cfg.gpus[:len(devices)], cfg.num_gpus = devices, len(devices)
    err = c.create_string_buffer(512)
    engine = c.c_void_p(lib.ds_engine_create(c.byref(cfg), err, len(err)))
    if not engine:
        raise RuntimeError(err.value.decode())
    vocab = lib.ds_engine_vocab_size(engine)

    def ok(rc):
        if rc < 0:
            raise RuntimeError(lib.ds_engine_last_error(engine).decode())
        return rc

    def reset(i):
        ok(lib.ds_engine_seq_reset(engine, i))

    def length(i):
        return ok(lib.ds_engine_seq_len(engine, i))

    def prefill(i, ids, logits=None):
        reset(i)
        y = I()
        ok(lib.ds_engine_prefill(engine, i, (I * len(ids))(*ids), len(ids), c.byref(y), logits))
        return y.value

    def step(seqs, x, logits=None):
        n = len(seqs)
        y = (I * n)()
        ok(lib.ds_engine_decode_step(engine, n, (I * n)(*seqs), (I * n)(*x), y, logits))
        return list(y)

    def multi(seqs, x, stride=6, expect=0):
        n = len(seqs)
        before = [length(i) for i in seqs]
        out = (I * (n * stride + 1))()
        out[-1] = -99
        counts = (I * (n + 1))()
        counts[-1] = -99
        rc = lib.ds_engine_decode_step_multi(engine, n, (I * n)(*seqs), (I * n)(*x), stride, out, counts)
        if not expect:
            ok(rc)
        assert rc == expect, (rc, expect)
        assert out[-1] == counts[-1] == -99
        if expect:
            assert before == [length(i) for i in seqs]
            return []
        for i, seq in enumerate(seqs):
            assert 1 <= counts[i] <= stride
            assert length(seq) == before[i] + counts[i] <= cfg.max_seq_len
            if a.no_draft:
                assert counts[i] == 1
        return [out[i * stride:i * stride + counts[i]] for i in range(n)]

    def answer(ids, limit):
        result = [prefill(0, ids)]
        while len(result) < limit and result[-1] != 1:
            row = multi([0], [result[-1]], min(6, limit - len(result)))[0]
            result.extend(row[:row.index(1) + 1] if 1 in row else row)
        return t.decode(result)

    text = []
    for file in ("encoding/encoding.py", "inference/model.py", "inference/kernel.py"):
        text.extend(encode((a.model_dir / file).read_text()))
    while len(text) < 33000:
        text *= 2

    try:
        multi([0, 0], [1, 2], expect=-1)
        multi([0], [vocab], expect=-1)
        multi([0], [1], stride=0, expect=-1)
        for ids, words in (([0] + encode("The capital of France is"), ("Paris",)),
                           ([0] + encode("17 * 23 ="), ("391",)), (chat("Hi"), ("Hello", "Hi", "Hey"))):
            result = answer(ids, 25)
            print("completion", repr(result[:100]))
            assert any(word in result for word in words), result

        times = []
        for _ in range(5):
            start = perf_counter()
            prefill(0, [0] + text[:8191])
            times.append(1000 * (perf_counter() - start))
        print("8192 prefill ms", times, "warm median", median(times[1:]))
        fact = encode("\n# The secret launch code is 7421-ZEBRA.\n")
        ask = encode("\n# Question: what is the secret launch code?\n# Answer: The secret launch code is")
        for n in (8192, 32768):
            ids = [0] + text[:3000] + fact + text[3000:n - len(fact) - len(ask) - 1] + ask
            result = answer(ids, 10)
            print("needle", len(ids), repr(result))
            assert "7421-ZEBRA" in result
        reset(1)
        if length(0) < cfg.max_seq_len:  # early EOS
            prefill(0, text[:cfg.max_seq_len])
        assert length(0) == cfg.max_seq_len
        multi([1, 0], [12, 13], expect=-2)
        ok(lib.ds_engine_seq_truncate(engine, 0, 32776))
        assert len(multi([0, 1], [42, 13], 8)[0]) == 1
        multi([0], [42], expect=-2)
        print("capacity and argument errors OK")

        tip = prefill(0, chat(PROMPTS["code"]))
        generated = 0
        for tick in range(72):
            if tick == 8:
                start = perf_counter()
            row = multi([0], [tip])[0]
            tip = row[-1]
            if tick >= 8:
                generated += len(row)
        print("solo code chat", generated, "tokens", generated / (perf_counter() - start), "tok/s")

        diffs = []
        for ids in ([0] + encode("The quick brown fox jumps over the lazy dog, and then it"),
                    [0] + text[:1500], [0] + text[:20000]):
            ref = (c.c_float * vocab)()
            top = prefill(0, ids, ref)
            for n in (1, 2):
                out = (c.c_float * (n * vocab))()
                for i in range(n):
                    prefill(i, ids[:-8])
                for token in ids[-8:]:
                    got = step(list(range(n)), [token] * n, out)
                delta = math.sqrt(sum((x-y)**2 for x, y in zip(ref, out[-vocab:])) / sum(x*x for x in ref))
                print("logit", len(ids), n, top, got[-1], delta)
                diffs.append(delta)
        print("max relative logit difference", max(diffs))

        # Run two sets of independent slots. The control always uses the
        # one-token ABI with logits (never drafts). Use dummy slots when
        # some rows finish early to keep the target kernel family unchanged.
        rng = random.Random(137)
        checked = 0
        for n in (1, 8, 9):
            x = []
            for i in range(n):
                ids = [0] + text[i*419:i*419 + 501 + i*4]
                x.append(prefill(i, ids))
                assert prefill(i+n, ids) == x[-1]
                reset(i+2*n)
            logits = (c.c_float * (n * vocab))()
            seqs = list(range(n))
            for tick in range(a.rounds):
                rng.shuffle(seqs)
                j = seqs[0]
                if tick % 5 == 3:
                    cut = max(0, length(j) - rng.randrange(1, 13))
                    kept = ok(lib.ds_engine_seq_truncate(engine, j, cut))
                    assert ok(lib.ds_engine_seq_truncate(engine, j+n, cut)) == kept
                    x[j] = rng.randrange(100, vocab)
                if tick % 7 == 4:
                    ids = chat(rng.choice(list(PROMPTS.values())))
                    x[j] = prefill(j, ids)
                    assert prefill(j+n, ids) == x[j]
                if tick % 3 == 2:
                    x[seqs[-1]] = rng.randrange(100, vocab)
                rows = multi(seqs, [x[i] for i in seqs], rng.choice([1, 2, 4, 6, 8]))
                for k in range(max(map(len, rows))):
                    control = [i + (n if k < len(row) else 2*n) for i, row in zip(seqs, rows)]
                    y = step(control, [x[i] for i in seqs], logits)
                    for i, row, v in zip(seqs, rows, y):
                        if k < len(row):
                            assert row[k] == v, (n, tick, i, k, row[k], v)
                            checked += 1
                            x[i] = v
                assert all(length(i) == length(i+n) for i in seqs)
            print("fuzz OK", n, a.rounds, checked)
        assert max(diffs) <= 0.12
    finally:
        lib.ds_engine_destroy(engine)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", type=Path, default=Path("/data/models/DeepSeek-V4.1-Flash-1214"))
    p.add_argument("--library", default="libds_engine.so")
    p.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    p.add_argument("--chunk", type=int, default=8192)
    p.add_argument("--rounds", type=int, default=32)
    p.add_argument("--no-draft", action="store_true")
    verify(p.parse_args())
