"""Check greedy speculation, rollback, and resident decode on real weights.

  python tools/verify_step.py --gpus 0,1,2,3,4,5,6,7 --bench --long --max-seq-len 131072 --chunk 8192

Runs the same workload twice, first with DS_ENGINE_NO_DRAFT, then with
the configured draft policy. Set DS_DRAFTS to exercise a specific width.
"""
import argparse
import ctypes as c
import os
from pathlib import Path
from time import perf_counter

from tokenizers import Tokenizer

I = c.c_int32
NO_DRAFT = 1
PROMPTS = {
    "essay": "Write a detailed 1,000-word essay on the origins of the scientific revolution, with specific examples.",
    "code": "Write a complete Python implementation of a red-black tree with insertion, deletion, and invariant checks. Include tests.",
}


class Config(c.Structure):
    _fields_ = [
        ("size", c.c_uint32), ("flags", c.c_uint32), ("model", c.c_char_p), ("token_map", c.c_char_p),
        ("gpus", I * 8), ("num_gpus", I), ("max_seqs", I), ("max_seq_len", I), ("chunk", I),
        ("begin", I), ("end", I), ("no_engram", I), ("guard", I),
    ]


def check(args):
    lib = c.CDLL(str(Path(__file__).resolve().parents[1] / "libds_engine.so"))
    lib.ds_engine_create.restype = c.c_void_p
    lib.ds_engine_last_error.restype = c.c_char_p
    tok = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    sp = tok.token_to_id

    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    def chat(text):
        return [0, sp("<｜User｜>"), *encode(text), sp("<｜Assistant｜>"), sp("</think>")]

    cfg = Config()
    cfg.size, cfg.model, cfg.guard = c.sizeof(cfg), os.fsencode(args.model_dir), 1
    cfg.max_seqs, cfg.max_seq_len, cfg.chunk = 64 if args.wide else 32, args.max_seq_len, args.chunk
    if args.long and cfg.max_seq_len < 32778:
        raise ValueError("--long requires --max-seq-len >= 32778")
    if os.getenv("DS_DRAFTS") == "0":
        raise ValueError("unset DS_DRAFTS to compare speculation against the disabled flag")
    dev = list(map(int, args.gpus.split(",")))
    cfg.gpus[:len(dev)], cfg.num_gpus = dev, len(dev)
    err = c.create_string_buffer(512)

    def ok(rc):
        if rc < 0:
            raise RuntimeError(lib.ds_engine_last_error(engine).decode())
        return rc

    def prefill(seq, ids):
        ok(lib.ds_engine_seq_reset(engine, seq))
        out = I()
        ok(lib.ds_engine_prefill(engine, seq, (I * len(ids))(*ids), len(ids), c.byref(out), None))
        return out.value

    def step(seqs, ids, logits=None):
        n = len(ids)
        out = (I * n)()
        ok(lib.ds_engine_decode_step(engine, n, (I * n)(*seqs), (I * n)(*ids), out, logits))
        return list(out)

    text = []
    if args.long or args.bench:
        for file in ("encoding/encoding.py", "inference/model.py", "inference/kernel.py"):
            text.extend(encode((args.model_dir / file).read_text()))
        if not text:
            raise ValueError("empty model reference text")
        while len(text) < 32768:
            text *= 2

    def run():
        records = {}
        if args.long:
            for ids, expect in (([0] + encode("The capital of France is"), ("Paris",)),
                                ([0] + encode("17 * 23 ="), ("391",)),
                                (chat("Hi"), ("Hello", "Hi", "Hey"))):
                answer = [prefill(0, ids)]
                for _ in range(24):
                    answer.extend(step([0], answer[-1:]))
                    if answer[-1] == 1:
                        break
                result = tok.decode(answer)
                assert any(word in result for word in expect), result
                print("completion:", repr(result[:80]))
            for _ in range(4):
                start = perf_counter()
                prefill(0, [0] + text[:8191])
                print(f"8K prefill: {1000 * (perf_counter() - start):.2f} ms")
            fact = encode("\n# The secret launch code is 7421-ZEBRA.\n")
            ask = encode("\n# Question: what is the secret launch code?\n# Answer: The secret launch code is")
            for n in (8192, 32768):
                ids = [0] + text[:3000] + fact + text[3000:n - len(fact) - len(ask) - 1] + ask
                answer = [prefill(0, ids)]
                for _ in range(9):
                    answer.extend(step([0], answer[-1:]))
                result = tok.decode(answer)
                assert "7421-ZEBRA" in result, result
                print(f"ok needle at {len(ids)}")

        for name, prompt in PROMPTS.items():
            ids = chat(prompt)
            answer = [prefill(0, ids)]
            start = perf_counter()
            for _ in range(255):
                answer.extend(step([0], answer[-1:]))
            print(f"{name}: {255 / (perf_counter() - start):.2f} tok/s", flush=True)
            records[name] = answer
            assert ok(lib.ds_engine_seq_len(engine, 0)) == len(ids) + 255

        # Alternate sequence order, reject a prediction by substituting an
        # input, then cut one stream while retaining the other's state.
        x = [prefill(i, chat(p)) for i, p in enumerate(PROMPTS.values())]
        trace = []
        for i in range(48):
            if i in (7, 14):
                x[i % 2] = 42
            if i == 21:
                n = ok(lib.ds_engine_seq_len(engine, 0))
                trace.append(ok(lib.ds_engine_seq_truncate(engine, 0, n - 5)))
                x[0] = 93
            if i == 33:
                x[1] = prefill(1, chat("Hi"))
            order = [1, 0] if i % 2 else [0, 1]
            y = step(order, [x[j] for j in order])
            x = [y[j] for j in order]
            trace.extend(x)
        records["mixed decode"] = trace
        logits = (c.c_float * (2 * lib.ds_engine_vocab_size(engine)))()
        step([0, 1], x, logits)
        records["post-rollback logits"] = bytes(logits)

        if args.wide:
            # Vary the actual continuations, not just the slot numbers. A
            # lockstep batch alone never tests a changing verification shape.
            prompts = list(PROMPTS.values())
            for n in (8, 32, 64):
                for kind in ("essay", "code", "mixed", "aligned"):
                    x = []
                    for i in range(n):
                        prompt = prompts[i % 2] if kind == "mixed" else PROMPTS.get(kind, prompts[1])
                        if i and kind != "aligned":
                            prompt += f" Answer version {i}."
                        x.append(prefill(i, chat(prompt)))
                    trace = []
                    for j in range(args.steps):
                        if kind == "mixed":
                            if j == 7:
                                x[0] = 42
                            elif j == 13:
                                length = ok(lib.ds_engine_seq_len(engine, 1))
                                trace.append(ok(lib.ds_engine_seq_truncate(engine, 1, length - 5)))
                                x[1] = 93
                            elif j == 18:
                                x[2] = prefill(2, chat("Hi"))
                        order = list(range(n))
                        if j % 2:
                            order.reverse()
                        y = step(order, [x[i] for i in order])
                        x = [y[i] for i in order]
                        trace.extend(x)
                    records[f"{kind} c={n}"] = trace

            # A queued prediction may have been verified by a different
            # target kernel when the caller adds or removes other slots.
            x = [prefill(i, chat(PROMPTS["code"])) for i in range(32)]
            trace = []
            for n in (32, 1, 1, 8, 16, 32, 2, 32):
                x[:n] = step(list(range(n)), x[:n])
                trace.extend(x[:n])
            records["changing concurrency"] = trace

        if args.bench:
            x = [prefill(i, [0] + text[i * 47:i * 47 + 511]) for i in range(32)]
            for n in (1, 2, 4, 8, 16, 32):
                seqs = list(range(n))
                for _ in range(8):
                    x[:n] = step(seqs, x[:n])
                start = perf_counter()
                for _ in range(args.steps):
                    x[:n] = step(seqs, x[:n])
                sec = (perf_counter() - start) / args.steps
                print(f"c={n:2} {sec * 1000:.3f} ms/step {1 / sec:.2f} per seq {n / sec:.2f} total", flush=True)
                records[f"c={n}"] = x[:n]
        return records

    for cfg.flags in (NO_DRAFT, 0):
        print("drafts:", "disabled" if cfg.flags else os.getenv("DS_DRAFTS", "auto"), flush=True)
        engine = c.c_void_p(lib.ds_engine_create(c.byref(cfg), err, len(err)))
        if not engine:
            raise RuntimeError(err.value.decode())
        try:
            result = run()
        finally:
            lib.ds_engine_destroy(engine)
        if cfg.flags:
            reference = result
        else:
            for key, expected in reference.items():
                actual = result[key]
                if actual != expected:
                    at = next(i for i, (a, b) in enumerate(zip(actual, expected)) if a != b)
                    raise AssertionError(f"{key}: mismatch at {at}: {actual[at]} vs {expected[at]}")
                print(f"ok {key}: {len(actual)} identical")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("/data/models/DeepSeek-V4.1-Flash-1214"))
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--wide", action="store_true", help="compare every greedy token at c=8,32,64 including rollback")
    parser.add_argument("--long", action="store_true", help="include completions, 8K latency and 8K/32K recall")
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--steps", type=int, default=64)
    check(parser.parse_args())
