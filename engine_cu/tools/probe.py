"""Run ds_probe on text prompts. Needs only the tokenizers package.

  probe.py [--chat] [--max-new N] [-p PROMPT]... [-- extra ds_probe options]
"""
import argparse
import os
import subprocess
import sys

from tokenizers import Tokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model-dir", default="/data/models/DeepSeek-V4.1-Flash-1214")
ap.add_argument("--chat", action="store_true", help="wrap each prompt as one user turn, thinking off")
ap.add_argument("--max-new", type=int, default=32)
ap.add_argument("-p", action="append", dest="prompts")
ap.add_argument("rest", nargs="*")
a = ap.parse_args()
prompts = a.prompts or ["The capital of France is", "17 * 23 =", "Hi"]
tok = Tokenizer.from_file(f"{a.model_dir}/tokenizer.json")
lines = []
for p in prompts:
    ids = tok.encode(p, add_special_tokens=False).ids
    if a.chat:
        sp = tok.token_to_id
        ids = [sp("<｜begin▁of▁sentence｜>"), sp("<｜User｜>"), *ids, sp("<｜Assistant｜>"), sp("</think>")]
    else:
        ids = [0, *ids]
    lines.append(" ".join(map(str, ids)))
here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
r = subprocess.run([f"{here}/ds_probe", "--model-dir", a.model_dir, "--max-new", str(a.max_new), *a.rest],
                   input="\n".join(lines) + "\n", text=True, stdout=subprocess.PIPE, cwd=here)
for p, line in zip(prompts, r.stdout.splitlines()):
    print(f"PROMPT {p!r}\nOUTPUT {tok.decode([int(x) for x in line.split()], skip_special_tokens=False)!r}")
sys.exit(r.returncode)
