#!/bin/sh
# End-to-end checks on real weights (GPUs 0-3, about two minutes). Exits non-zero on any failure.
#   tools/test.sh [MODEL_DIR]
cd "$(dirname "$0")/.." || exit 1
model=${1:-/data/models/DeepSeek-V4.1-Flash-1214}
py=.venv/bin/python
fail=0
expect() { # name, pattern, file
  if grep -q -- "$2" "$3"; then echo "ok   $1"; else echo "FAIL $1"; fail=1; fi
}
t=$(mktemp -d)
$py tools/probe.py --model-dir "$model" --max-new 1 -- --gpus 0 --layers 20:21 --no-engram >"$t/l20" 2>&1
expect "layer 20 alone is finite" "nonfinite=0" "$t/l20"
$py tools/probe.py --model-dir "$model" --max-new 16 -p "The capital of France is" -p "17 * 23 =" >"$t/raw" 2>&1
expect "completion: Paris" "OUTPUT.*Paris" "$t/raw"
expect "completion: 391" "OUTPUT.*391" "$t/raw"
$py tools/probe.py --model-dir "$model" --chat --max-new 32 -p Hi -- --bos-guard >"$t/hi" 2>&1
expect "greeting, with bos_expert_guard" "OUTPUT '\(Hello\|Hi\|Hey\)[^\\]*\(help\|assist\|mind\)[^\\]*?<｜end" "$t/hi"
$py - "$model" "$t" <<'E'
import sys
from tokenizers import Tokenizer
model, out = sys.argv[1:]
t = Tokenizer.from_file(f"{model}/tokenizer.json")
enc = lambda s: t.encode(s, add_special_tokens=False).ids
text = sum((enc(open(f"{model}/{f}").read()) for f in ("encoding/encoding.py", "inference/model.py")), [])
short, mid = [0] + enc("The quick brown fox jumps over the lazy dog, and then it"), [0] + text[:1500]
open(f"{out}/check", "w").write("\n".join(" ".join(map(str, x)) for x in (short, mid, [0] + text[:20000])) + "\n")
fact, ask = enc("\n# The secret launch code is 7421-ZEBRA.\n"), enc("\n# Question: what is the secret launch code?\n# Answer: The secret launch code is")
open(f"{out}/needle", "w").write(" ".join(map(str, [0] + text[:3000] + fact + text[3000:20000] + ask)) + "\n")
E
./ds_probe --model-dir "$model" --check-decode 8 <"$t/check" >"$t/dec" 2>"$t/dec.err"
cat "$t/dec"
awk '/^check/ { n++; split($0, a, "top "); split(a[2], b, /[ ,]+/); if (b[1] != b[3] || $NF > 0.15) bad = 1 } END { exit !(n == 6 && !bad) }' "$t/dec" &&
  echo "ok   decode agrees with prefill" || { echo "FAIL decode agrees with prefill"; fail=1; }
./ds_probe --model-dir "$model" --max-new 8 <"$t/needle" 2>/dev/null >"$t/nout"
$py -c "import sys; from tokenizers import Tokenizer; print(Tokenizer.from_file(sys.argv[1]).decode([int(x) for x in open(sys.argv[2]).read().split()]))" "$model/tokenizer.json" "$t/nout" >"$t/ntext"
expect "20K-token recall" "7421-ZEBRA" "$t/ntext"
rm -rf "$t"
exit $fail
