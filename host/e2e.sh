#!/usr/bin/env bash
# End-to-end reload test, run through "build_hot.sh e2e". One host process stays up
# while its kernels and its scheduler are replaced around it. The weights must keep
# their device addresses throughout.
set -euo pipefail
cd "$(dirname "$0")"
out=$(cd "$OUT" && pwd)
work=$(mktemp -d)
src=$(mktemp -d)
pid=
cleanup() { [ -z "$pid" ] || kill "$pid" 2>/dev/null || true; wait 2>/dev/null || true; rm -rf "$work" "$src"; }
trap cleanup EXIT

"$BLOOD" --version
cc -std=c11 -O1 -Wall -Wextra -Werror -shared -fPIC fixtures/fake_cuda.c -o "$work/fake_cuda.so"
DS_TEST_LIBCUDA="$work/fake_cuda.so" "$BLOOD" test -k "driver binding"

port=${PORT:-18473}
url=http://127.0.0.1:$port
fail() { echo "FAIL: $1" >&2; echo "--- host log" >&2; tail -20 "$work/log" >&2; exit 1; }
health() { curl -s "$url/health"; }
field() { health | python3 -c "import json,sys; d=json.load(sys.stdin); print($1)"; }
kernel() { field "[k for k in d['kernels'] if k['name']=='$1'][0]['$2']"; }
# Waits up to 5 s for an expression over /health to become true.
until_true() {
    for _ in $(seq 100); do [ "$(field "$1" 2>/dev/null)" = True ] && return; sleep 0.05; done
    fail "$2: $(health)"
}
# From the monotonic clock: a virtual machine's wall clock can step backwards.
now_ms() { local up; read -r up _ </proc/uptime; echo $((10#${up/./} * 10)); }
ask() {
    curl -s "$url/v1/chat/completions" -H 'Content-Type: application/json' \
        -d "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"$1\"}]}" |
        python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"])'
}
plugin() { # kind name build extra-flags...
    local kind=$1 name=$2 build=$3
    shift 3
    cc -std=gnu11 -O1 -Wall -Wextra -Werror -shared -fPIC -fvisibility=hidden \
        "-DKIND=$kind" "-DNAME=\"$name\"" "-DBUILD=$build" "$@" fixtures/stub_kernel.c -o "$work/kernels/.$name.tmp"
    mv "$work/kernels/.$name.tmp" "$work/kernels/libds_$name.so"
}

mkdir -p "$work/kernels" "$work/model"
plugin 1 csa_prefill 1
plugin 2 mxfp4_moe 1
plugin 3 decode_kv_swa 1
"$BLOOD" run dshost.fixtures.main -- "$work/model" 20 21
cp "$out/tick.so" "$work/tick.so"

LD_PRELOAD="$work/fake_cuda.so" "$out/dshost" --model-dir "$work/model" --kernel-dir "$work/kernels" \
    --tick "$work/tick.so" --libcuda "$work/fake_cuda.so" --experts 0-0 --max-seqs 4 --max-seq-len 512 \
    --scratch-mib 8 --port "$port" --gpu 5 --graphs --echo --profile ${NUMA_FLAGS---no-numa} 2>"$work/log" &
pid=$!
until_true "d['ready']" "the host did not start"
weights=$(field "d['weight_fingerprint']")
echo "ok   started: $(field "d['weights']") weights, $(field "d['weight_bytes']") bytes, $(field "d['graphs']") verified graphs"

[ "$(ask 'héllo, B300')" = 'héllo, B300' ] || fail "chat completion"
curl -sN "$url/v1/chat/completions" -d '{"messages":[{"role":"user","content":"abc"}],"stream":true}' >"$work/sse"
[ "$(grep -c '^data: ' "$work/sse")" = 5 ] && tail -2 "$work/sse" | grep -q '^data: \[DONE\]' || fail "SSE: $(cat "$work/sse")"
curl -s "$url/v1/completions" -d '{"prompt":"abcdef","max_tokens":3}' | grep -q '"text":"abc","finish_reason":"length"' || fail "completion"
curl -s "$url/v1/models" | grep -q '"object":"list"' || fail "models"
[ "$(curl -s -o /dev/null -w '%{http_code}' "$url/v1/chat/completions" -d '{')" = 400 ] || fail "bad JSON must be 400"
[ "$(curl -s -o /dev/null -w '%{http_code}' "$url/v1/completions" -d '{"prompt":"abc","max_tokens":510}')" = 400 ] || fail "a request that cannot fit must be 400"
long=$(printf 'x%.0s' $(seq 400))
[ "$(ask "$long")" = "$(printf 'x%.0s' $(seq 112))" ] || fail "max_tokens should default to the room left"
curl -s "$url/metrics" | grep -q '^dshost_kernel_runs_total{kernel="csa_prefill"} [1-9]' || fail "metrics"
echo "ok   chat, SSE, completions, models and metrics"

t=$(now_ms); plugin 2 mxfp4_moe 2
until_true "[k for k in d['kernels'] if k['name']=='mxfp4_moe'][0]['build_id'] == 2" "the new kernel was not picked up"
echo "ok   kernel hot swap: compile to serving in $(($(now_ms) - t)) ms, generation $(kernel mxfp4_moe generation)"

plugin 2 mxfp4_moe 3 -DOFF_STREAM_WORK
until_true "'replays to' in [k for k in d['kernels'] if k['name']=='mxfp4_moe'][0]['error']" "a kernel its graph cannot replay was accepted"
[ "$(kernel mxfp4_moe build_id)" = 2 ] || fail "the old kernel should still serve"
plugin 2 mxfp4_moe 4 -DFAIL_INIT
until_true "'init failed' in [k for k in d['kernels'] if k['name']=='mxfp4_moe'][0]['error']" "a kernel that failed init was accepted"
echo garbage >"$work/kernels/libds_mxfp4_moe.so"
until_true "'cannot load' in [k for k in d['kernels'] if k['name']=='mxfp4_moe'][0]['error']" "a broken file was accepted"
[ "$(ask still)" = still ] || fail "serving after rejected kernels"
echo "ok   bad kernels rejected, the old one kept serving"

plugin 2 mxfp4_moe 5
until_true "[k for k in d['kernels'] if k['name']=='mxfp4_moe'][0]['build_id'] == 5" "recovery after rejected kernels"
cp "$work/kernels/libds_mxfp4_moe.so" "$work/kernels/libds_mxfp4_moe.pinned.so"
[ "$(curl -s -o /dev/null -w '%{http_code}' "$url/admin/reload-kernel" -d '{"kernel":"mxfp4_moe","file":"../x.so"}')" = 400 ] || fail "path escape"
g=$(kernel mxfp4_moe generation)
curl -s "$url/admin/reload-kernel" -d '{"kernel":"mxfp4_moe","file":"libds_mxfp4_moe.pinned.so"}' >/dev/null
until_true "[k for k in d['kernels'] if k['name']=='mxfp4_moe'][0]['generation'] == $((g + 1))" "admin reload"
echo "ok   /admin/reload-kernel"

# Rebuilds the scheduler from an edited copy of the sources.
cp ../workspace.blood ../package.lock "$src/"
(cd .. && cp -r --parents core/*.blood tokenizer/*.blood disagg/*.blood host/*.blood host/guard.c "$src/")
edit_tick() { # sed-script
    cp tick.blood "$src/host/tick.blood"
    sed -i "$1" "$src/host/tick.blood"
    cmp -s tick.blood "$src/host/tick.blood" && fail "the edit changed nothing"
    t=$(now_ms)
    (cd "$src/host" && "$BLOOD" build dshost.ds_tick --dev --emit dylib --state-type dshost.EngineState -o "$work/tick.next.so") >/dev/null
    built=$(($(now_ms) - t))
    mv "$work/tick.next.so" "$work/tick.so"
}
edit_tick 's/token: r.last_token })/token: r.last_token + 1 })/'
until_true "d['tick_generation'] == 2" "the new tick image was not picked up"
[ "$(ask abc)" = bcd ] || fail "the new tick image does not run: $(ask abc)"
echo "ok   tick hot reload: $built ms to build, $(field "d['tick_load_us']") us to load, $(($(now_ms) - t)) ms from edit to a changed reply"

edit_tick 's/    let rows: Vec<PlanRow> = \[\]/    let rows: Vec<PlanRow> = []\n    if st.running[0].prompt[0] == 33 { let v: Vec<u64> = []; st.steps = v[batch.len()] }/'
until_true "d['tick_generation'] == 3" "the crashing tick image was not loaded"
[ "$(ask ok)" = ok ] || fail "third image"
curl -s --max-time 5 "$url/v1/completions" -d '{"prompt":"!boom"}' >/dev/null || true
until_true "d['tick_traps'] == 1 and d['ready']" "the host did not survive a crash in the tick"
[ "$(ask abc)" = bcd ] || fail "did not fall back to the previous image"
echo "ok   a trap in the tick failed its request, fell back one image and kept the weights"

sed -i 's/    pub next_poll_ns: u64$/    pub next_poll_ns: u64\n    pub extra: u64 = 0/' "$src/host/engine_state.blood"
edit_tick 's/let rows: Vec<PlanRow> = \[\]/let rows: Vec<PlanRow> = Vec.new()/'
until_true "'different EngineState' in d['tick_error']" "an image with another state layout was accepted"
[ "$(ask abc)" = bcd ] || fail "serving after a refused image"
echo "ok   an image with a different EngineState layout was refused"

[ "$(field "d['weight_fingerprint']")" = "$weights" ] || fail "weights moved"
kill -TERM "$pid"
wait "$pid" || fail "unclean exit"
pid=
echo "ok   weights never moved ($weights), clean shutdown"
