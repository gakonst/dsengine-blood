#!/usr/bin/env bash
# Builds the persistent host and its hot-reloadable parts.
#
#   ./build_hot.sh host   once: the process that keeps the weights      -> build/dshost
#   ./build_hot.sh tick   on every edit: scheduler and dispatch image   -> build/tick.so
#   ./build_hot.sh e2e    proves the whole reload flow on a CPU, against a fake driver
#   ./build_hot.sh engine-e2e   proves serving through --engine-lib, against a stub engine
#
# A running host picks up a new build/tick.so, or a new .so in its --kernel-dir, by
# itself. It loads a file once two looks 50 ms apart agree, so a slow linker cannot
# feed it half an image; "tick" also publishes with a rename.
#
# BLOOD picks the compiler and BLOOD_CC its Clang (16 or newer).
set -euo pipefail
cd "$(dirname "$0")"
BLOOD=${BLOOD:-$(command -v blood || echo "$HOME/.blood/bin/blood")}
if [ -z "${BLOOD_CC:-}" ] && ! command -v clang >/dev/null; then
    BLOOD_CC=$(compgen -c clang- | grep -E '^clang-[0-9]+$' | sort -t- -k2 -n | tail -1)
    export BLOOD_CC
fi
STATE=dshost.EngineState
out=${OUT:-build}
mkdir -p "$out"

build_host() { "$BLOOD" build dshost.main --release --export-rt --state-type "$STATE" -o "$out/dshost"; }

build_tick() {
    "$BLOOD" build dshost.ds_tick --dev --emit dylib --state-type "$STATE" -o "$out/tick.next.so"
    if [ -f "$out/dshost.state-abi.json" ] && ! cmp -s "$out/dshost.state-abi.json" "$out/tick.next.so.state-abi.json"; then
        echo "note: EngineState changed since the host was built; the running host will refuse this image" >&2
    fi
    mv "$out/tick.next.so.state-abi.json" "$out/tick.so.state-abi.json"
    mv "$out/tick.next.so" "$out/tick.so"
}

case "${1:-}" in
host) build_host ;;
tick) build_tick ;;
e2e) build_host; build_tick; BLOOD="$BLOOD" OUT="$out" exec ./e2e.sh ;;
engine-e2e) build_host; OUT="$out" exec python3 e2e_engine.py ;;
*) sed -n '2,14s/^# \{0,1\}//p' "$0"; exit 2 ;;
esac
