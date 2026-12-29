#!/usr/bin/env bash
# Upgrades the running server to a new build, and goes back to the old one if the new
# one does not start or fails the smoke gate.
#
#   ./swap_engine.sh                               rebuild the host, keep the current flags
#   ./swap_engine.sh --build-engine                rebuild the engine library too
#   ./swap_engine.sh --gpus 0,1,2,3 --max-seq-len 65536
#   ./swap_engine.sh --dry-run [...]               check everything, change nothing
#
# Actions, instead of a swap:
#   --restart              start the current release again; no build
#   --rollback             go back to the previous release
#   --stop                 stop the server and keep the watchdog from starting it
#   --status               show what runs
#   --adopt [--port N]     record a server started by hand as the current release; no restart
#
# Server flags. One that is not given keeps its current value:
#   --gpus LIST            1, 2, 4 or 8 devices, if the engine supports that many [0,1,2,3]
#   --max-seqs N           sequences that run at once [16]
#   --max-seq-len N        longest sequence, a multiple of 128 [32768]
#   --prefill-chunk N      tokens prefilled per chunk, 64 to 16384 [4096]
#   --bos-expert-guard, --no-bos-expert-guard      [on]
#   --port N               [8000]
#   -- FLAGS...            more dshost flags, added at the end
#
# Build and safety:
#   --no-build             use host/build/dshost as it is
#   --build-engine         run make in engine_cu; otherwise engine_cu/libds_engine.so is used
#   --engine-lib FILE      use this library
#   --drain SECONDS        wait this long for open requests before stopping [30]
#   --start-timeout SECONDS    [300]
#   --take-over            replace a server that was not started from this state directory
#   --force                start even if other processes use the chosen GPUs
#   --dry-run
#
# Everything that can be checked is checked before the old server stops. Requests are
# refused from the stop until the new weights are loaded. Exit code: 0 the server asked
# for is serving, 1 it is not, 3 the swap failed and the old release serves again.
# A server started by hand, or from another DSHOST_STATE, is refused without --take-over:
# it may be someone else's. With it, its files and flags are recorded first.
# Environment: DSHOST_STATE (one directory per server), DSHOST_LOG, DSHOST_UNIT, DS_MODEL_DIR, DS_DRAFTS.
# shellcheck source-path=SCRIPTDIR
# shellcheck source=lib.sh disable=SC2015,SC2054
set -euo pipefail
. "$(dirname "$(readlink -f "$0")")/lib.sh"

action=swap build_host=1 build_engine=0 dry=0 force=0 take_over=0 drain=30 start_timeout=300 engine_lib='' guard=''
flags=() extra=() adopt_port=''
while [ $# -gt 0 ]; do
    case $1 in
    --restart | --rollback | --stop | --status | --adopt)
        [ "$action" = swap ] || die "--$action and $1 cannot be combined"
        action=${1#--} ;;
    --gpus | --max-seqs | --max-seq-len | --prefill-chunk | --port | --drain | --start-timeout | --engine-lib)
        [ $# -ge 2 ] || die "$1 needs a value"
        case $1 in
        --drain) drain=$2 ;;
        --start-timeout) start_timeout=$2 ;;
        --engine-lib) engine_lib=$2 ;;
        *) flags+=("$1" "$2") ;;
        esac
        shift ;;
    --bos-expert-guard) guard=on ;;
    --no-bos-expert-guard) guard=off ;;
    --no-build) build_host=0 ;;
    --build-engine) build_engine=1 ;;
    --force) force=1 ;;
    --take-over) take_over=1 ;;
    --dry-run) dry=1 ;;
    --) shift; extra=("$@"); break ;;
    -h | --help) sed -n '2,/^# shellcheck/{/^# shellcheck/d;s/^# \{0,1\}//p}' "$0"; exit 0 ;;
    *) die "unknown option $1, see --help" ;;
    esac
    shift
done
is_uint "$drain" && is_uint "$start_timeout" || die "--drain and --start-timeout take whole seconds"
[ -z "$engine_lib" ] || [ $build_engine = 0 ] || die "--engine-lib and --build-engine cannot be combined"
if [ "$action" = adopt ] && [ "${#flags[@]} ${flags[0]:-}" = '2 --port' ]; then
    adopt_port=${flags[1]} flags=()
fi
if [ "$action" != swap ] && [ "${#flags[@]}${#extra[@]}$build_engine$guard$engine_lib" != 000 ]; then
    die "--$action takes no server or build flags"
fi
need curl jq ss flock setsid nvidia-smi

release_of() { basename "$(readlink -f "$STATE/$1" 2>/dev/null)" 2>/dev/null || true; }
point() { ln -sfn "releases/$2" "$STATE/.$1.new" && mv -T "$STATE/.$1.new" "$STATE/$1"; } # link release

# Finds the server to replace: OLD_PID, "" if none runs, and OLD_RELEASE, "" if it was
# not started from a release.
find_old() { # port
    local pid name rpid rname
    OLD_PID='' OLD_RELEASE=''
    read -r pid name <<<"$(listener "$1")" || true
    read -r rpid rname <<<"$(cat "$STATE/running" 2>/dev/null)" || true
    if [ -z "$pid" ]; then
        ! port_busy "$1" || die "port $1 is used by a process of another user"
        # A server that hangs may have closed its port and still hold the GPUs.
        [ -n "$rpid" ] && [ "$(readlink "/proc/$rpid/exe")" = "$STATE/releases/$rname/dshost" ] || return 0
        pid=$rpid name=dshost
    fi
    [ "$name" = dshost ] || die "port $1 is used by $name (PID $pid), not by dshost"
    OLD_PID=$pid
    if [ "$pid" = "$rpid" ] && [ -d "$STATE/releases/$rname" ]; then OLD_RELEASE=$rname
    elif unit_installed && [ "$pid" = "$(unit_prop MainPID)" ]; then OLD_RELEASE=$(release_of current); fi
}

write_env() { # release-dir: writes ARGS (and DS_DRAFTS if set)
    local a
    for a in "${ARGS[@]}"; do
        [[ $a =~ ^[A-Za-z0-9_./,:=@%+-]+$ ]] || die "a server flag has a character that is not supported: $a"
    done
    {
        printf '# Flags of this release. Written by swap_engine.sh.\nDSHOST_ARGS="%s"\n' "${ARGS[*]}"
        if [ -n "${DS_DRAFTS:-}" ]; then
            is_uint "$DS_DRAFTS" || die "DS_DRAFTS must be a whole number: $DS_DRAFTS"
            printf 'DS_DRAFTS=%s\n' "$DS_DRAFTS"
        fi
    } >"$1/dshost.env"
}
new_release() { # suffix: sets NAME and REL
    NAME=$(date -u +%Y%m%dT%H%M%SZ)-$1
    REL=$STATE/releases/$NAME
    mkdir -p "$STATE/releases" && mkdir "$REL" || die "cannot create $REL"
}
copy_engine() { # library tables-dir
    cp "$1" "$REL/libds_engine.so"
    [ ! -d "$2" ] || cp -R "$2" "$REL/tables" # the library looks for tables/ next to itself
}

# Copies the binary, library and flags of a running server into a release, so there is
# something to go back to. The files on disk may already be newer than what runs.
adopt() { # pid: sets NAME
    local pid=$1 cwd i lib='' map
    mapfile -d '' -t ARGS <"/proc/$pid/cmdline"
    ARGS=("${ARGS[@]:1}")
    cwd=$(readlink "/proc/$pid/cwd")
    for i in "${!ARGS[@]}"; do # one spelling, absolute paths
        case ${ARGS[i]} in
        --engine-lib=* | --tokenizer=* | --model-dir=*) die "PID $pid was started with ${ARGS[i]%%=*}=, use a space" ;;
        --engine-lib | --tokenizer | --model-dir) [[ ${ARGS[i + 1]} = /* ]] || ARGS[i + 1]=$cwd/${ARGS[i + 1]} ;;
        esac
    done
    lib=$(get_arg --engine-lib '')
    [ -n "$lib" ] || die "PID $pid runs without --engine-lib; only engine servers are managed here"
    new_release adopted
    cp "/proc/$pid/exe" "$REL/dshost"
    map=$(awk -v l="$(realpath -m "$lib")" 'index($0, l) { print $1, $5; exit }' "/proc/$pid/maps")
    [ -n "$map" ] || { rm -rf "$REL"; die "PID $pid has not loaded $lib; wait until it is ready"; }
    if [ "${map#* }" = "$(stat -c %i "$lib" 2>/dev/null)" ]; then
        copy_engine "$lib" "$(dirname "$lib")/tables"
    else
        as_root cat "/proc/$pid/map_files/${map% *}" >"$REL/libds_engine.so" 2>/dev/null ||
            { rm -rf "$REL"; die "the library PID $pid runs was replaced on disk and cannot be copied without root"; }
        [ ! -d "$(dirname "$lib")/tables" ] || cp -R "$(dirname "$lib")/tables" "$REL/tables"
    fi
    set_lib "$REL/libds_engine.so"
    write_env "$REL"
    point current "$NAME"
    echo "$pid $NAME" >"$STATE/running"
}

set_arg() { # flag value
    local i
    for i in "${!ARGS[@]}"; do [ "${ARGS[i]}" != "$1" ] || { ARGS[i + 1]=$2; return; }; done
    ARGS+=("$1" "$2")
}
set_lib() { set_arg --engine-lib "$1"; }
drop_arg() {
    local i kept=()
    for i in "${ARGS[@]}"; do [ "$i" = "$1" ] || kept+=("$i"); done
    ARGS=("${kept[@]}")
}

check_flags() { # validates ARGS
    local gpus seqs len chunk port g seen=,
    gpus=$(get_arg --gpus 0,1,2,3) seqs=$(get_arg --max-seqs 64) len=$(get_arg --max-seq-len 8192) chunk=$(get_arg --prefill-chunk 4096) port=$(get_arg --port 8000)
    [[ $gpus =~ ^[0-7](,[0-7])*$ ]] || die "--gpus must list devices from 0 to 7, such as 0,1,2,3"
    for g in ${gpus//,/ }; do
        [[ $seen != *,$g,* ]] || die "--gpus lists device $g twice"
        seen+=$g,
    done
    is_uint "$seqs" && [ "$seqs" -ge 1 ] && [ "$seqs" -le 1024 ] || die "--max-seqs must be 1 to 1024"
    is_uint "$len" && [ "$len" -gt 0 ] && [ $((len % 128)) = 0 ] || die "--max-seq-len must be a multiple of 128"
    is_uint "$chunk" && [ "$chunk" -ge 64 ] && [ "$chunk" -le 16384 ] || die "--prefill-chunk must be 64 to 16384"
    is_uint "$port" && [ "$port" -ge 1 ] && [ "$port" -le 65535 ] || die "--port must be 1 to 65535"
    timeout 20 nvidia-smi -i "$gpus" --query-gpu=index --format=csv,noheader >/dev/null || die "nvidia-smi cannot see GPUs $gpus"
}

# Asks the library itself whether it takes this configuration. It checks its arguments
# before it reads the token map, so a token map that does not exist stops it before it
# touches a GPU.
probe_engine() { # library
    local dir out gpus
    gpus=$(get_arg --gpus 0,1,2,3)
    command -v cc >/dev/null || { warn "no C compiler, so the library's own checks run only at start"; return; }
    dir=$(mktemp -d)
    cat >"$dir/probe.c" <<'EOF'
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "ds_engine.h"
int main(int argc, char **argv) {
  void *so = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
  if (!so) return printf("%s\n", dlerror()), 1;
  uint32_t (*version)(void) = (uint32_t (*)(void))dlsym(so, "ds_engine_abi_version");
  ds_engine *(*create)(const ds_engine_config *, char *, size_t) = (ds_engine * (*)(const ds_engine_config *, char *, size_t)) dlsym(so, "ds_engine_create");
  if (!version || !create) return printf("not an engine library\n"), 1;
  if (version() != DS_ENGINE_ABI_VERSION) return printf("ABI version %u, ds_engine.h has %u\n", version(), DS_ENGINE_ABI_VERSION), 1;
  char err[512] = "";
  ds_engine_config c = {.struct_size = sizeof c, .model_dir = argv[2], .token_map = "/nonexistent/token_map", .max_seqs = atoi(argv[3]), .max_seq_len = atoi(argv[4])};
  for (int i = 5; i < argc && c.num_gpus < 8; ++i) c.gpus[c.num_gpus++] = atoi(argv[i]);
  if (create(&c, err, sizeof err) || strstr(err, "/nonexistent/token_map")) return 0;
  return printf("%s\n", err), 1;
}
EOF
    cc -std=gnu11 -O1 -I"$ROOT/engine_cu" "$dir/probe.c" -o "$dir/probe" -ldl || { rm -rf "$dir"; die "the engine probe does not compile against engine_cu/ds_engine.h"; }
    # shellcheck disable=SC2086 # one argument per device
    out=$(timeout 60 "$dir/probe" "$1" "$(get_arg --model-dir "$MODEL_DIR")" "$(get_arg --max-seqs 64)" "$(get_arg --max-seq-len 8192)" ${gpus//,/ } 2>&1) ||
        { rm -rf "$dir"; die "the engine refuses this configuration: ${out:-no reason given}"; }
    rm -rf "$dir"
}

# Other processes on the chosen GPUs would run out of memory, or make us do so.
check_gpus_free() {
    local gpus pid busy=''
    gpus=$(get_arg --gpus 0,1,2,3)
    for pid in $(timeout 20 nvidia-smi -i "$gpus" --query-compute-apps=pid --format=csv,noheader | sort -un); do
        [ "$pid" = "$OLD_PID" ] || busy+=" $pid($(cat "/proc/$pid/comm" 2>/dev/null || echo '?'))"
    done
    [ -z "$busy" ] && return
    [ $force = 1 ] || [ $dry = 1 ] || die "GPUs $gpus are in use by:$busy. Stop them, choose other GPUs, or pass --force"
    warn "GPUs $gpus are in use by:$busy"
}

drain_old() {
    local port=$1 end open=0
    end=$(($(now_ms) + drain * 1000))
    while [ "$(now_ms)" -lt $end ]; do
        open=$(curl -s -m 2 "http://127.0.0.1:$port/metrics" | metric requests_open)
        [[ $open =~ ^[1-9] ]] || return 0
        sleep 0.5
    done
    [ "$drain" = 0 ] || warn "$open requests were still open after $drain s; they will be cut off"
}

stop_server() { # port
    local pid i
    if unit_installed; then as_root systemctl stop "$UNIT.service" || die "systemd could not stop $UNIT"; fi
    find_old "$1"
    pid=$OLD_PID
    if [ -n "$pid" ]; then
        kill -TERM "$pid" 2>/dev/null || true
        for ((i = 0; i < 150; i++)); do [ -d "/proc/$pid" ] || break; sleep 0.1; done
        if [ -d "/proc/$pid" ]; then
            warn "PID $pid did not stop within 15 s; killing it"
            kill -KILL "$pid" 2>/dev/null || true
            for ((i = 0; i < 300; i++)); do [ -d "/proc/$pid" ] || break; sleep 0.1; done
            [ ! -d "/proc/$pid" ] || die "PID $pid cannot be killed, most likely it is stuck in the GPU driver"
        fi
    fi
}

# Starts the current release and waits until it serves. Sets LOAD_MS.
start_server() {
    local dir port pid t0 end restarts=0 drafts='' env_extra=()
    dir=$(readlink -f "$STATE/current")
    load_args "$dir" || { warn "$dir/dshost.env has no flags"; return 1; }
    drafts=$(sed -n 's/^DS_DRAFTS=\([0-9][0-9]*\)$/\1/p' "$dir/dshost.env" | head -1)
    [ -z "$drafts" ] || env_extra=(DS_DRAFTS="$drafts")
    port=$(get_arg --port 8000)
    mkdir -p "$(dirname "$LOG")"
    t0=$(now_ms)
    end=$((t0 + start_timeout * 1000))
    if unit_installed; then
        as_root systemctl reset-failed "$UNIT.service" 2>/dev/null || true
        as_root systemctl start "$UNIT.service" || return 1
        pid=$(unit_prop MainPID)
        restarts=$(unit_prop NRestarts)
    else
        # The lock is closed so that the server does not hold it for as long as it lives.
        (cd / && exec env --default-signal=HUP,PIPE,INT "${env_extra[@]}" setsid "$dir/dshost" "${ARGS[@]}" >>"$LOG" 2>&1 </dev/null 9>&-) &
        pid=$!
    fi
    echo "$pid $(basename "$dir")" >"$STATE/running"
    while [ "$(now_ms)" -lt $end ]; do
        check_health "$port" 2
        # The library's path tells this server from any other one on the port.
        if [ "$HEALTH" = ready ] && [ "$(jq -r .engine.library <<<"$HEALTH_JSON")" = "$dir/libds_engine.so" ]; then
            LOAD_MS=$(($(now_ms) - t0))
            return 0
        fi
        if [ ! -d "/proc/$pid" ] || { unit_installed && [ "$(unit_prop NRestarts)" != "$restarts" ]; }; then
            warn "the server exited while starting"
            return 1
        fi
        sleep 0.2
    done
    warn "the server was not healthy after $start_timeout s"
    return 1
}

# Three greedy questions within 10 seconds in total. The last one catches the collapse
# on short prompts that --bos-expert-guard prevents: it repeats words ("How can\n can I").
smoke() { # port
    local port=$1 end left q want reply text ok=0 t
    end=$(($(now_ms) + 10000))
    while IFS='|' read -r q want; do
        t=$(now_ms) left=$((end - t))
        [ $left -gt 0 ] || { say "  FAIL  10 s are over"; return 1; }
        reply=$(jq -nc --arg q "$q" '{model:"m",messages:[{role:"user",content:$q}],temperature:0,max_tokens:64,reasoning_effort:"none"}' |
            curl -s -m "$(seconds $left)" "http://127.0.0.1:$port/v1/chat/completions" -H 'Content-Type: application/json' -d @-) || reply='{}'
        text=$(jq -r '.choices[0].message.content // .error.message // "no reply"' <<<"$reply" 2>/dev/null) || text='no JSON'
        if jq -e --arg w "$want" '.choices[0] | .finish_reason == "stop" and (.message.content | test($w; "i") and (test("\\b(\\w+)\\s+\\1\\b"; "i") | not))' <<<"$reply" >/dev/null 2>&1; then
            say "  ok    $q -> ${text//$'\n'/ } ($(($(now_ms) - t)) ms)"
        else
            say "  FAIL  $q -> ${text//$'\n'/ }"
            ok=1
        fi
    done <<'EOF'
What is the capital of France? Answer in one word.|\bParis\b
What is 17 * 23? Reply with just the number.|\b391\b
Hi|\b(hi|hello|hey)\b
EOF
    return $ok
}

report() {
    local dir
    dir=$(readlink -f "$STATE/current")
    say "serving: $(basename "$dir") on http://127.0.0.1:$(get_arg --port 8000), PID $(cut -d' ' -f1 "$STATE/running")"
    say "  load time   $(seconds "$LOAD_MS") s from start to /health 200, $(jq -r '.engine.load_seconds * 10 | round / 10' <<<"$HEALTH_JSON") s of it in the engine"
    say "  config      $(jq -r '.engine | "gpus \(.gpus | map(tostring) | join(",")), max_seqs \(.max_seqs), max_seq_len \(.max_seq_len)"' <<<"$HEALTH_JSON")"
    say "  GPU memory  $(timeout 20 nvidia-smi -i "$(get_arg --gpus 0,1,2,3)" --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd' ') MiB"
}

# After the old server stops, every way out that is not a success goes back to it.
SWAPPING=0 FALLBACK=''
finish() {
    local code=$?
    trap - EXIT
    trap '' INT TERM
    [ $SWAPPING = 1 ] || exit $code
    say "swap failed; last lines of the server log:"
    tail -n 8 "$LOG" 2>/dev/null | sed 's/^/  | /' || true
    if [ -z "$FALLBACK" ]; then
        say "there is no earlier release to go back to; the server is DOWN"
        exit 1
    fi
    say "going back to $FALLBACK"
    if (stop_server "$NEW_PORT") && point current "$FALLBACK" && start_server; then
        smoke "$(get_arg --port 8000)" || warn "the old release fails the smoke gate too"
        report
        say "ROLLED BACK: the old release serves again, the new one is kept in $STATE/releases for inspection"
        exit 3
    fi
    say "the old release did not start either; the server is DOWN"
    exit 1
}

# Stops what runs and starts release $1. $2 is the release to return to, if any.
switch_to() {
    local down
    FALLBACK=$2
    load_args "$STATE/releases/$1" || die "release $1 has no flags"
    NEW_PORT=$(get_arg --port 8000)
    [ -z "$OLD_PID" ] || drain_old "$OLD_PORT"
    trap '' HUP PIPE
    trap 'exit 1' INT TERM
    trap finish EXIT
    SWAPPING=1
    down=$(now_ms)
    [ -z "$OLD_PID" ] || say "stopping PID $OLD_PID"
    (stop_server "$OLD_PORT")
    point current "$1"
    rm -f "$STATE/paused"
    say "starting $1$(unit_installed && echo " under systemd")"
    start_server
    down=$(($(now_ms) - down))
    if ! smoke "$NEW_PORT"; then
        [ -n "$2" ] || { SWAPPING=0; die "the smoke gate failed and there is no other release; the server is left running"; }
        say "the smoke gate failed"
        exit 1
    fi
    SWAPPING=0
    [ -z "$2" ] || [ "$2" = "$1" ] || point previous "$2"
    report
    [ -z "$OLD_PID" ] || say "  downtime    $(seconds $down) s"
}

prune() { # keeps the newest five releases, and any that is linked or runs
    local r keep
    keep=" $(release_of current) $(release_of previous) $(cut -d' ' -f2 "$STATE/running" 2>/dev/null) "
    for r in $(find "$STATE/releases" -mindepth 1 -maxdepth 1 -printf '%f\n' | sort -r | tail -n +6); do
        [[ $keep = *" $r "* ]] || rm -rf "${STATE:?}/releases/$r"
    done
}

status() {
    local pid name
    say "state     $STATE"
    say "manager   $(if unit_installed; then echo "systemd, $UNIT.service is $(unit_prop ActiveState)"; else echo "none, started directly"; fi)"
    say "current   $(release_of current)"
    say "previous  $(release_of previous)"
    [ ! -e "$STATE/paused" ] || say "paused    yes, the watchdog leaves the server down"
    check_health "$OLD_PORT" 5
    read -r pid name <<<"$(listener "$OLD_PORT")" || true
    say "port      $OLD_PORT, ${pid:+PID $pid, }$HEALTH"
    [ -z "$pid" ] || [ -n "$OLD_RELEASE" ] || say "          this server was started by hand; --adopt records it"
    [ "$HEALTH" = ready ] || return 1
    jq -r '.engine | "engine    \(.library)\nconfig    gpus \(.gpus | map(tostring) | join(",")), max_seqs \(.max_seqs), max_seq_len \(.max_seq_len)"' <<<"$HEALTH_JSON"
}

# The flags to start from: those of the current release, or the defaults.
have_current=0
if [ -f "$STATE/current/dshost.env" ] && load_args "$STATE/current"; then
    have_current=1
else
    ARGS=(--engine-lib - --model-dir "$MODEL_DIR" --tokenizer "$MODEL_DIR/tokenizer.json" --gpus 0,1,2,3 --max-seqs 16 --max-seq-len 32768 --bos-expert-guard --port 8000)
fi
want_port=${adopt_port:-$(get_arg --port 8000)}
OLD_PORT=$want_port
for ((i = 0; i < ${#flags[@]}; i += 2)); do [ "${flags[i]}" != --port ] || want_port=${flags[i + 1]}; done
[ $have_current = 1 ] || OLD_PORT=$want_port
is_uint "$want_port" || die "--port must be 1 to 65535"
find_old "$OLD_PORT"
[ "$action" != status ] || { status; exit; }

if [ $dry = 0 ]; then
    mkdir -p "$STATE/releases"
    exec 9>"$STATE/lock"
    flock -n 9 || die "another swap is running"
    ! unit_installed || as_root true || die "$UNIT.service needs root to restart, and sudo asks for a password; run this as root"
    find_old "$OLD_PORT"
fi

# A server started by hand is recorded first. Its flags become the ones to start from.
if [ -n "$OLD_PID" ] && [ -z "$OLD_RELEASE" ]; then
    if [ $take_over = 0 ] && [ "$action" != adopt ]; then
        why="PID $OLD_PID on port $OLD_PORT was not started from $STATE. Pass --take-over to replace it, or use another --port"
        [ $dry = 1 ] || die "$why"
        warn "$why"
    fi
    if [ $dry = 1 ]; then
        say "would record the running server (PID $OLD_PID) as a release"
        mapfile -d '' -t ARGS <"/proc/$OLD_PID/cmdline"
        ARGS=("${ARGS[@]:1}")
    else
        adopt "$OLD_PID"
        OLD_RELEASE=$NAME
        say "recorded the running server (PID $OLD_PID) as $NAME"
    fi
elif [ "$action" = adopt ]; then
    [ -n "$OLD_PID" ] || die "no server runs on port $OLD_PORT"
    say "PID $OLD_PID already runs release $OLD_RELEASE"
fi
[ "$action" != adopt ] || exit 0

case $action in
stop)
    [ $dry = 0 ] || { say "would stop PID ${OLD_PID:-(none)} and pause the watchdog"; exit 0; }
    touch "$STATE/paused"
    [ -z "$OLD_PID" ] || drain_old "$OLD_PORT"
    stop_server "$OLD_PORT"
    say "stopped; --restart starts the server again"
    exit 0 ;;
restart | rollback)
    if [ "$action" = restart ]; then target=$(release_of current); else target=$(release_of previous); fi
    [ -n "$target" ] && [ -f "$STATE/releases/$target/dshost.env" ] || {
        [ $dry = 1 ] && [ "$action" = restart ] && [ -n "$OLD_PID" ] || die "there is no release for --$action"
        target='the recorded server'
    }
    [ $dry = 0 ] || { say "would restart ${OLD_PID:+PID $OLD_PID }with $target"; exit 0; }
    # After a plain restart there is nothing better to go back to than the same release.
    if [ "$action" = restart ]; then switch_to "$target" ''; else switch_to "$target" "$OLD_RELEASE"; fi
    exit 0 ;;
esac

for ((i = 0; i < ${#flags[@]}; i += 2)); do set_arg "${flags[i]}" "${flags[i + 1]}"; done
case $guard in
on) drop_arg --bos-expert-guard; ARGS+=(--bos-expert-guard) ;;
off) drop_arg --bos-expert-guard ;;
esac
ARGS+=("${extra[@]}")
check_flags
[ -r "$(get_arg --tokenizer "$MODEL_DIR/tokenizer.json")" ] || die "cannot read $(get_arg --tokenizer "$MODEL_DIR/tokenizer.json")"
[ "$want_port" = "$OLD_PORT" ] || ! port_busy "$want_port" || die "port $want_port is in use"
lib=${engine_lib:-$ROOT/engine_cu/libds_engine.so}
if [ $build_engine = 0 ]; then
    [ -r "$lib" ] || die "cannot read $lib; pass --build-engine to build it"
    [ -n "$engine_lib" ] || [ -z "$(find "$ROOT/engine_cu" -maxdepth 1 \( -name '*.cu' -o -name '*.h' \) -newer "$lib" -print -quit)" ] ||
        warn "engine_cu has sources newer than libds_engine.so; pass --build-engine to use them"
fi
[ $build_host = 1 ] || [ -x "$ROOT/host/build/dshost" ] || die "host/build/dshost does not exist; leave out --no-build"

if [ $dry = 1 ]; then
    if [ $build_engine = 0 ]; then probe_engine "$lib"; else say "would build the engine library, then ask it whether it takes this configuration"; fi
    check_gpus_free
    [ $build_host = 0 ] || say "would build the host"
    set_lib '<release>/libds_engine.so'
    if [ -n "$OLD_PID" ]; then say "would drain (up to $drain s) and stop PID $OLD_PID"; else say "no server runs on port $OLD_PORT"; fi
    say "would start$(unit_installed && echo " under systemd"): dshost ${ARGS[*]}"
    say "would then wait for /health and run the smoke gate; on failure $([ -n "$OLD_PID" ] && echo "the old server comes back" || echo "there is nothing to go back to")"
    exit 0
fi

check_gpus_free
new_release "$(git -C "$ROOT" describe --always --dirty 2>/dev/null || echo nogit)"
trap '[ "$(release_of current)" = "$NAME" ] || rm -rf "$REL"' EXIT # a release that never started
t=$(now_ms)
if [ $build_host = 1 ]; then
    say "building the host"
    mkdir "$REL/host"
    OUT="$REL/host" "$ROOT/host/build_hot.sh" host || die "the host does not build; the old server was not touched"
    mkdir -p "$ROOT/host/build"
    for f in dshost dshost.state-abi.json; do # renamed into place: a running process keeps its file
        cp "$REL/host/$f" "$ROOT/host/build/.$f.new" && mv "$ROOT/host/build/.$f.new" "$ROOT/host/build/$f"
    done
    mv "$REL/host/dshost" "$REL/dshost"
    rm -rf "$REL/host"
else
    cp "$ROOT/host/build/dshost" "$REL/dshost"
fi
if [ $build_engine = 1 ]; then
    say "building the engine library"
    mkdir "$REL/engine"
    make -s -C "$ROOT/engine_cu" -j "$(nproc)" OUT="$REL/engine" "$REL/engine/libds_engine.so" || die "the engine does not build; the old server was not touched"
    cp "$REL/engine/libds_engine.so" "$lib.new" && mv "$lib.new" "$lib"
    mv "$REL/engine/libds_engine.so" "$REL/libds_engine.so"
    rm -rf "$REL/engine"
    [ ! -d "$ROOT/engine_cu/tables" ] || cp -R "$ROOT/engine_cu/tables" "$REL/tables"
else
    copy_engine "$lib" "$(dirname "$lib")/tables"
fi
probe_engine "$REL/libds_engine.so"
set_lib "$REL/libds_engine.so"
write_env "$REL"
say "release $NAME is ready after $(seconds $(($(now_ms) - t))) s"
switch_to "$NAME" "$OLD_RELEASE"
prune
