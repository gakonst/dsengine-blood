#!/usr/bin/env bash
# Logs the health of the server and its GPUs, and restarts the server when it stays down.
#
#   ./watchdog.sh                 run until stopped
#   ./watchdog.sh --once          one sample, never a restart
#   ./watchdog.sh --dry-run       one sample to the terminal; writes and restarts nothing
#
#   --interval SECONDS      time between samples [30]
#   --fails N               failed samples in a row before a restart [3]
#   --load-grace SECONDS    how long "loading" counts as healthy [300]
#   --port N                [the port of the current release, or 8000]
#   --log FILE              [/data/bench/watchdog.tsv, or WATCHDOG_TSV]
#   --no-recover            only log
#
# One row per sample. GPU columns hold one value per device, in device order, separated by
# commas. NA means the value could not be read. The event column names what happened:
# restarting, restarted, restart-failed, ecc (new uncorrected errors), or why a restart was
# held back: paused, swap, stopped, no-release.
#
# It does not restart while weights load, while swap_engine.sh works, after
# "swap_engine.sh --stop", or after "systemctl stop".
# shellcheck source-path=SCRIPTDIR
# shellcheck source=lib.sh disable=SC2015
set -euo pipefail
. "$(dirname "$(readlink -f "$0")")/lib.sh"

interval=30 fails=3 grace=300 port='' tsv=${WATCHDOG_TSV:-/data/bench/watchdog.tsv} once=0 dry=0 recover=1
while [ $# -gt 0 ]; do
    case $1 in
    --interval | --fails | --load-grace | --port | --log)
        [ $# -ge 2 ] || die "$1 needs a value"
        [ "$1" = --log ] || { is_uint "$2" && [ "$2" -gt 0 ]; } || die "$1 takes a whole number above 0"
        case $1 in
        --interval) interval=$2 ;; --fails) fails=$2 ;; --load-grace) grace=$2 ;; --port) port=$2 ;; --log) tsv=$2 ;;
        esac
        shift ;;
    --once) once=1 ;;
    --dry-run) dry=1 ;;
    --no-recover) recover=0 ;;
    -h | --help) sed -n '2,/^# shellcheck/{/^# shellcheck/d;s/^# \{0,1\}//p}' "$0"; exit 0 ;;
    *) die "unknown option $1, see --help" ;;
    esac
    shift
done
need curl jq ss flock nvidia-smi

COLUMNS_TSV=(time state fails health_ms pid running waiting open steps decode_tokens decode_tok_s prefill_tok_s ttft_p95_s tpot_p95_s
    gpu_util_pct gpu_mem_mib gpu_power_w gpu_temp_c ecc_uncorrected ecc_corrected event)
METRICS=(requests_running requests_waiting requests_open steps_total decode_tokens_total decode_tokens_per_second prefill_tokens_per_second
    'ttft_seconds_recent{quantile="0.95"}' 'tpot_seconds_recent{quantile="0.95"}')

# The port can change with a swap, so it is read again for every sample.
current_port() {
    if [ -n "$port" ]; then echo "$port"
    elif [ -f "$STATE/current/dshost.env" ] && load_args "$STATE/current"; then get_arg --port 8000
    else echo 8000; fi
}

failed=0 loading_since='' last_ecc=''
sample() { # sets state, row and event
    local p t0 ms pid text m gpus col ecc
    p=$(current_port) event=''
    t0=$(now_ms)
    check_health "$p" 5
    ms=$(($(now_ms) - t0))
    state=$HEALTH
    if [ "$state" = loading ]; then
        loading_since=${loading_since:-$t0}
        [ $((t0 - loading_since)) -lt $((grace * 1000)) ] || state=stuck
    else
        loading_since=''
    fi
    case $state in
    ready | loading) failed=0 ;;
    *) failed=$((failed + 1)) ;;
    esac
    pid=$(listener "$p")
    row=("$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$state" "$failed" "$ms" "${pid%% *}")
    [ -n "$pid" ] || row[4]=NA
    text=$(curl -s -m 5 "http://127.0.0.1:$p/metrics") || text=''
    for m in "${METRICS[@]}"; do row+=("$(metric "$m" <<<"$text")"); done
    # nvidia-smi can hang when a GPU has failed.
    gpus=$(timeout -k 2 15 nvidia-smi --format=csv,noheader,nounits \
        --query-gpu=utilization.gpu,memory.used,power.draw,temperature.gpu,ecc.errors.uncorrected.volatile.total,ecc.errors.corrected.volatile.total 2>/dev/null) || gpus=''
    for col in 1 2 3 4 5 6; do
        row+=("$(awk -F', *' -v c=$col '{ printf "%s%s", (NR > 1 ? "," : ""), $c } END { if (!NR) printf "NA" }' < <([ -z "$gpus" ] || echo "$gpus"))")
    done
    ecc=${row[18]}
    if [ "$ecc" != NA ]; then
        # The first sample reports errors from before the watchdog, later ones only new errors.
        if [ "$ecc" != "${last_ecc:-$ecc}" ] || { [ -z "$last_ecc" ] && [[ $ecc =~ [1-9] ]]; }; then event=ecc; fi
        last_ecc=$ecc
    fi
}

write_row() {
    row+=("${event:--}")
    if [ $dry = 1 ]; then
        local i
        for i in "${!COLUMNS_TSV[@]}"; do printf '%-18s %s\n' "${COLUMNS_TSV[i]}" "${row[i]}"; done
    else
        [ -s "$tsv" ] || (IFS=$'\t'; echo "${COLUMNS_TSV[*]}") >>"$tsv"
        (IFS=$'\t'; echo "${row[*]}") >>"$tsv"
    fi
}
add_event() { event=${event:+$event,}$1; }

# Prints why a restart is not wanted now, or nothing.
hold() {
    if [ -e "$STATE/paused" ]; then echo paused
    elif [ ! -f "$STATE/current/dshost.env" ]; then echo no-release
    elif [ -e "$STATE/lock" ] && ! flock -n "$STATE/lock" true; then echo swap
    elif unit_installed && [ "$(unit_prop ActiveState)" = inactive ]; then echo stopped; fi
}

if [ $dry = 1 ] || [ $once = 1 ]; then
    sample
    write_row
    [ "$state" = ready ] || [ "$state" = loading ]
    exit
fi

mkdir -p "$(dirname "$tsv")" "$STATE"
exec 8>"$STATE/watchdog.lock"
flock -n 8 || die "a watchdog already runs for $STATE"
trap 'exit 0' INT TERM
if [ $recover = 1 ] && [ ! -f "$STATE/current/dshost.env" ]; then
    warn "$STATE has no release, so a server that fails cannot be restarted; record a running one with swap_engine.sh --adopt"
fi
say "watching port $(current_port) every $interval s, logging to $tsv"
while :; do
    sample
    if [ $failed -ge "$fails" ] && [ $recover = 1 ]; then
        why=$(hold)
        if [ -n "$why" ]; then
            add_event "$why"
        else
            add_event restarting
            write_row
            say "$(date -u +%FT%TZ) $state for $failed samples, restarting the server"
            code=0
            "$OPS/swap_engine.sh" --restart --drain 0 8>&- || code=$?
            failed=0
            sample
            if [ $code = 0 ]; then add_event restarted; else add_event restart-failed; fi
        fi
    fi
    write_row
    sleep "$interval" &
    wait $! || true
done
