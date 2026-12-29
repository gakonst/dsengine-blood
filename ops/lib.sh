# shellcheck shell=bash disable=SC2034 # the scripts that source this use the variables
# Shared by swap_engine.sh, watchdog.sh and install_service.sh. Source it; do not run it.
#
# One state directory describes one server:
#   releases/NAME/   dshost, libds_engine.so, tables/, dshost.env (the flags it runs with)
#   current          link to the release that runs, or that starts next
#   previous         link to the one before it
#   running          "PID NAME" of the last start made here
#   paused           exists while the operator wants the server down

export PATH="/usr/local/cuda/bin:/root/.blood/bin:/root/.local/bin:$PATH"
OPS=$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)
ROOT=$(dirname "$OPS")
STATE=${DSHOST_STATE:-$OPS/build}
LOG=${DSHOST_LOG:-/data/bench/dshost.log}
UNIT=${DSHOST_UNIT:-dshost}
MODEL_DIR=${DS_MODEL_DIR:-/data/models/DeepSeek-V4.1-Flash-1214}

# Output must not fail when the terminal has gone away in the middle of a swap.
say() { printf '%s\n' "$*" 2>/dev/null || true; }
warn() { printf 'warning: %s\n' "$*" >&2 2>/dev/null || true; }
die() { printf 'error: %s\n' "$*" >&2 2>/dev/null || true; exit 1; }
is_uint() { [[ $1 =~ ^(0|[1-9][0-9]{0,8})$ ]]; }
need() { local t; for t; do command -v "$t" >/dev/null || die "$t is not installed"; done; }
as_root() { if [ "$EUID" = 0 ]; then "$@"; else sudo -n "$@"; fi; }
# From the monotonic clock: a virtual machine's wall clock can step backwards.
now_ms() { local up; read -r up _ </proc/uptime; echo $((10#${up/./} * 10)); }
seconds() { printf '%d.%d' $(($1 / 1000)) $(($1 % 1000 / 100)); }

# The unit counts only if it runs this state directory.
unit_installed() { systemctl cat "$UNIT.service" 2>/dev/null | grep -qF "EnvironmentFile=$STATE/current/"; }
unit_prop() { systemctl show -P "$1" "$UNIT.service" 2>/dev/null; }

# Reads the flags of a release into ARGS.
load_args() {
    local line
    line=$(sed -n 's/^DSHOST_ARGS="\(.*\)"$/\1/p' "$1/dshost.env") && [ -n "$line" ] || return 1
    read -ra ARGS <<<"$line"
}
get_arg() { # flag default: prints its value in ARGS
    local i
    for ((i = 0; i < ${#ARGS[@]}; i++)); do
        case ${ARGS[i]} in
        "$1") echo "${ARGS[i + 1]}"; return ;;
        "$1="*) echo "${ARGS[i]#*=}"; return ;;
        esac
    done
    echo "$2"
}

# PID and name of whatever listens on a port. Empty when nothing does.
listener() { ss -Hltnp "sport = :$1" 2>/dev/null | sed -n 's/.*users:(("\([^"]*\)",pid=\([0-9]*\),.*/\2 \1/p' | head -1; }
port_busy() { [ -n "$(ss -Hltn "sport = :$1" 2>/dev/null)" ]; }

# Sets HEALTH to ready, loading, unhealthy or down, and HEALTH_JSON to the reply.
check_health() { # port timeout
    local reply code
    HEALTH=down HEALTH_JSON='{}'
    reply=$(curl -s -m "$2" -w '\n%{http_code}' "http://127.0.0.1:$1/health") || return 0
    code=${reply##*$'\n'}
    HEALTH_JSON=${reply%$'\n'*}
    if [ "$code" = 200 ]; then HEALTH=ready
    elif [ "$(jq -r '.engine.state // ""' <<<"$HEALTH_JSON" 2>/dev/null)" = loading ]; then HEALTH=loading
    else HEALTH=unhealthy; fi
}
metric() { # name: one unlabelled value from the text on stdin
    awk -v n="dshost_$1" '$1 == n { print $2; found = 1; exit } END { if (!found) print "NA" }'
}
