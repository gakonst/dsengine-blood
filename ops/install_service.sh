#!/usr/bin/env bash
# Installs dshost as a systemd service.
#
#   ./install_service.sh --dry-run             print the units and check them, change nothing
#   ./install_service.sh                       install and enable; a running server is left alone
#   ./install_service.sh --now [FLAGS...]      then move the server under systemd (restarts it)
#   ./install_service.sh --uninstall           stop and remove the units; releases are kept
#
#   --with-watchdog     install watchdog.sh as a service too
#   --user NAME         account the services run as [the one that owns this directory]
#
# With --now, FLAGS go to swap_engine.sh: --gpus, --max-seqs, --max-seq-len, --prefill-chunk,
# --bos-expert-guard, --port, --no-build and so on. Without --now the service first runs
# at the next boot, with the flags of the current release. Later changes need no
# reinstall: use swap_engine.sh.
#
# Environment: DSHOST_STATE, DSHOST_LOG, DSHOST_UNIT, WATCHDOG_TSV.
# shellcheck source-path=SCRIPTDIR
# shellcheck source=lib.sh
set -euo pipefail
. "$(dirname "$(readlink -f "$0")")/lib.sh"

dry=0 now=0 remove=0 watchdog=0 user=$(stat -c %U "$OPS") TSV=${WATCHDOG_TSV:-/data/bench/watchdog.tsv}
swap=()
while [ $# -gt 0 ]; do
    case $1 in
    --dry-run) dry=1 ;;
    --now) now=1 ;;
    --uninstall) remove=1 ;;
    --with-watchdog) watchdog=1 ;;
    --user) [ $# -ge 2 ] || die "--user needs a value"; user=$2; shift ;;
    -h | --help) sed -n '2,/^# shellcheck/{/^# shellcheck/d;s/^# \{0,1\}//p}' "$0"; exit 0 ;;
    *) swap+=("$1") ;;
    esac
    shift
done
[ ${#swap[@]} = 0 ] || [ $now = 1 ] || die "${swap[0]}: server flags need --now, see --help"
need systemctl systemd-analyze sed
id "$user" >/dev/null 2>&1 || die "there is no user $user"
for v in "$OPS" "$STATE" "$LOG" "$TSV" "$UNIT" "$user"; do
    [[ $v =~ ^[A-Za-z0-9_./-]+$ ]] || die "a path or name has a character that is not supported: $v"
done
units=("$UNIT")
[ $watchdog = 0 ] || units+=("$UNIT-watchdog")

if [ $remove = 1 ]; then
    for u in "$UNIT-watchdog" "$UNIT"; do
        [ -e "/etc/systemd/system/$u.service" ] || continue
        [ $dry = 0 ] || { say "would stop, disable and remove $u.service"; continue; }
        as_root systemctl disable --now "$u.service"
        as_root rm "/etc/systemd/system/$u.service"
        say "removed $u.service"
    done
    [ $dry = 1 ] || as_root systemctl daemon-reload
    exit 0
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
for u in "${units[@]}"; do
    tmpl=dshost${u#"$UNIT"}.service.tmpl
    sed -e "s|@OPS@|$OPS|g;s|@STATE@|$STATE|g;s|@LOG@|$LOG|g;s|@TSV@|$TSV|g;s|@UNIT@|$UNIT|g;s|@USER@|$user|g" \
        -e "s|After=dshost.service|After=$UNIT.service|" "$OPS/$tmpl" >"$work/$u.service"
    ! grep -nE '@[A-Z]+@' "$work/$u.service" || die "$tmpl has a word that was not filled in"
done
systemd-analyze verify "$work"/*.service || die "systemd does not accept the units"
if [ $dry = 1 ]; then
    for u in "${units[@]}"; do say "# would install /etc/systemd/system/$u.service"; cat "$work/$u.service"; say; done
    [ $now = 0 ] || "$OPS/swap_engine.sh" "${swap[@]}" --dry-run
    say "dry run: the units are valid, nothing was changed"
    exit 0
fi

if [ $now = 0 ] && [ ! -f "$STATE/current/dshost.env" ]; then
    "$OPS/swap_engine.sh" --adopt || die "there is no release to run at boot yet; use --now to build and start one"
fi
as_root mkdir -p "$STATE" "$(dirname "$LOG")" "$(dirname "$TSV")"
if [ "$EUID" = 0 ] && [ "$user" != root ]; then chown "$user" "$STATE" "$(dirname "$LOG")" "$(dirname "$TSV")"; fi
for u in "${units[@]}"; do as_root install -m 644 "$work/$u.service" "/etc/systemd/system/$u.service"; done
as_root systemctl daemon-reload
as_root systemctl enable "${units[@]/%/.service}"
if [ $now = 1 ]; then
    "$OPS/swap_engine.sh" "${swap[@]}"
else
    say "installed; $UNIT runs from the next boot, or now with: $OPS/swap_engine.sh --restart"
fi
[ $watchdog = 0 ] || as_root systemctl restart "$UNIT-watchdog.service"
