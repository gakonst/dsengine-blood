#!/usr/bin/env bash
# Shortcuts around bench_layer.py. Extra arguments are passed through.
#   ./bench_layer.sh                 build, then all cases on real layer 20 / 21 weights
#   ./bench_layer.sh quick           small synthetic run of every case, no checkpoint
#   ./bench_layer.sh watch l20_csa   rebuild, reload and rerun one case on every source edit
#   ./bench_layer.sh ncu l20_moe     Nsight Compute report
#   ./bench_layer.sh selftest        CPU only
# IMPL (tcgen05) picks the implementation for watch and ncu; DS_WEIGHTS_DIR, SM_ARCH, NVCC as in --help / gen_ninja.py.
set -euo pipefail
cd "$(dirname "$0")"
[[ -f build.ninja ]] || python3 gen_ninja.py
mode=${1:-all}
[[ $# -gt 0 ]] && shift
case $mode in
  all) exec python3 bench_layer.py "$@" ;;
  quick) exec python3 bench_layer.py --synthetic --tokens 1024 --batch 16 --context 2048 --iters 10 "$@" ;;
  watch | ncu)
    c=${1:?usage: bench_layer.sh $mode CASE}
    shift
    exec python3 bench_layer.py "--$mode" --cases "$c" --impl "${IMPL:-tcgen05}" "$@" ;;
  selftest) exec python3 bench_layer.py --cpu-selftest "$@" ;;
  *) sed -n '2,9p' "$0" >&2; exit 2 ;;
esac
