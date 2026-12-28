#!/usr/bin/env bash
# PTX to cubin, without nvcc for .ptx sources. Each kernel becomes build/x.ptx, build/x.cubin.
#
#   ./build_ptx.sh                    build everything, then audit the SASS
#   ./build_ptx.sh mxfp4_decode_gemv  one kernel
#   AUDIT=0 ./build_ptx.sh x          skip the audit: the edit -> reload loop
#
# Environment: CUDA_HOME (default /usr/local/cuda), SM_ARCH (default 103a), PTXAS_FLAGS.
set -euo pipefail
cd "$(dirname "$0")"
CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
[ -x "$CUDA_HOME/bin/ptxas" ] || CUDA_HOME=$(dirname "$(dirname "$(command -v ptxas || echo /missing/bin/ptxas)")")
[ -x "$CUDA_HOME/bin/ptxas" ] || { echo "build_ptx: no ptxas; set CUDA_HOME" >&2; exit 1; }
export CUDA_HOME
ARCH=${SM_ARCH:-103a}
mkdir -p build

build() {
  local n=$1 t0 t1 t2
  t0=$(date +%s%N)
  if [ -f "$n.ptx" ]; then
    ${CC:-cc} -E -P -undef -nostdinc -x assembler-with-cpp -I. "$n.ptx" -o "build/$n.ptx"
  elif [ -f "$n.cu" ]; then
    # _DEFAULT_SOURCE without _GNU_SOURCE: glibc 2.42 declares rsqrt, and so do CUDA headers up to 13.1.
    "$CUDA_HOME/bin/nvcc" -std=c++17 -O3 -ptx -arch="compute_$ARCH" -U_GNU_SOURCE -D_DEFAULT_SOURCE "$n.cu" -o "build/$n.ptx"
    # Nothing here needs more than PTX 8.8; ptxas checks that.
    sed -i 's/^\.version .*/.version 8.8/' "build/$n.ptx"
  else
    echo "build_ptx: no $n.ptx or $n.cu" >&2; return 1
  fi
  sed -i "s/^\.target .*/.target sm_$ARCH/" "build/$n.ptx"
  t1=$(date +%s%N)
  # The new file appears in one step, so a watcher never loads half a cubin. A cubin records its ptxas options: the audit
  # reassembles with these same ones.
  "$CUDA_HOME/bin/ptxas" -O3 "-arch=sm_$ARCH" -v ${PTXAS_FLAGS:-} "build/$n.ptx" -o "build/$n.tmp" 2>"build/$n.log" ||
    { cat "build/$n.log" >&2; return 1; }
  mv -f "build/$n.tmp" "build/$n.cubin"
  t2=$(date +%s%N)
  awk -v n="$n" -v a=$(((t1 - t0) / 1000000)) -v b=$(((t2 - t1) / 1000000)) '
    /Function properties for/ { f = $NF } /spill stores/ { s = $5 + $9 } / registers/ { sub(/.*Used /, ""); printf "%-26s %s, %d B spill\n", f, $0, s }
    END { printf "%-26s to PTX %d ms, ptxas %d ms\n", n, a, b }' "build/$n.log"
}

names=("$@")
[ $# -gt 0 ] || names=(mxfp4_decode_gemv fused_mhc_rmsnorm_fp8 tcgen05_mxf4_cluster nvlink_p2p_push)
for n in "${names[@]}"; do build "$n"; done
[ "${AUDIT:-1}" = 0 ] || python3 sass_audit.py --json build/audit.json "${names[@]/#/build/}"
