#!/bin/sh
# Build a profiling copy in /tmp/prof and print where a decode step spends its time.
set -e
here=$(cd "$(dirname "$0")/.." && pwd)
rm -rf /tmp/prof && mkdir -p /tmp/prof
cp -r "$here"/*.cu "$here"/*.h "$here"/*.cpp "$here"/Makefile "$here"/tables "$here"/tools /tmp/prof/
cd /tmp/prof
make -j8 FLAGS="-O3 -std=c++20 -gencode=arch=compute_103a,code=sm_103a -Xcompiler -fPIC,-fvisibility=hidden -I. -DDS_PROFILE" >/tmp/prof/build.log 2>&1 || { grep -i error /tmp/prof/build.log; exit 1; }
echo "0 671 6102 294 8760 344" | ./ds_probe --max-new 40 --ignore-eos "$@" 2>&1
