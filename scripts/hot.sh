#!/usr/bin/env bash
# The edit loop, from anywhere in the repository. Artifacts go to scripts/build.
#
#   scripts/hot.sh check                     types of every Blood package, and the C and C++ layout asserts
#   scripts/hot.sh test [--gpu N]            every test that needs no GPU; with --gpu also the kernel harness there
#   scripts/hot.sh sass FILE.cubin           registers, spills, stack and the instructions that matter
#   scripts/hot.sh scorecard [--gpu N]       measured speed of every kernel against the B300 ceilings
#   scripts/hot.sh push "message" [--dry-run] PATH...   scan, check, commit just these paths and push to master
#
# Everything that touches a GPU runs under a time limit, so a kernel that hangs is killed after 20 s.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
BLOOD=$(command -v blood || echo "$HOME/.blood/bin/blood")
CUDA=${CUDA_HOME:-/usr/local/cuda-13.0}
out=$PWD/scripts/build
mkdir -p "$out"

die() { echo "hot.sh: $*" >&2; exit 1; }
now_ms() { echo $((${EPOCHREALTIME/[.,]/} / 1000)); }
# Runs a command quietly, then prints one line; all of its output if it failed.
step() { # name command...
    local name=$1 t log rc=0
    shift
    t=$(now_ms)
    log=$("$@" 2>&1) || rc=$?
    if [ $rc -ne 0 ]; then
        [ $rc -ne 124 ] && [ $rc -ne 137 ] || log+=$'\n(killed: over the time limit)'
        printf 'FAIL %s\n%s\n' "$name" "$log" >&2
        return 1
    fi
    printf 'ok   %-42s %5d ms\n' "$name" $(($(now_ms) - t))
}
# True when target is missing or older than any source.
stale() { # target source...
    local target=$1 s
    shift
    [ -e "$target" ] || return 0
    for s in "$@"; do [ "$s" -nt "$target" ] && return 0; done
    return 1
}
wait_all() { local p rc=0; for p in "$@"; do wait "$p" || rc=1; done; return $rc; }

# ---------------------------------------------------------------------------------------------------------------- check

compiles() { # compiler language standard header
    echo "#include \"$4\"" | "$1" -x "$2" "-std=$3" -Wall -Wextra -Werror -fsyntax-only -Iabi -
}

layout_asserts() {
    local pids=() h
    for h in abi/ds_kernel_plugin.h core/ds_batch_plan.h core/ds_slab_layout.h kernels/include/ds_kernel_io.h engine_cu/ds_engine.h; do
        [ -e "$h" ] || continue
        compiles cc c c11 "$PWD/$h" & pids+=($!)
        compiles c++ c++ c++17 "$PWD/$h" & pids+=($!)
    done
    # The stub engine asserts the sizes that host/engine_lib.blood relies on.
    if [ -e engine_cu/ds_engine.h ]; then cc -std=gnu11 -fsyntax-only -Iengine_cu host/fixtures/stub_engine.c & pids+=($!); fi
    wait_all "${pids[@]}"
}

do_check() {
    step "blood check" "$BLOOD" check
    step "C11 and C++17 layout asserts" layout_asserts
}

# ----------------------------------------------------------------------------------------------------------------- test

build_fixtures() {
    local pids=()
    if stale "$out/kernel_rows.so" host/fixtures/kernel_rows.cpp kernels/src/*.cuh kernels/include/*.h kernels/emu/*.h abi/*.h; then
        g++ -std=c++17 -O2 -shared -fPIC -DDS_CPU_EMU -Iabi -Ikernels/include -Ikernels/src host/fixtures/kernel_rows.cpp -o "$out/kernel_rows.so" &
        pids+=($!)
    fi
    if stale "$out/fake_cuda.so" host/fixtures/fake_cuda.c; then
        cc -std=c11 -O1 -shared -fPIC host/fixtures/fake_cuda.c -o "$out/fake_cuda.so" & pids+=($!)
    fi
    wait_all "${pids[@]}"
}

build_harness() {
    local f pids=() objects=()
    stale "$out/verify_kernels" verify/*.cpp verify/*.h abi/*.h kernels/include/*.h kernels_opt/include/kx_io.h || return 0
    for f in verify_kernels cases_moe cases_attention cases_layer; do
        g++ -std=c++17 -O3 -march=native -fopenmp-simd -c "verify/$f.cpp" -o "$out/$f.o" & pids+=($!)
        objects+=("$out/$f.o")
    done
    wait_all "${pids[@]}" && g++ "${objects[@]}" -o "$out/verify_kernels" -ldl -pthread
}

# Refuses a GPU that somebody is using.
claim_gpu() { # index
    local used
    [[ $1 =~ ^[0-9]+$ ]] || die "--gpu takes one device number"
    used=$(nvidia-smi --id="$1" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits) || die "no GPU $1"
    [ "${used%%,*}" -lt 500 ] && [ "${used##*, }" -lt 5 ] || die "GPU $1 is in use: $used (MiB, %)"
    export CUDA_VISIBLE_DEVICES=$1 CUDA_DEVICE_ORDER=PCI_BUS_ID
}

on_gpu() { timeout -k 2 20 "$@"; }

do_test() {
    local gpu= so failed=0 model=${DS_MODEL_DIR:-/data/models/DeepSeek-V4.1-Flash-1214}
    while [ $# -gt 0 ]; do
        case $1 in
        --gpu) gpu=${2:-}; claim_gpu "$gpu"; shift 2 ;;
        *) die "test takes only --gpu N" ;;
        esac
    done
    do_check || failed=1
    step "test fixtures" build_fixtures || failed=1
    export DS_TEST_KERNEL_ROWS=$out/kernel_rows.so DS_TEST_LIBCUDA=$out/fake_cuda.so
    step "blood test: core, host, tokenizer, disagg" "$BLOOD" test --skip-tag model || failed=1
    if [ -e "$model/tokenizer.json" ]; then
        # The reference vectors are found from the package's own directory.
        step "blood test: tokenizer against references" env -C tokenizer "$BLOOD" test . || failed=1
        if [ -e engine_cu/ds_engine.h ]; then
            step "serving, end to end on a stub engine" timeout 120 host/build_hot.sh engine-e2e || failed=1
        fi
    fi
    step "blood test: second oracle" env -C verify/blood "$BLOOD" test . || failed=1
    if [ -n "$gpu" ]; then
        step "kernel harness" build_harness || failed=1
        for so in kernels/build/libds_*.so kernels_opt/build/libkx_*.so; do
            [ -e "$so" ] || continue
            step "GPU $gpu: ${so##*/}" on_gpu "$out/verify_kernels" --quick --quiet --impl tcgen05 "$so" || failed=1
        done
    else
        echo "     no --gpu N: compiled kernels were not run"
    fi
    return $failed
}

# ----------------------------------------------------------------------------------------------------------------- sass

do_sass() {
    local cubin=${1:-} ptx log arch
    [ -f "$cubin" ] || die "usage: hot.sh sass FILE.cubin"
    ptx=${cubin%.cubin}.ptx log=${cubin%.cubin}.log
    # What ptxas -v printed in the build is reused unless the cubin is newer.
    if [ ! -e "$log" ] || [ "$cubin" -nt "$log" ] || ! grep -q 'Used [0-9]* registers' "$log"; then
        log=
        if [ -e "$ptx" ]; then
            log=$out/sass.log
            arch=$(awk '$1 == ".target" { sub(/,.*/, "", $2); print $2; exit }' "$ptx")
            "$CUDA/bin/ptxas" -v -O3 "-arch=$arch" "$ptx" -o "$out/sass.cubin" 2>"$log" &
        fi
    fi
    "$CUDA/bin/nvdisasm" -c "$cubin" >"$out/sass.txt"
    wait -n 2>/dev/null || [ $? -eq 127 ] || die "ptxas: $(<"$log")"
    awk -v log_file="$log" '
        BEGIN {
            while (log_file != "" && (getline line < log_file) > 0) {
                if (match(line, /Function properties for /)) f = substr(line, RSTART + RLENGTH)
                n_w = split(line, w, /[ ,]+/)
                for (i = 1; i <= n_w; i++) {
                    if (w[i] == "registers") regs[f] = w[i - 1]
                    if (w[i] == "spill") spills[f] += w[i - 2]
                    if (w[i] == "stack") stack[f] = w[i - 2]
                    if (w[i] == "smem") smem[f] = w[i - 2]
                }
            }
        }
        /^\.text\..*:$/ { f = substr($0, 7, length($0) - 7); order[++n] = f; next }
        /^[ \t]*\/\*[0-9a-f]+\*\// {
            code[f]++
            if (/ UTC[A-Z0-9]*MMA/) mma[f]++
            if (/ UTMALDG/) tma[f]++
            if (/ LDG\.E[A-Z0-9.]*\.128/) ldg128[f]++
            if (/ LDG\.E[A-Z0-9.]*\.256/) ldg256[f]++
            if (/ (LDL|STL)/) local_mem[f]++
        }
        END {
            printf "%-34s %5s %6s %6s %6s %6s %8s %8s %10s %10s %6s\n", "kernel", "regs", "spill", "stack", "smem", "instr", "UTC*MMA", "UTMALDG", "LDG.E.128", "LDG.E.256", "local"
            for (i = n; i > 0; i--) {
                f = order[i]
                known = f in regs
                printf "%-34s %5s %6s %6s %6s %6d %8d %8d %10d %10d %6d%s\n", f, known ? regs[f] : "?", known ? spills[f] + 0 : "?", known ? stack[f] + 0 : "?", known ? smem[f] + 0 : "?", code[f], mma[f], tma[f], ldg128[f], ldg256[f], local_mem[f], (spills[f] + stack[f] + local_mem[f] > 0) ? "  <-- registers go through memory" : ""
            }
        }' "$out/sass.txt"
}

# ------------------------------------------------------------------------------------------------------------ scorecard

do_scorecard() {
    local gpu= dir=kernels_opt/build
    while [ $# -gt 0 ]; do
        case $1 in
        --gpu) gpu=${2:-}; claim_gpu "$gpu"; shift 2 ;;
        --plugins) dir=${2:-}; shift 2 ;;
        *) die "scorecard takes --gpu N and --plugins DIR" ;;
        esac
    done
    if [ -n "$gpu" ]; then
        [ -x "$dir/bench_fused" ] || die "$dir/bench_fused is not built: see kernels_opt/README.md"
        mkdir -p "$out/score"
        # To a side file first, so a run that is cut short leaves the last good numbers.
        on_gpu "$dir/bench_fused" "$dir" --graph --json >"$out/score/fused.next" || die "the benchmark failed or ran over 20 s"
        mv "$out/score/fused.next" "$out/score/fused.jsonl"
    fi
    python3 scripts/scorecard.py
}

# ----------------------------------------------------------------------------------------------------------------- push

# Looks at the staged files for what must not reach a public repository.
scan() { # commit message
    local added bad path
    bad=$(git diff --cached --name-only --diff-filter=d | grep -E '(^|/)(build|target|__pycache__|\.venv|\.blood|bench_cache)/|\.(o|a|so|cubin|log|pyc|safetensors|pem|key)$|(^|/)\.env' || true)
    [ -z "$bad" ] || { echo "build output or private files:"$'\n'"$bad"; return 1; }
    while IFS= read -r path; do
        [ "$(git cat-file -s ":$path")" -lt 5000000 ] || { echo "$path is over 5 MB"; return 1; }
    done < <(git diff --cached --name-only --diff-filter=d)
    added=$(echo "+$1"; git diff --cached -U0 | grep -a '^+' || true)
    bad=$(grep -aE -e '-----BEGIN [A-Z ]*PRIVATE KEY' -e '(AKIA|ASIA)[0-9A-Z]{16}' -e 'gh[pousr]_[A-Za-z0-9]{30}' \
        -e 'github_pat_[A-Za-z0-9_]{30}' -e 'hf_[A-Za-z0-9]{30}' -e 'xox[abprs]-[A-Za-z0-9-]{10}' -e 'sk-[A-Za-z0-9_-]{24}' \
        -e '[a-z0-9]\.ts\.net' -e '[a-z0-9]\.slack\.com' -e '(password|secret|api_?key|token)["'"'"' ]*[:=]["'"'"' ]*[A-Za-z0-9+/_-]{24}' <<<"$added" || true)
    bad+=$(grep -aE '(^|[^0-9.])([0-9]{1,3}\.){3}[0-9]{1,3}([^0-9.]|$)' <<<"$added" | grep -vE '127\.0\.0\.1|0\.0\.0\.0' || true)
    [ -z "$bad" ] || { echo "looks like a secret or an address:"$'\n'"$bad"; return 1; }
}

do_push() {
    local message=${1:-} dry= paths=() a tree head commit
    [ -n "$message" ] && [ "${message#-}" = "$message" ] || die 'usage: hot.sh push "message" [--dry-run] PATH...'
    shift
    for a in "$@"; do if [ "$a" = --dry-run ]; then dry=1; else paths+=("$a"); fi; done
    [ "$(git branch --show-current)" = master ] || die "not on master"
    # Others may be editing this checkout, so nothing is committed that was not named.
    [ ${#paths[@]} -gt 0 ] || { git status --short >&2; die "name the paths to commit"; }
    git fetch -q origin master
    git merge-base --is-ancestor origin/master HEAD || die "origin/master has commits this checkout lacks: merge them first"
    head=$(git rev-parse HEAD)
    # A private index: what others have staged stays staged and stays out.
    export GIT_INDEX_FILE=$out/push.index
    rm -f "$GIT_INDEX_FILE"
    git read-tree "$head"
    git add -A -- "${paths[@]}"
    ! git diff --cached --quiet || die "nothing to commit in ${paths[*]}"
    step "no build output, secrets or addresses" scan "$message"
    do_check
    git diff --cached --stat
    [ -z "$dry" ] || { echo "dry run: nothing was committed"; return; }
    tree=$(git write-tree)
    unset GIT_INDEX_FILE
    commit=$(git commit-tree "$tree" -p "$head" -m "$message")
    git push -q origin "$commit:refs/heads/master"
    git update-ref refs/heads/master "$commit" "$head"
    git reset -q -- "${paths[@]}"
    git log --oneline -1
}

case ${1:-} in
check | test | sass | scorecard | push) cmd=$1; shift; "do_$cmd" "$@" ;;
*) sed -n '2,10s/^# \{0,1\}//p' "$0"; exit 2 ;;
esac
