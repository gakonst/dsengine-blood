#!/usr/bin/env bash
# Runs the harness on the unfused plugins with one injected fault at a time. Every fault must be caught, and the
# fault-free plugins must pass. A fault that survives means a test case is missing.
set -uo pipefail
cd "$(dirname "$0")"
moe="nibble_order scale_block gate_up_swap no_clamp route_weight no_shared single_token_topk tail_tile expert_base
     batch_variant cold_expert_touch out_of_bounds"
csa="window_127 window_129 chunk_origin latent_scale topk_last tie_to_higher visible_off_by_one no_relu no_sink
     sink_unshifted query_index pack_late"
decode="ring_mod_128 trust_ring no_reinit reinit_keeps_stale reinit_page_only no_store no_rollback"
mhc="wrong_quant_scale comb_transposed eps_1e-6 one_sinkhorn_round own_pre"
router="no_bias tie_to_higher_expert bias_in_weight rank_restarts"
dense="scale_per_64_rows"
caught=0 missed=()
# The attention faults run at 2^-7, the loosest tolerance any kernel is allowed.
try() { # family fault
    local tol=()
    [ "$1" = csa ] || [ "$1" = decode ] && tol=(--tolerance 0.0078125)
    DS_FAULT=$2 timeout 60 ./build/verify_kernels --quick --quiet "${tol[@]}" "build/libunfused_$1.so" >"build/fault_$2.txt" 2>&1
    local rc=$?
    if [ $rc -eq 0 ]; then
        missed+=("$2")
    elif [ $rc -eq 1 ] && grep -q '"summary":"FAIL"' "build/fault_$2.txt"; then
        caught=$((caught + 1))
        printf '%-20s %s\n' "$2" "$(grep -m1 -o '"case":"[^"]*"' "build/fault_$2.txt")"
    else
        missed+=("$2 (harness did not finish)")
    fi
}
for f in $moe; do try moe "$f"; done
for f in $csa; do try csa "$f"; done
for f in $decode; do try decode "$f"; done
for f in $mhc; do try mhc "$f"; done
for f in $router; do try router "$f"; done
for f in $dense; do try dense "$f"; done
printf '{"faults_caught":%d,"faults_missed":%d}\n' "$caught" "${#missed[@]}"
for m in "${missed[@]}"; do echo "MISSED: $m"; done
[ "${#missed[@]}" -eq 0 ]
