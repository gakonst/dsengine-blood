# dsengine-blood

A DeepSeek-V4.1-Flash-1214 inference engine written in [Blood](https://github.com/anomalyco/blood) with hot-swappable SM100 (`sm_103a`, NVIDIA B300) CUDA/CUTLASS and raw PTX 8.8 kernels.

## Architecture

- **`core/`** — Pure sans-IO Bloodlang engine core (`config`, frozen `@repr(C)` `@derive(abi.C)` `BatchPlan`, unified slab KV/SWA/Indexer cache pool with SWA prefix-cache reinit safety, zero-alloc overlap & disaggregated P/D scheduler, deterministic simulation tests).
- **`abi/`** — Shared C11 ABI headers (`ds_batch_plan.h`, `ds_kernel_plugin.h`) between the Blood host and dynamically loaded SM100 kernel plugins.
- **`host/`** — Weight-resident Blood host (`--export-rt` + `--emit dylib` hot reload keeping 510 GB of weights pinned in HBM), CUDA Driver/Runtime FFI, `dlopen`/`cuModuleLoadData` kernel hot-swapper, and OpenAI-compatible HTTP/SSE API.
- **`kernels/`, `kernels_opt/`, `kernels_ptx/`** — Single-arch `sm_103a` (`-gencode=arch=compute_103a,code=sm_103a`) CUDA/CUTLASS v4.8.1 `tcgen05` MXFP4 MoE, cuBLASLt FP8/MXFP8 dense GEMM, fused mHC/RMSNorm/quant, fused CSA sparse attention + FP4 lightning indexer, and raw PTX 8.8 kernels with `nvdisasm` SASS auditing.
- **`disagg/`** — TEPD (Tokenize–Encode–Prefill–Decode) & AFD (Attention–FFN/Expert) disaggregation over NVLink-5 P2P.
- **`verify/`** — FP64 reference math oracle and fused-vs-unfused differential fuzzer.

## Measured Hardware Ceilings (NVIDIA B300 SXM6, 148 SMs, cc 10.3)

| Metric | Measured |
|---|---:|
| HBM3e streaming copy (`cudaMemcpyD2D`) | 6.57 TB/s |
| NVLink-5 P2P unidirectional (intra- & cross-NUMA) | 776.6 GB/s |
| Dense FP8 E4M3 (`cuBLASLt 13.1`, 16K / 8K DS1214) | 4,490 / 4,244 TFLOPS |
| MXFP8 `VEC32_UE8M0` (8K DS1214) | 4,055 TFLOPS |
| NVFP4 `E2M1+VEC16_UE4M3` (16K / 8K) | 7,809 / 6,471 TFLOPS |
| BF16 (8K DS1214) | 2,173 TFLOPS |

## Verified 8x B200 Benchmarks

Measured on 8x NVIDIA B200 SXM (192 GB HBM3e, NVLink-5, CUDA 13.3 + `libcublasLt.so.13`, `sm_100a`) against all 48 real `DeepSeek-V4.1-Flash-1214` safetensors shards (510.8 GB), with **8-way Data-Parallel Attention + 8-way Expert-Parallel NVLink-5 All-to-All** (`seq % 8` local KV/attention, zero attention all-reduce, GPU-side tagged P2P FP8 dispatch / FP32 combine, CUDA-graphed TMA native FP4 MoE, multi-token batched DSpark `ds_engine_decode_step_multi`, and batched prefill `ds_engine_prefill_batch`).

### Engine C ABI — DP8 Attention + EP8 All-to-All (8x B200, independent streams, real greedy acceptance)

| Concurrency | 512 ctx mixed | 512 ctx code | 8K ctx mixed | 8K ctx code |
|---:|---:|---:|---:|---:|
| `c=1` | 327.0 tok/s | 328.4 tok/s | 351.0 tok/s | 350.4 tok/s |
| `c=4` | 251.7/u · 1,007 agg | 282.7/u · 1,131 agg | 311.9/u · 1,248 agg | 282.7/u · 1,131 agg |
| `c=8` | 231.3/u · 1,851 agg | 283.2/u · 2,266 agg | 294.3/u · 2,355 agg | 269.2/u · 2,153 agg |
| `c=16` | 229.4/u · 3,670 agg | 260.3/u · 4,165 agg | 265.6/u · 4,249 agg | 255.7/u · 4,091 agg |
| `c=32` | 218.2/u · 6,981 agg | 246.4/u · 7,883 agg | **246.4/u · 7,886 agg** | 233.7/u · 7,480 agg |
| `c=64` | 193.5/u · 12,385 agg | 216.4/u · 13,852 agg | **218.6/u · 13,990 agg** | 210.0/u · 13,442 agg |
| `c=128` | 169.2/u · 21,654 agg | 193.6/u · 24,780 agg | **196.2/u · 25,118 agg** | 188.8/u · 24,161 agg |
| `c=256` | 131.2/u · 33,597 agg | 147.7/u · 37,814 agg | **150.0/u · 38,398 agg** | 143.2/u · 36,665 agg |
| `c=512` | 93.3/u · 47,752 agg | 104.1/u · 53,289 agg | **106.8/u · 54,687 agg** | 101.0/u · 51,690 agg |

- **Batched Prefill (`ds_engine_prefill_batch`, DP8+EP8):** `8 x 8192` in **`652.9 ms` (`100,381 tok/s` node)**; `128 x 32`-token burst in **`45.7 ms` (`89,676 tok/s`, 36.5x faster than serial)**; single 8K warm median `349.7 ms` (DP8) / `275.0 ms` (`DS_DP_ATTN=0` TP8).
- **VRAM (DP8+EP8):** `73.1 GB` weights/GPU; full **512-slot x 8K** DSpark sweep used `99.1 / 178.3 GiB` per B200.
- **Correctness:** 0 mismatches across 651,455 multi-token vs. `DS_ENGINE_NO_DRAFT` predictions (`c=1..512`), decode-vs-prefill max relative logit diff `5.5e-6`, `kv_cache/test_truncate` 28/28 bit-identical (stock + rotating across all 8 owner ranks), TP4 & `DS_DP_ATTN=0` TP8 regressions passing, `sm_100a` and `sm_103a` clean builds.

### Live OpenAI HTTP/SSE (`dshost`, 8x B200, DP8+EP8)

Served via `dshost` (`--gpus 0..7 --max-seqs 256 --max-seq-len 65536 --prefill-chunk 4096 --bos-expert-guard`) with DP8 rank-balanced `PrefixCache` slot allocation and per-rank `prefill_batch` packing. Blood host overhead across `c=1..256` is `1.9–21.7 ms` (`<0.6%` of wall time).

- **Solo code continuation (`/completions`, 256t, `temperature=0`, SSE):** **433.5 tok/s** p50 (`420.7` agg, `15.7 ms` TTFT).
- **8K Prefix KV Cache (`stress/run_stress.py --suite correctness,kvcache --require-cache` — 31/31 PASS):** `0.352 s` cold -> **`0.015 s` warm** (**24.0x** faster, 100% cache hit, `268/268` eviction recall, `0/8` diffs).
- **Concurrent code sweep (4 distinct languages, 256 out, `temperature=0`, SSE):** `c=1` `389.0/u` (`14.6 ms` TTFT), `c=32` `220.5/u` · `5,422 agg` (`38.3 ms` TTFT), `c=64` `163.4/u` · `7,315 agg`, `c=128` `156.5/u` · `12,208 agg`, **`c=256` `122.0/u` · `17,989 tok/s` HTTP agg (`18,949 tok/s` engine decode, `$0.969 / 1M output tokens` at `$62.73/hr`)**.
- **Batched 8K cold prefill over HTTP/SSE (`benches/e2e_tic_bench.py`, 0% cache, 128 out, 5/5 correctness gates):**

| Wave | Prompt tokens | Prefill tok/s | TTFT p50 / p95 | Output agg |
|---|---:|---:|---:|---:|
| `8K cold` (`c=1`) | 8,305 | 22,623 | 0.367 s / 0.367 s | 124.2 tok/s |
| `8K warm` (`c=1`, 100% hit) | 8,305 | 512,169 | 0.016 s / 0.016 s | 193.8 tok/s |
| `8K c=8` | 66,456 | **77,550** | 0.851 s / 0.857 s | 484.8 tok/s |
| `8K c=32` | 265,824 | **70,436** | 1.944 s / 3.773 s | 742.7 tok/s |
| `8K c=64` | 531,648 | **67,341** | 3.991 s / 7.887 s | 753.0 tok/s |
| `8K c=128` | 1,063,296 | **67,443** | 7.890 s / 15.755 s | 821.4 tok/s |
| Short prose `c=128` / `c=256` | 3,456 / 6,912 | 82,374 / 35,187 | 27.0 ms / 32.6 ms | 5,802 / 8,692 tok/s |

- **Long context (`stress/run_stress.py`, prior TP8 build `178f79c`):** 100% exact needle recall at `4K`, `8K`, `16K`, `32K`, `64K`, and `120K` tokens (`120K` TTFT `6.60 s`).
