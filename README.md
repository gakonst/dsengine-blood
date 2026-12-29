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

Measured on 8x NVIDIA B200 SXM (192 GB HBM3e, NVLink-5, CUDA 13.3 + `libcublasLt.so.13`, `sm_100a`) against all 48 real `DeepSeek-V4.1-Flash-1214` safetensors shards (510.8 GB), with CUDA-graphed batched decode, TMA-streamed native FP4 MoE, paired dense projections, exact SWA prefix-KV truncation, and multi-token batched DSpark (`ds_engine_decode_step_multi`).

### Engine C ABI (independent mixed code + prose streams, 8x B200)

| Concurrency | 512 ctx (no-draft) | 512 ctx (multi DSpark) | 8K ctx (no-draft) | 8K ctx (multi DSpark) |
|---:|---:|---:|---:|---:|
| `c=1` | 188.7 tok/s (5.30 ms) | 426.9 tok/s (solo code chat: 523.3) | 171.1 tok/s (5.85 ms) | 383.6 tok/s |
| `c=4` | 120.7/u · 483 agg | 259.3/u · 1,037 agg | 107.0/u · 428 agg | 344.8/u · 1,379 agg |
| `c=8` | 88.6/u · 709 agg | 236.6/u · 1,892 agg | 75.6/u · 605 agg | 275.3/u · 2,202 agg |
| `c=16` | 81.2/u · 1,299 agg | 197.3/u · 3,157 agg | 80.0/u · 1,279 agg | 231.2/u · 3,699 agg |
| `c=32` | 72.2/u · 2,311 agg | 155.1/u · 4,962 agg | 70.8/u · 2,266 agg | 180.7/u · 5,781 agg |
| `c=64` | 64.7/u · 4,143 agg | 115.8/u · 7,410 agg | 61.0/u · 3,907 agg | 127.3/u · 8,149 agg |
| `c=128` | 55.0/u · 7,036 agg | 93.9/u · 12,022 agg | 51.8/u · 6,627 agg | 102.1/u · 13,064 agg |
| `c=256` | 42.4/u · 10,853 agg | 61.8/u · 15,828 agg (code: 17,404) | 39.5/u · 10,100 agg | 65.9/u · 16,881 agg |

- **8K Prefill (8 GPUs, 8192-token chunk):** `252.8 ms` warm median (**32,407 tok/s**).
- **Correctness:** 0 mismatches across 109,941 overlapping multi-token vs. no-draft greedy predictions (`c=1..128`), `kv_cache/test_truncate` 28/28 bit-identical (4 & 8 GPUs), exact needle recall up to 120K tokens (`stress/run_stress.py`).

### Live OpenAI HTTP/SSE (`dshost`, 8x B200, 128 slots x 64K ctx)

- **Solo code continuation (256t, `temperature=0`):** **495.2 tok/s** (`21 ms` TTFT).
- **8K Prefix KV Cache (`--suite kvcache --require-cache` 15/15):** `0.276 s` cold -> **`0.014 s` warm** (**19.6x** faster, 100% cache hit).
- **Short prose E2E sweep (includes sequential prompt prefill):** `c=32` `1,740 agg`, `c=64` `2,775 agg`, `c=128` `2,998 agg`.
