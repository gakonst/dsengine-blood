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

### Live OpenAI HTTP/SSE (`dshost`, 8x B200, DP8+EP8, `--max-seqs 512`)

Served via `dshost` (`--gpus 0..7 --max-seqs 512 --max-seq-len 65536 --prefill-chunk 4096 --bos-expert-guard`, `118.2 / 183.4 GiB` VRAM per GPU) with DP8 rank-balanced `PrefixCache` slot allocation, per-rank `prefill_batch` packing, contiguous BF16 EP8 return, secondary-stream shared-expert overlap, strided `e % 8` expert sharding, and coarse DP8 CUDA-graph bucketing (256-entry cache).

- **Solo code continuation (`/completions`, 256t, `temperature=0`, SSE):** **439.6 tok/s** (`14.0 ms` TTFT); C ABI solo code chat `435.6 tok/s`, single-8K prefill `301.8 ms`, batched `8 x 8192` `605.9 ms` (**`108,163 tok/s`**; `16 x 8192` **`114,088 tok/s`**), `128 x 32` `42.3 ms` (**`96,785 tok/s`**), `c=256` 8K code **`153.1/u · 39,190 agg`**, `c=512` 8K code **`107.7/u · 55,116 agg`**, decode-vs-prefill max relative logit diff `5.50e-6`.
- **Correctness & 8K Prefix KV Cache (`stress/run_stress.py --suite correctness,kvcache --require-cache` — 32/32 PASS, 0 failed):** `0.343 s` cold -> **`0.014 s` warm** (**24.5x** faster, `8,168 / 8,171` cached, 12-turn conversation exact recall).
- **Live HTTP/SSE `/v1/completions` code sweep (independent `model.py` prefixes, 256 out, `temperature=0`, `ignore_eos=true`, SSE, `$62.73/hr`):**

| Concurrency | Per-user p50 (max) | Live HTTP/SSE agg | Engine decode agg | Step latency | Host ovh | $/1M output |
|---:|---:|---:|---:|---:|---:|---:|
| `c=1` | `323.4` tok/s | `316.7` tok/s | `322.5` tok/s | `11.6 ms` | `2.6 ms` | — |
| `c=8` | **`304.1`** (`368.4`) | `2,073.3` tok/s | `2,163.1` tok/s | `13.3 ms` | `6.4 ms` | `$8.40` |
| `c=32` | **`268.4`** (`314.5`) | `6,324.4` tok/s | `6,755.7` tok/s | `15.1 ms` | `14.9 ms` | `$2.76` |
| `c=64` | **`211.9`** (`269.3`) | `10,059.7` tok/s | `10,840.2` tok/s | `16.7 ms` | `21.4 ms` | `$1.73` |
| `c=128` | **`204.4`** (`258.3`) | **`15,428.2`** tok/s | `17,155.4` tok/s | `17.6 ms` | `33.7 ms` | `$1.13` |
| `c=256` | **`153.5`** (`202.1`) | **`24,766.6`** tok/s | `29,106.6` tok/s | `21.0 ms` | `58.9 ms` | **`$0.704`** |
| `c=512` | **`100.2`** (`143.1`) | **`32,602.8`** tok/s | **`40,175.4`** tok/s | `29.3 ms` | `110.3 ms` | **`$0.534`** |

- **Live HTTP/SSE prose & batched 8K cold prefill (`benches/e2e_tic_bench.py`, 0% cache, 128 out, 5/5 correctness gates):**

| Wave | Prompt tokens | Prefill tok/s | TTFT p50 / p95 | Output agg |
|---|---:|---:|---:|---:|
| `8K cold` (`c=1`) | 8,305 | 24,843 | 0.334 s / 0.334 s | 126.7 tok/s |
| `8K warm` (`c=1`, 100% hit) | 8,305 | 549,188 | 0.015 s / 0.015 s | 190.3 tok/s |
| `8K c=8` | 66,456 | **84,534** | 0.778 s / 0.786 s | 665.7 tok/s |
| `8K c=32` | 265,824 | **85,282** | 1.699 s / 3.115 s | 984.0 tok/s |
| `8K c=64` | 531,648 | **84,745** | 3.256 s / 6.269 s | 1,081.7 tok/s |
| `8K c=128` | 1,063,296 | **84,204** | 6.409 s / 12.614 s | 1,133.4 tok/s |
| Short prose `c=64` / `c=128` | 1,728 / 3,456 | 51,970 / 86,717 | 27 ms / 25 ms | **6,717** / **11,150** tok/s |
| Short prose `c=256` / `c=512` | 6,912 / 13,824 | 57,003 / 38,249 | 26 ms / 31 ms | **15,004** / **16,323** tok/s |

- **Long context (`stress/run_stress.py`, prior TP8 build `178f79c`):** 100% exact needle recall at `4K`, `8K`, `16K`, `32K`, `64K`, and `120K` tokens (`120K` TTFT `6.60 s`).
