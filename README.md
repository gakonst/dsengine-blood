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
