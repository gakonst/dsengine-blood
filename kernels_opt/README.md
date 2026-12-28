# kernels_opt: fused SM103 kernels for DeepSeek-V4.1-Flash

Five plugins behind `abi/ds_kernel_plugin.h`. Each one does the work of several kernels in one pass over memory.

| plugin | source | what is fused |
|---|---|---|
| `libkx_mhc_norm_quant.so` | `fused_mhc_norm_quant.cu` | previous hc_post, 4-stream mix, hc_mixes + Sinkhorn, RMSNorm, FP8 activation quantization |
| `libkx_router_permute.so` | `fused_router_permute.cu` | gate GEMM, sqrt(softplus), top-6 with bias, weights, token -> expert permutation tables |
| `libkx_mxfp4_moe.so` | `fused_mxfp4_moe_cutlass.cu` | routed + shared experts; SwiGLU and quantization run in the first GEMM's epilogue |
| `libkx_csa_indexer_attn.so` | `fused_csa_indexer_attn.cu` | FP4 indexer with exact in-SM top-512, then sparse attention with overlapped decode |
| `libkx_dense_fp8.so` | `cublaslt_dense_fp8.cu` | cuBLASLt MXFP8 GEMMs with cached plans, capturable into CUDA graphs |

The MoE and attention plugins reuse the plugin kinds of `kernels/` and are drop-in replacements. The other three need new
kinds and tensor handles, listed in `include/kx_io.h`. The host does not know them yet.

## Build, check, time

    python3 gen_ninja.py && ninja          # CUTLASS=<include dir>, NVCC=<path> if not in the usual places
    ./build/test_fused build               # on the GPU: every plugin against a double-precision reference. Run this first
    ./build/bench_fused build --graph      # percent of the measured B300 ceilings, --json for one object per line
    ninja cpu_test                         # the same checks with g++ only, on the CPU emulator

Object code is compute_103a / sm_103a. Plain `-arch=sm_103a` compiles for compute_103, which has no tcgen05 instructions.

## State

- Checked on the CPU emulator: 130 checks against the reference, with random warp delays and engine latencies
  (`KX_EMU_SEED` varies them). MoE and router outputs are bit-identical for every tile and split.
- **Not run on a GPU yet, so nothing here has a measured speed.** The emulator encodes our reading of the tensor-core
  layouts, and it cannot see memory-model or timing problems. `test_fused` on a B300 is the first real test.
- To confirm there first: the 16U4_ALIGN16B weight tiles (byte count per transaction and layout), the scale atoms, the
  three-way BF16 split of hc_fn, and MMAs issued from two warps in the attention kernel.
- The attention plugin uses the dense slab layout of `kernels/include/ds_kernel_io.h`. It is not the layout in
  `core/ds_slab_layout.h`: do not join it to core plans until the two agree.
- Not implemented: the candidate-block filter of the later index layers, the image-token routing bias, 2-CTA MoE tiles.

## Knobs

`DS_MOE_TILE` (16, 64, 128, 192; 0 = by step size), `DS_MOE_PREFETCH` (weight stages prefetched into L2, default 24, 0 = off),
`DS_ROUTER_SPLIT` (blocks the experts are cut over), `DS_MHC_CLUSTERS`.
