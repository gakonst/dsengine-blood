# kernels

Hot-swappable CUDA kernels for DeepSeek-V4.1-Flash on SM100 / SM103, and a benchmark that checks each one against a NumPy
oracle before it times it. No CUTLASS, no deep-learning framework, no serving engine: CUDA 12.9+, ninja, g++ and NumPy.

**Status.** Both code paths build for sm_103a. On the CPU emulator both match the oracle on synthetic data and on real
layer 20 / 21 weights. The emulator encodes our reading of the tcgen05 layouts and says nothing about speed, so treat
the tcgen05 path as unproven on a GPU until bench_layer.py passes there.

| plugin | does |
|---|---|
| libds_csa_prefill.so | packs FP4 latents and index keys, FP4 indexer, exact top-k, sparse attention (128-token window + 512 compressed rows) |
| libds_mxfp4_moe.so | 384 MXFP4 experts top-6 + the shared FP8 expert: act_quant, routing, grouped GEMMs, SwiGLU, combine |
| libds_decode_kv_swa.so | decode attention over the SWA ring and the FP4 slab, prefix-cache ring rehydration, draft verification |

## Run

    python3 gen_ninja.py && ninja        # one .so per kernel, built in parallel, single architecture
    ./bench_layer.sh quick               # synthetic, no checkpoint
    ./bench_layer.sh                     # real weights from DS_WEIGHTS_DIR
    ./bench_layer.sh watch l20_csa       # edit a source file: rebuild, reload, check, time; weights stay on the GPU
    ./bench_layer.sh selftest            # CPU only

SM_ARCH=100a builds for B200. The build passes -gencode arch=compute_103a,code=sm_103a: plain -arch=sm_103a emits
compute_103 PTX, in which the assembler rejects every tcgen05 instruction.

Each line of the report gives the median, p10 and p90 of CUDA-event timings with L2 flushed before every run, the
percentage of the ceiling (nominal peak, and rates measured on a B300), and the change since the last passing run
(baselines/last.json).

| ceiling | nominal | measured |
|---|---:|---:|
| HBM | 8.0 TB/s | 6.574 TB/s |
| BF16 | 2.25 PFLOPS | 2.173 PFLOPS |
| MXFP8 (also MXFP4 weights x FP8 activations) | 4.5 PFLOPS | 4.055 PFLOPS |
| FP4 (measured with an NVFP4 GEMM) | 13.5 PFLOPS | 7.809 PFLOPS |

## Two implementations

DS_IMPL is read when a plugin loads.

- **ref** (default): portable CUDA C++. Correct and slow; it is the on-GPU reference.
- **tcgen05**: tensor cores through inline PTX (src/sm100_tc.cuh).
  - Attention: kind::f16. The KV tile is the M side of both products, so QK and PV run as M = 128, N = 64 heads.
  - Indexer: kind::mxf4, one 128-key tile against 4 queries x 32 heads.
  - MoE: kind::mxf8f6f4. The weights are the M side and tokens the N side (16, 64 or 128: DS_MOE_TILE). DS_MOE_GRID sets
    the number of persistent blocks.

Loads go through ordinary 16-byte reads, not TMA. That is the first thing to change if HBM throughput falls short.

## Calling a plugin

The ABI is ../abi/ds_kernel_plugin.h. DsBatchPlan has no activation pointers, so runtime tensors travel in the weight
array under the kinds in include/ds_kernel_io.h (>= 0x100). Rules a host must follow:

- **Prefix hits.** The SWA ring cannot be rebuilt from the compressed KV: window rows are each layer's own projection.
  The prefix cache has to keep the last 128 FP8 window rows per layer. Pass them as DS_IO_SWA_CKPT and set the
  sequence's bit in swa_reinit_mask, or attention reads the previous request's rows.
- **Ring size.** At least 128 + draft_k rows, so rejected drafts can be rolled back.
- **Consumer layers in prefill.** Layer L (21 to 39) needs the prompt's last 1 + 127 x (40 - L) rows, not only the rows
  whose logits are wanted. DS_IO_QUERY_INDEX maps those rows to layer 20's top-k.
- **Blocks** are 1-based; block 0 means empty.
- **Scratch.** A plugin that needs more returns DS_ERR_SCRATCH_TOO_SMALL and prints the size.

## CPU emulator

ninja cpu_test compiles the same .cu files with g++. Every CUDA thread is a fiber, and tcgen05 calls run on an emulated
tensor memory that decodes the real descriptors. MMAs run only when somebody waits for them, so a missing wait fails.
