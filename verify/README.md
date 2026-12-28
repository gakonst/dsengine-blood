# verify

Checks compiled kernel plugins against an FP64 reference of the model, on a GPU or on a laptop. It needs make and g++;
libcuda is opened at run time.

    make -j all
    ./build/verify_kernels --quick --impl tcgen05 ../kernels/build/libds_*.so    # after every kernel build
    ./build/verify_kernels --impl both ../kernels/build/libds_*.so               # before merging: every size, both paths
    ./build/verify_kernels --baseline ref.so fused.so                            # also reports how far fused is from ref
    make check                                                                   # no GPU: self-test, harness, faults

One JSON object per case (`max_abs_err`, `max_rel_err`, `rel_l2`, `cosine_sim`, `ulp_p99`, `result`), one per plugin, one
summary. Exit status: 0 all passed, 1 a case failed, 2 could not run. `--only TEXT` picks cases by name.

## What it covers

| Plugin kind | Cases |
|---|---|
| MXFP4 MoE | 384 experts, a rank's slice of them, no shared expert, and the release tensor shapes; T = 1 to 8192; scale codes 0 and 252; experts nobody uses (NaN scales); all tokens on the same experts; NaN and Inf tokens |
| CSA prefill, decode + SWA | layer 20 (pack, indexer, top-512, attention) and layer 21 reading layer 20's rows; T = 1 to 8192; decode at every edge of the 128-row window; mixed chunks; row compaction; ring rebuild after a prefix hit; draft verify and rollback |
| mHC + norm + quant | with and without a sublayer output, in place, zero and tiny streams (eps = 1e-20) |
| Router + permutation | exact ties, all three permutation tables |
| Dense FP8 GEMM | wq_a, wq_b, wkv, wo_b shapes |

In every family the same token must give the same row in every batch it appears in (`batch_diff_rows` counts rows that
are not bit-identical; a relative difference above 1e-4 fails). Buffers have guard bytes, scratch starts as NaN, and slots a
kernel must not read hold bytes that decode to huge values.

`oracle.h` also has the ops no plugin has yet: the compressor, RoPE, `wo_a` and whole layers 20 and 21.

## Why a PASS means something

- `selftest` checks the oracle against properties: exhaustive format round trips, prefill equal to token-by-token decode.
- `check_faults.sh` breaks the plain FP32 plugins (`unfused_plugin.cpp`) in 41 ways, one at a time. Each must be caught.
- `blood/` implements the formats, routing, attention and ring rules a second time and agrees with the C++ (`make blood`).

## Limits

- Emulator builds check our reading of the tensor-core layouts, not the hardware. Only a run on the GPU does that.
- Steps larger than about 100 tokens compare a sample of rows, except MoE and the router, which compare all of them.
- Host and emulator builds skip the slowest sizes unless given `--deep`. On a GPU, `--impl ref` stops at T = 1024 for the
  release-shape MoE for the same reason.
- KV, index and ring rows are laid out as `kernels/include/ds_kernel_io.h` documents, not as `core/ds_slab_layout.h` does.
- Tolerances: 1.5e-3 for FP32 attention, 2^-7 where softmax weights or the residual stream pass through BF16, 4e-3 for
  MoE, 1e-5 for routing weights.
