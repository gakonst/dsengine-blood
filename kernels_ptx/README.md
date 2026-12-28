# Kernels below CUDA C++

PTX (or C++ that is mostly inline PTX) assembled by `ptxas`, audited as SASS, and loaded into a running engine with `cuModuleLoadData`. Weights stay in HBM across reloads.

| Source | Entries | What it does |
| --- | --- | --- |
| `mxfp4_decode_gemv.ptx` | `mxfp4_gemv_k5120`, `mxfp4_gemv_k2304` | One token on one MXFP4 expert: weights streamed through shared memory, decoded in registers |
| `tcgen05_mxf4_cluster.cu` | `mxf4_glu_cluster`, `mxf4_down_cluster` | Up to 256 tokens per expert on SM pairs, GLU and act-quant fused |
| | `mxf4_glu_decode`, `mxf4_down_decode` | The same for up to 128 tokens per expert on single SMs, limited by HBM |
| `fused_mhc_rmsnorm_fp8.ptx` | `mhc_collapse_rmsnorm_fp8`, `mhc_expand` | Hyper-connection collapse + RMSNorm + FP8 quant, and expand |
| `nvlink_p2p_push.cu` | `p2p_push`, `p2p_pop`, `p2p_pingpong` | GPU-to-GPU ring, no host between messages |

```
CUDA_HOME=/usr/local/cuda ./build_ptx.sh        # build/*.cubin, build/audit.json; fails on any spill
python3 check.py                                # FP64 comparison on the PTX interpreter, no GPU
python3 check.py --gpu --bench                  # the same cases on the GPU, then timings
AUDIT=0 PTXAS_FLAGS="-e mxfp4_gemv_k5120" ./build_ptx.sh mxfp4_decode_gemv   # edit loop, one entry
```

Loader, for C or an FFI: `ptx_loader.h`. Its test needs no GPU; the commands are at the top of `test_loader.c`.

## Things worth knowing

- `.L2::evict_first` on a load or store is legal only for 256-bit accesses (`.v8.b32`, `.v4.b64`). For narrower ones, make a policy with `createpolicy` and pass it with `.L2::cache_hint`; the GEMV does this for its 128-bit loads.
- TMA type `b4x16_p64` pads packed FP4 to 8-bit containers in hardware. Its completion counts packed bytes; expecting the padded count hangs the barrier.
- An `mxf8f6f4` MMA takes about the same time for any width of B, so the wide side (weights) goes there. `M = 64` is an illegal instruction for it on one SM.
- `M = 128` with `cta_group::2` splits B: rows 128 and up land in lanes 64..127, and those lanes look up B's scales in their own rows of tensor memory.
- Tensor-core commits, barrier waits and scale copies add to MMA time instead of overlapping with it. Fewer, larger stages beat many small ones.
- `cuModuleLoadData` waits for running kernels. Loading a kernel while another one spins until it runs is a deadlock: load both sides of `p2p_*` first.
- Time with random data, and for more than a second. On constant bytes or in a short burst the GPU stays under its power cap at a clock it cannot hold.
- `griddepcontrol` does nothing unless the dependent kernel is launched with `overlap = 1` in `ptx_launch`.
- The interpreter checks arithmetic, addressing and synchronization. It cannot check speed or the hardware memory model, and it shares the author's reading of the PTX manual. Pass `--gpu` before trusting a kernel.
- "model" figures in the audit are instruction counts turned into a bandwidth ceiling. They are not measurements.
