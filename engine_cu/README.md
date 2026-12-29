# engine_cu

DeepSeek-V4.1-Flash-1214 in C++ and CUDA: `libds_engine.so`, driven through the C ABI in [ds_engine.h](ds_engine.h). It depends only on the CUDA runtime.

    python3 -m venv .venv && .venv/bin/pip install numpy sympy tokenizers==0.22.2   # tools only
    make                                  # libds_engine.so and ds_probe
    .venv/bin/python tools/probe.py       # three prompts, greedy
    tools/test.sh                         # end-to-end checks on real weights

The weights are split evenly over 1, 2, 4 or 8 GPUs. Attention heads, output groups and the shared expert are tensor-parallel. Eight GPUs each own 48 complete routed experts; smaller groups split every expert across ranks. All 40 layers with the n-gram tables need 4 GPUs and use about 135 GB of each at the default capacities. GPUs read and write each other's memory directly, so peer access is required.

| File | Contents |
|---|---|
| weights.cu | memory-maps the checkpoint, slices it, reorders it on the GPU into the layout in common.h |
| forward.cu | the batched forward pass (prefill, multi-sequence decode), construction, C ABI |
| ops_*.cu | its kernels |
| decode.cu | single-token decode: one kernel per GPU runs all layers, synchronising on the GPU |
| cli_probe.cpp | ds_probe, which loads the library with dlopen |
| tools/ref_check.py | compares each layer with the checkpoint's own inference/model.py (needs torch) |
| tools/gen_tables.py | regenerates tables/ |

## Agreement with the reference

`ref_check.py --reseed --wide-experts` runs each reference layer on the engine's own input. On a 9-token prompt all 40 layers choose the same experts. 73% of the 360 layer outputs match within 0.05%; the rest, up to 1.8% off, are last-bit bf16 differences that FP8 rounding enlarges. Two deliberate differences: expert outputs are summed in fp32 instead of being rounded to bf16 one by one, and index scores are fp32, so ties can resolve differently.

Results are not bit-identical across GPU counts, or between the two decode paths. After eight layers their logits differ by 5-15% in relative norm, the same spread as between GPU counts, so near-tied tokens can differ.

## bos_expert_guard

The released 1214 weights can collapse on short prompts: some early tokens are routed to experts that normally serve only BOS, and greedy output breaks ("How can\n can I"). The reference implementation does the same. Setting `bos_expert_guard` hides those 22 experts from every other token. It is off by default because it departs from the reference; turn it on for serving.

## Limits

- Text only. The vision encoder and the DSpark draft layers are not loaded.
- Batches of more than one sequence use the batched path, which is several times slower per step than the fused one.
- Compressed KV and window KV are kept as bf16 after their FP4 or FP8 round trip, not packed.
