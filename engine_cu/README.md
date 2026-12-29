# engine_cu

DeepSeek-V4.1-Flash-1214 in C++ and CUDA: `libds_engine.so`, driven through the C ABI in [ds_engine.h](ds_engine.h). The build uses cuBLASLt for prefill when available; decode uses raw CUDA.

    python3 -m venv .venv && .venv/bin/pip install numpy sympy tokenizers==0.22.2   # tools only
    make                                  # libds_engine.so and ds_probe
    .venv/bin/python tools/probe.py       # three prompts, greedy
    tools/test.sh                         # end-to-end checks on real weights

The weights are split evenly over 1, 2, 4 or 8 GPUs. Attention heads, output groups and the shared expert are tensor-parallel. Eight GPUs each own 48 complete routed experts; smaller groups split every expert across ranks. All 40 layers with the n-gram tables need 4 GPUs and use about 135 GB of each at the default capacities. GPUs read and write each other's memory directly, so peer access is required.

| File | Contents |
|---|---|
| weights.cu | memory-maps the checkpoint, slices it, reorders it on the GPU into the layout in common.h |
| forward.cu | the batched forward pass (prefill, decode dispatch), construction, C ABI |
| ops_*.cu | its kernels |
| step.cu | resident decode for 1–32 tokens: one kernel per GPU runs all layers, synchronising on the GPU |
| draft.cu | DSpark conditioning, Markov selection and speculative verification |
| cli_probe.cpp | ds_probe, which loads the library with dlopen |
| tools/ref_check.py | compares each layer with the checkpoint's own inference/model.py (needs torch) |
| tools/gen_tables.py | regenerates tables/ |

## Agreement with the reference

`ref_check.py --reseed --wide-experts` runs each reference layer on the engine's own input. On a 9-token prompt all 40 layers choose the same experts. 73% of the 360 layer outputs match within 0.05%; the rest, up to 1.8% off, are last-bit bf16 differences that FP8 rounding enlarges. Two deliberate differences: expert outputs are summed in fp32 instead of being rounded to bf16 one by one, and index scores are fp32, so ties can resolve differently.

Results are not bit-identical across GPU counts, or between prefill and resident decode. After eight layers their logits differ by 5-15% in relative norm, the same spread as between GPU counts, so near-tied tokens can differ.

## bos_expert_guard

The released 1214 weights can collapse on short prompts: some early tokens are routed to experts that normally serve only BOS, and greedy output breaks ("How can\n can I"). The reference implementation does the same. Setting `bos_expert_guard` hides those 22 experts from every other token. It is off by default because it departs from the reference; turn it on for serving.

## Speculative decode

Full-model text engines use the checkpoint's three DSpark stages. The five
draft positions attend to the target window and to one another; the target
then verifies the proposed continuation causally in one resident grid.
Only an input actually presented to the C ABI advances the sequence.
A rejected continuation, reset or truncate discards pending predictions.
Requests for full logits run the target directly.

The default is five proposals at concurrency one, three at two and none
above that. `DS_DRAFTS=0` disables the draft head, and `DS_DRAFTS=1` through
`5` force the proposal count. The `DS_ENGINE_NO_DRAFT` config flag takes
precedence over the environment. To compare both policies on real weights:

    python tools/verify_step.py --gpus 0,1,2,3,4,5,6,7 --bench --long --max-seq-len 131072 --chunk 8192

## Limits

- Text only. The vision encoder is not loaded.
- Compressed KV and window KV are kept as bf16 after their FP4 or FP8 round trip, not packed.
