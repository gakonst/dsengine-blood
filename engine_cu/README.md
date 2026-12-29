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
| step.cu | resident decode for small batches (up to 32 rows): one kernel per GPU runs all layers, synchronising on the GPU |
| draft.cu | DSpark conditioning, Markov selection and speculative verification |
| cli_probe.cpp | ds_probe, which loads the library with dlopen |
| tools/ref_check.py | compares each layer with the checkpoint's own inference/model.py (needs torch) |
| tools/gen_tables.py | regenerates tables/ |

## Agreement with the reference

`ref_check.py --reseed --wide-experts` runs each reference layer on the engine's own input. On a 9-token prompt all 40 layers choose the same experts. 73% of the 360 layer outputs match within 0.05%; the rest, up to 1.8% off, are last-bit bf16 differences that FP8 rounding enlarges. Two deliberate differences: expert outputs are summed in fp32 instead of being rounded to bf16 one by one, and index scores are fp32, so ties can resolve differently.

Results are not bit-identical across GPU counts, or between prefill and resident decode. After eight layers their logits differ by 5-15% in relative norm, the same spread as between GPU counts, so near-tied tokens can differ.

## bos_expert_guard

The released 1214 weights can collapse on short prompts: some early tokens are routed to experts that normally serve only BOS, and greedy output breaks ("How can\n can I"). The reference implementation does the same. Setting `bos_expert_guard` hides those 22 experts from every other token. It is off by default because it departs from the reference; turn it on for serving.

## Batched and speculative decode

The default resident cutoff is eight requests (`DS_RESIDENT_MAX=1..32`).
Larger batches replay per-rank CUDA graphs. Each rank keeps the 16 most
recent shapes; changing tokens, sequence IDs, positions or requesting
logits does not require a new graph. A new row count or index grid can
pay a first-call capture cost. `DS_NO_GRAPH=1` forces eager execution.
`DS_TIMING=1` also disables capture and synchronizes between operations,
so its totals are not replay latencies.

DSpark uses the checkpoint's three MTP layers. Each request's five
temporary noise positions attend to one another and to the committed
target window. With grouped experts enabled, large batches pack all
misses that fit the workspace into one draft and one causal target
verification. A hit only advances state when the caller presents the
predicted input. A different input, reset or truncation discards pending
predictions. Requests for full logits always run the target directly.

Auto proposes five tokens at concurrency one and three at two. Larger
batches try three when the streams are aligned (same length, recent
suffix and input); unrelated continuations run the target directly.
This API consumes one token per request per call. If any request misses,
a target pass is still necessary, so heterogeneous batches can slow down
even with high per-token acceptance.

`DS_DRAFTS=0` disables speculation. `DS_DRAFTS=1..5` forces a proposal
count; `DS_ENGINE_NO_DRAFT` takes precedence. `DS_DRAFT_TRACE=1` prints
cache hits and proposed width per speculative call. For real-weight
validation, including changing slot order, rejection and rollback:

    python tools/verify_step.py --gpus 0,1,2,3,4,5,6,7 --wide --long --max-seq-len 33024 --chunk 8192
    DS_DRAFTS=3 python tools/verify_step.py --gpus 0,1,2,3,4,5,6,7 --wide

For mixed code and prose throughput at 512 and 8192 tokens, run the
same corpus in both modes and compare greedy digests. The default sweep
uses 256 slots and 3968-token prefill chunks. Use a separate, low-slot
configuration for large single-request prefill chunks.

    DS_DRAFTS=0 python tools/bench_batch.py
    python tools/bench_batch.py

## Limits

- Text only. The vision encoder is not loaded.
- Compressed KV and window KV are kept as bf16 after their FP4 or FP8 round trip, not packed.
