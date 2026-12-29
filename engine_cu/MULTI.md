# Batched prefill and ragged greedy decode

The optional ABI v1 symbol `ds_engine_prefill_batch` appends independent
prompts. Pass n distinct sequence IDs, an array of n token pointers and
n positive lengths. Either output can be null. Otherwise the caller owns
n next-token IDs and/or n contiguous full vocabulary rows, in input order.
Argument, token-range and capacity checks cover the entire batch before
any sequence is changed. Appending starts at each current length, not at
position zero. Use `ds_engine_seq_reset` for a new request.

## Eight-rank mode

By default on eight GPUs, sequence s belongs to rank s % 8, slot s / 8.
Distribute active slots across ranks for throughput. The prefill chunk
limit applies to **each** rank. Requests on one rank pack into a chunk;
other ranks can simultaneously fill their own chunks. Single-request
prefill uses just one attention rank. Set `DS_DP_ATTN=0` before engine
creation for the original tensor-parallel path. Smaller GPU counts always
use that path.

Attention, the shared expert, and the vocabulary head are local. All ranks
participate in routed experts, even when they own no requests. Each sender
pushes an FP8 row only once per selected rank. A first tagged device fence
publishes the inboxes, and a second publishes the FP32 partials returned to
the owners. The two fences also order reuse of the opposite buffer. No CPU
route exchange is needed. Native FP4 tiles replace the temporary expert
fragments after loading. The MTP layers use the same partition, and Markov
correction runs on the owning GPU. Decode graphs are cached per rank by
local rows, visibility bound and total routed rows; the per-rank offsets
are device inputs, not baked into the graph.

## Greedy decode

Look up `ds_engine_decode_step_multi` as an optional symbol. It does not
change ABI version 1 or any public struct. Use the one-token API when
logits are needed. Calls on a given engine must be serialized.

For a batch of distinct sequence IDs, provide one input token per row, an
output matrix of shape `[n, max_out_per_seq]`, and an array of n counts.
Pass a positive stride (six accommodates the full draft). On success,
for each row independently:

1. Consume only the first `out_counts[i]` outputs. The other columns are
   unspecified. The input and all but the last output have entered the
   cache. The length grew by exactly the count.
2. Pass the **last output** as the next input. Do not feed the prefix
   again. With a stride of one, this is ordinary greedy decode.
3. The engine does not apply application stop rules. If a stop token
   appears before the end of a row, reset that sequence before reuse, or
   truncate to the desired prefix and refill any suffix the cache dropped.

Every row has at least one output, limited by its own remaining capacity.
A full sequence rejects the entire call before any sequence changes.
Argument errors likewise do not advance the batch. The stats token count
includes all committed inputs, not the number of calls.

The target writes the MTP conditioning window for each verification row.
Only committed positions are visible to the next proposal. Rejected rows
do not evict a live window: the ring reserves five extra positions. For
an odd committed length the last half-pair is promoted from the exact
verified offset. Checkpoint boundaries are evaluated on committed rows
only. No additional target pass is needed to resume a rejected stream.

In tensor-parallel mode the resident and graph targets have different floating point reduction
orders. Use the same batch size when comparing greedy trajectories.
Small batches retain the resident target; larger batches use exact-row
graphs instead of bucketing by the number of misses. Batches exceeding
the internal workspace split into groups. The MTP input always includes
five positions because the noise positions attend to each other; the
proposal count controls the number of predictions verified. Set
`DS_DRAFTS=0..5` to override automatic selection. The config flag
`DS_ENGINE_NO_DRAFT` takes precedence and returns one output per row.

In eight-rank tensor-parallel mode grouped MoE can cache native E2M1 tiles in addition to the
resident fragments. This requires about 36 GB per GPU for the target.
If the post-cache memory budget is insufficient, or with
`DS_NO_STREAM_MOE=1`, it uses the fragment expansion path.

## Reproduction

Run from engine_cu with Python and tokenizers installed. Both benchmark
passes must use the same source files, GPU list, prompts and batch sizes.
The first saves full one-token reference rows. The second checks every
overlapping token and reports the number checked and the mismatch count.
Throughput includes the host loop and counts only returned tokens after
warmup, with no EOS stopping. Mixed uses alternating code and prose
prefixes; code uses independent offsets into the model source.

    make -j16
    python tools/verify_prefill.py
    python tools/bench_multi.py --batch-prefill --reference build/control.json --steps 78 --warmup 6
    python tools/bench_multi.py --batch-prefill --compare build/control.json --steps 10 --warmup 4
    python tools/bench_multi.py --reference build/reference.json --steps 48
    python tools/bench_multi.py --compare build/reference.json --steps 24
    DS_DRAFTS=5 python tools/bench_multi.py --compare build/reference.json --sweep --contexts 512 --kinds mixed --steps 12 --warmup 3
    python tools/verify_multi.py
    python tools/verify_multi.py --gpus 0,1,2,3
    python tools/verify_multi.py --no-draft

Use `DS_TIMING=1 DS_DRAFTS=0 python tools/bench_batch.py --batches 32 64 128 256 --warmup 2 --steps 4`
for group timings. This disables CUDA graph replay and synchronizes after
each operation group; those totals are not production latencies.

## Eight B200s: engine benchmark

At `0bc56c6`, with all 48 shards, the BOS guard, CUDA 13.3 and 4096 tokens
per rank per chunk. Each cell is **tokens/s per user / tokens/s on the node**.
32 timed multi-token calls after six warmups. These are engine rates, not
HTTP client rates. The one-token control used 228 calls per row; all
651455 returned predictions including warmup matched. Mixed alternates
code and prose, starting with code, so the two solo prompts are identical.

| c | 512 mixed | 512 code | 8192 mixed | 8192 code |
|---:|---:|---:|---:|---:|
| 1 | 326.96 / 327.0 | 328.35 / 328.3 | 351.03 / 351.0 | 350.39 / 350.4 |
| 4 | 251.73 / 1006.9 | 282.67 / 1130.7 | 311.89 / 1247.6 | 282.68 / 1130.7 |
| 8 | 231.31 / 1850.5 | 283.19 / 2265.6 | 294.31 / 2354.5 | 269.18 / 2153.4 |
| 16 | 229.39 / 3670.2 | 260.32 / 4165.1 | 265.57 / 4249.2 | 255.69 / 4091.0 |
| 32 | 218.15 / 6980.7 | 246.35 / 7883.2 | 246.44 / 7886.1 | 233.74 / 7479.7 |
| 64 | 193.51 / 12384.8 | 216.44 / 13852.0 | 218.59 / 13990.0 | 210.03 / 13441.7 |
| 128 | 169.17 / 21654.0 | 193.59 / 24779.5 | 196.24 / 25118.3 | 188.76 / 24161.3 |
| 256 | 131.24 / 33596.8 | 147.71 / 37814.0 | 149.99 / 38397.5 | 143.22 / 36664.9 |
| 512 | 93.27 / 47752.0 | 104.08 / 53289.0 | 106.81 / 54687.0 | 100.96 / 51689.6 |

Warm prefill medians over three calls without returning logits:
8 × 8192 in 652.87 ms (100381 tokens/s), and 128 × 32 in 45.68 ms.
The full-logit checks compared every value against serial appends. A single
8192-token prompt took 349.70 ms on the independent verification workload;
spread requests across owners to benefit from data parallelism.

Reproduce from this directory, using the same source revision for both passes:

    python tools/verify_prefill.py --chunk 4096
    opts="--batch-prefill --chunk 4096 --batches 1 4 8 16 32 64 128 256 512 --contexts 512 8192 --kinds mixed code --warmup 6"
    python tools/bench_multi.py $opts --steps 222 --reference build/full.json
    python tools/bench_multi.py $opts --steps 32 --compare build/full.json
