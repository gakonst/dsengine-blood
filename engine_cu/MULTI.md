# Ragged greedy decode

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

The resident and graph targets have different floating point reduction
orders. Use the same batch size when comparing greedy trajectories.
Small batches retain the resident target; larger batches use exact-row
graphs instead of bucketing by the number of misses. Batches exceeding
the internal workspace split into groups. The MTP input always includes
five positions because the noise positions attend to each other; the
proposal count controls the number of predictions verified. Set
`DS_DRAFTS=0..5` to override automatic selection. The config flag
`DS_ENGINE_NO_DRAFT` takes precedence and returns one output per row.

Eight-rank grouped MoE can cache native E2M1 tiles in addition to the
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
    python tools/bench_multi.py --reference build/reference.json --steps 48
    python tools/bench_multi.py --compare build/reference.json --steps 24
    DS_DRAFTS=5 python tools/bench_multi.py --compare build/reference.json --sweep --contexts 512 --kinds mixed --steps 12 --warmup 3
    python tools/verify_multi.py
    python tools/verify_multi.py --gpus 0,1,2,3
    python tools/verify_multi.py --no-draft

Use `DS_TIMING=1 DS_DRAFTS=0 python tools/bench_batch.py --batches 32 64 128 256 --warmup 2 --steps 4`
for group timings. This disables CUDA graph replay and synchronizes after
each operation group; those totals are not production latencies.
