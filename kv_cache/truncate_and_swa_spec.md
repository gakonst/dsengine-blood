# Cutting a sequence back: ds_engine_seq_truncate

    int32_t ds_engine_seq_truncate(ds_engine *engine, int32_t seq, int32_t new_len);

It cuts a sequence back to a prefix, so that a prompt with the same start goes on from there instead of being computed again. It returns the length kept, at most new_len and possibly less, or a negative code. The caller appends whatever is missing. The symbol is optional: the ABI version stays 1, and the host looks it up with dlsym.

## Apply

    kv_cache/apply.py --check      # says whether every line it needs is there; writes nothing
    kv_cache/apply.py && make -C engine_cu -j

This copies truncate_patch.cu to engine_cu/truncate.cu and makes six small edits in engine.h, forward.cu, ds_engine.h and the Makefile. If a line has moved it changes nothing and names the line.

## Why it is needed

The chat template leaves the reasoning of earlier turns out. After a reply a sequence holds

    ... <Assistant> <think> reasoning </think> answer

and the next prompt has

    ... <Assistant> </think> answer <EOS> <User> ...

They part one token before the end of the old prompt. So with reasoning on, which is the default, the next turn of a chat is never a continuation of what the sequence holds. Neither is the same prompt sent twice, since a reply follows it. Without this call the host can reuse only chats with reasoning off, chats that send the reasoning back with tools, and token-id prompts that go on from a reply.

## What a sequence keeps

| State | Layout | After a cut to L |
|---|---|---|
| hist | one id per token, for the n-gram tables | shorten it |
| comp, keys at layers 2, 8, 14 | row p / 2 for each complete pair of positions | rows below L / 2 are right if L is even |
| comp, keys at layer 20 and up | row p | right |
| comp_state | the first half of a pair that is not complete | not needed at an even L |
| win, in every layer | ring of max_batch_tokens + 128 rounded up to a power of two (8192 rows by default); row p % ring | right while p + ring has not been written |

Rows from L on are left as they are. Nothing reads them before they are written again, because every reader stops at its own position.

So there are two rules.

1. **Even lengths only.** An odd L would need the raw first half of its last pair, which is gone. L is rounded down.
2. **The 128 window rows before L must still be in the ring.** lo is the lowest position that is. Each batch that ends at position e raises it to e - ring. Within about 8000 tokens of the longest point reached, a cut costs nothing at all.

## Going back further

Copies of the window, 128 rows of every layer, are kept on each GPU in slots per sequence:

- slot k holds the window before position 4096 k. It is written when a batch passes that position.
- slot 0 holds the window two or three positions before the end of the latest prefill batch of 64 or more tokens. A long reasoning reply pushes the end of its prompt out of the ring, and that is just where the next turn has to go back to.

A cut beyond the ring takes the highest copy at or below L, puts it back into the ring, and returns that position. The caller computes at most 4096 tokens again.

**A copy never goes stale.** Slot k is valid whenever 4096 k <= length: a sequence can only grow past a position by a batch that writes the slot again. This holds for drafted tokens that are taken back as well. Slot 0 is dropped by a cut below it, by a batch that starts below it, and by a batch that starts at 0. ds_engine_seq_reset needs no change.

**A copy is never taken too late.** A batch spans at most max_batch_tokens positions of a sequence, and the ring has 128 more than that.

| Cost | At 8 sequences of 160 Ki tokens |
|---|---|
| Memory per GPU | 5.2 MB per copy (40 layers), 1 + max_seq_len / 4096 copies per sequence: 1.7 GB |
| Time | one kernel per copy; nothing for a decode step that passes no multiple of 4096 |

Layers are taken from Rank::win, so the windows of the draft layers are included once they are allocated. Any other state per sequence, such as a cache of speculated rows, has to be dropped by ds_engine::truncate as well as by a reset. apply.py stops when ds_engine_seq_reset clears more than hist, so that this is not forgotten.

## Tests

test_truncate.cpp builds one sequence by writing up to 15000 tokens too far and cutting back, and another without, then appends the same tokens to both and compares the logits. On the published engine, all 40 layers on 4 GPUs, **28 of 28 cases are bit-identical**: around one window, at odd lengths, across the end of the ring, past it, onto a copy, after replies of 50 and 8300 tokens, in sequences of 20000 tokens, and after random mixes of cuts and appends. With the line that puts a copy back removed, the five cases that go past the ring onto a copy fail with relative differences from 0.14 to 1.3, so the test does see a wrong window.

**Compute at least two tokens after a cut.** The published engine sends a prefill of one token through the single-token kernel, which rounds differently from a batch: 9000 tokens at once and as 8999 + 1 differ by 0.06 in the logits, with no cut involved. Splits into larger parts are bit-identical. The host therefore keeps at most all but two tokens of a prompt, and a cached prompt gets the same greedy reply as the first time.

Most of the time to the first token after a hit is this small prefill: 33 to 40 ms for two tokens on the batched path, against 6 ms for one on the single-token kernel. Sending short prefills through the fast path would cut it, at the price of small rounding differences between a cached and an uncached prompt.

A cached prefix written by decode steps is not bit-identical to the same tokens computed by prefill, because the two paths round differently. That is so for any continuation of a reply and has nothing to do with cuts.

## Effect through HTTP

bench_prefix.py against dshost with the published engine and this patch, 4 GPUs, greedy, 64-token replies. Other work shared the GPUs in some runs, so the times are rough.

| Prompt | First time | Cached | Reused |
|---|---|---|---|
| 8904 tokens, sent again 10 times | 1.6 s to the first token | 38 ms (median) | 8902 tokens, 10 of 10 times, same reply |
| 121758 tokens, sent again 3 times | 36 s | 44 ms (median) | 121756 tokens, 3 of 3 times, same reply |
| Chat of 4300 tokens, reasoning on, turns 2 to 4 | 0.8 s | 44 to 124 ms | all of the previous prompt but 2 or 3 tokens |
