# stress

Stress, long-context, prefix-cache and chaos tests for a running server. `run_stress.py` is an outside client: it speaks HTTP, needs only Python 3.9 and never starts or stops the server.

    python3 run_stress.py --suite all --max-ctx 28000 --soak-sec 60     # gate, about 7 minutes
    python3 run_stress.py --suite soak --soak-sec 3600                  # long soak
    python3 run_stress.py --suite kvcache --require-cache               # once the server has a prefix cache

It prints every check, writes them to `--json-out` and `--report`, and exits with 1 if one failed. [baseline_report.md](baseline_report.md) is a run on four B300s; [ctx32k_report.md](ctx32k_report.md) goes up to the length limit of that server.

| Suite | Checks |
|---|---|
| correctness | known answers alone and with 16 requests at once; greedy output repeats; streamed and plain replies agree; seeds, stop texts, Unicode, token limits |
| longctx | prompts of 4K, 8K, 16K, 28K, 64K and 128K tokens, up to `--max-ctx`, and `--max-ctx` itself |
| kvcache | repeated, edited, grown, forked and evicted prompts |
| chaos | clients that hang up, 16 mixed prompts at once, three times more requests than sequences, 126 odd or wrong requests, malformed HTTP, 200 silent connections |
| soak | mixed traffic from `--soak-c` clients, with GPU and server readings every 10 s |
| tic | speed at 1 to 16 requests, and with 8K prompts |

**Results.** FAIL is a broken promise: a wrong answer, a 5xx, a hung slot, growing memory. WARN is worth reading but a server may choose it, such as a refused optional field or a slow first token under load.

**Long context.** Each prompt hides one six-digit code in random log lines: at 10%, 50% and 90%, and with its last digit 120, 127, 128 and 140 tokens before the prompt's last token. A sliding-window layer sees 128 tokens, itself included, so 127 is the last distance inside the window. Another code straddles a 4096-token prefill chunk. A last prompt per length holds three codes and asks for 60 more numbers, which times decoding and shows whether long output stays coherent.

**Prefix cache.** The suite reads `usage.prompt_tokens_details.cached_tokens`. Without a cache its answers are still checked, but the replays then only show that the server is deterministic. With one, a grown conversation has to give the same greedy text as the same messages after eviction, and a prompt edited in the middle must not get the old answer.

**Other traffic.** Greedy text can change when requests share a step, so comparisons run one request at a time. If the server's token counter shows that someone else was active, a mismatch is a WARN.

**Soak.** Latency in the first and last third is compared only with 30 requests of a kind in each, which takes 5 to 10 minutes. Shorter runs rely on a fixed request that is timed before and after. [soak300_report.md](soak300_report.md) is a run of 5 minutes.

**A lost server.** If the server restarts or stops answering, the suite says so once, waits for it and goes on with the next suite. Do not run this next to anything that swaps the engine.

**Prompt lengths** come from the server's own token counts, so no tokenizer is needed. Prompts are random in every run, which keeps first requests cold; `--seed` repeats a run.
