# Stress results

`run_stress.py --suite all --max-ctx 28000 --soak-sec 60 --json-out /data/bench/stress_baseline.json --report baseline_report.md`, 2026-12-29 00:57 UTC. Server: 16 sequences of 32768 tokens.

| Suite | Passed | Failed | Warnings | Seconds |
|---|---:|---:|---:|---:|
| correctness | 15 | 0 | 0 | 12 |
| longctx | 12 | 0 | 0 | 123 |
| kvcache | 14 | 0 | 1 | 70 |
| chaos | 27 | 0 | 5 | 52 |
| soak | 8 | 0 | 0 | 67 |
| tic | 8 | 0 | 0 | 54 |

## Warnings

- **kvcache: prefix_cache_works**: cold TTFT 1.388s, warm 1.388s (1.0x), cached_tokens not reported
- **chaos: short_prompts_not_starved**: worst TTFT of a 200-token prompt behind long ones is 20.53s
- **chaos: stream_during_prefill**: longest pause between tokens 786 ms while a 16391-token prompt was read, 6 ms without one
- **chaos: fuzz: developer role**: expected 2xx, got 400: '{"error": {"message": "unknown role \\"developer\\"", "type": "invalid_request_error"}}'
- **chaos: fuzz: 2 MB of text**: 413, but not as a JSON error: 'Content Too Large\n'
- **chaos: fuzz: 20 MB of text**: 413, but not as a JSON error: 'Content Too Large\n'

## Long context, one needle

| tokens | needle | found | ttft_s | prefill_tok_s | cached | said | wanted |
|---|---|---|---|---|---|---|---|
| 4069 | 10% | yes | 0.674 | 6041 | - | 415103 | 415103 |
| 4067 | 50% | yes | 0.673 | 6040 | - | 775706 | 775706 |
| 4069 | 90% | yes | 0.674 | 6041 | - | 116899 | 116899 |
| 4084 | 120 from end | yes | 0.675 | 6046 | - | 259183 | 259183 |
| 4092 | 127 from end | yes | 0.677 | 6044 | - | 575715 | 575715 |
| 4092 | 128 from end | yes | 0.677 | 6048 | - | 373588 | 373588 |
| 4089 | 140 from end | yes | 0.676 | 6048 | - | 842322 | 842322 |
| 8161 | 10% | yes | 1.385 | 5893 | - | 689237 | 689237 |
| 8161 | 50% | yes | 1.386 | 5888 | - | 376313 | 376313 |
| 8161 | 90% | yes | 1.386 | 5890 | - | 439973 | 439973 |
| 8180 | 120 from end | yes | 1.387 | 5896 | - | 153309 | 153309 |
| 8187 | 127 from end | yes | 1.389 | 5896 | - | 886991 | 886991 |
| 8188 | 128 from end | yes | 1.389 | 5893 | - | 838649 | 838649 |
| 8184 | 140 from end | yes | 1.389 | 5892 | - | 371651 | 371651 |
| 8150 | across token 4096 | yes | 1.384 | 5889 | - | 526549 | 526549 |
| 16353 | 10% | yes | 2.911 | 5619 | - | 353159 | 353159 |
| 16353 | 50% | yes | 2.913 | 5614 | - | 565380 | 565380 |
| 16355 | 90% | yes | 2.91 | 5620 | - | 693628 | 693628 |
| 16372 | 120 from end | yes | 2.913 | 5620 | - | 914693 | 914693 |
| 16380 | 127 from end | yes | 2.915 | 5619 | - | 929569 | 929569 |
| 16381 | 128 from end | yes | 2.914 | 5622 | - | 634630 | 634630 |
| 16377 | 140 from end | yes | 2.915 | 5618 | - | 102112 | 102112 |
| 16342 | across token 12288 | yes | 2.91 | 5616 | - | 415048 | 415048 |
| 27985 | 10% | yes | 5.326 | 5255 | - | 115707 | 115707 |
| 27969 | 50% | yes | 5.327 | 5251 | - | 753806 | 753806 |
| 27985 | 90% | yes | 5.327 | 5254 | - | 149734 | 149734 |
| 27989 | 120 from end | yes | 5.327 | 5254 | - | 959512 | 959512 |
| 27995 | 127 from end | yes | 5.328 | 5255 | - | 514712 | 514712 |
| 27997 | 128 from end | yes | 5.327 | 5255 | - | 302655 | 302655 |
| 27994 | 140 from end | yes | 5.326 | 5256 | - | 515632 | 515632 |
| 27958 | across token 24576 | yes | 5.322 | 5253 | - | 364351 | 364351 |

## Long context, speed

| tokens | ttft_s | prefill_tok_s | decode_tok_s | itl_p50_ms | itl_max_ms | out_tokens |
|---|---|---|---|---|---|---|
| 4047 | 0.672 | 6023 | 157.4 | 6.4 | 6.5 | 129 |
| 8145 | 1.387 | 5872 | 152.6 | 6.6 | 6.7 | 129 |
| 16333 | 2.913 | 5606 | 141.8 | 7.12 | 7.2 | 129 |
| 27921 | 5.323 | 5245 | 130.4 | 7.73 | 7.8 | 129 |

## 8K prompt ten times

| run | tokens | cached | ttft_s | decode_tok_s | found |
|---|---|---|---|---|---|
| 1 | 8171 | - | 1.388 | 151.4 | yes |
| 2 | 8171 | - | 1.388 | 151.4 | yes |
| 3 | 8171 | - | 1.388 | 151.5 | yes |
| 4 | 8171 | - | 1.388 | 151.4 | yes |
| 5 | 8171 | - | 1.388 | 151.4 | yes |
| 6 | 8171 | - | 1.388 | 151.5 | yes |
| 7 | 8171 | - | 1.388 | 151.4 | yes |
| 8 | 8171 | - | 1.388 | 151.4 | yes |
| 9 | 8171 | - | 1.388 | 151.5 | yes |
| 10 | 8171 | - | 1.388 | 151.5 | yes |

## 12-turn conversation

| turn | tokens | cached | ttft_s | said |
|---|---|---|---|---|
| 1 | 394 | - | 0.105 | The first record of step 1 names the south router. |
| 2 | 785 | - | 0.165 | The first record of step 2 names the island filter. |
| 3 | 1176 | - | 0.223 | The first record of step 3 names the north disk. |
| 4 | 1567 | - | 0.289 | The first record of step 4 names the garden battery. |
| 5 | 1958 | - | 0.349 | The first record of step 5 names the river camera. |
| 6 | 2349 | - | 0.407 | The first record of step 6 names the harbor sensor. |
| 7 | 2740 | - | 0.471 | The first record of step 7 names the west battery. |
| 8 | 3131 | - | 0.529 | The first record of step 8 names the island turbine. |
| 9 | 3522 | - | 0.587 | The first record of step 9 names the forest pump. |
| 10 | 3913 | - | 0.653 | The first record of step 10 names the market valve. |
| 11 | 4304 | - | 0.762 | The first record of step 11 names the bridge switch. |
| 12 | 4692 | - | 0.833 | 597507 |

## Mixed wave of 16

| prompt | ok | right | of | ttft_min_s | ttft_max_s |
|---|---|---|---|---|---|
| 200 | 4 | 4 | 4 | 2.18 | 20.53 |
| 4096 | 4 | 4 | 4 | 2.07 | 20.42 |
| 8192 | 4 | 4 | 4 | 1.39 | 10.86 |
| 16384 | 4 | 4 | 4 | 7.24 | 19.74 |

## Soak telemetry

| t_s | vram_mib | temp_max_c | power_w | util_max | rss_mib | running | waiting | decode_tok_s | ttft_p95_s | requests | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 | 528886.0 | 40.0 | 1312 | 94.0 | 842 | 8.0 | 0.0 | 226.45 | 6.09 | 21 | 0 |
| 20 | 528886.0 | 41.0 | 1321 | 94.0 | 842 | 8.0 | 0.0 | 243.5 | 6.09 | 58 | 0 |
| 30 | 528886.0 | 42.0 | 1921 | 95.0 | 842 | 8.0 | 0.0 | 242.84 | 6.09 | 92 | 0 |
| 41 | 528886.0 | 42.0 | 1982 | 94.0 | 842 | 8.0 | 0.0 | 236.51 | 6.09 | 115 | 0 |
| 51 | 528886.0 | 40.0 | 1314 | 94.0 | 842 | 8.0 | 0.0 | 234.9 | 2.42 | 153 | 0 |
| 60 | 528886.0 | 43.0 | 1955 | 94.0 | 842 | 7.0 | 0.0 | 232.2 | 1.82 | 175 | 0 |

## Soak latency

| kind | n | ttft_p50_s | ttft_p95_s | total_p50_s | total_p95_s | early_p50_s | late_p50_s |
|---|---|---|---|---|---|---|---|
| short | 84 | 0.069 | 0.497 | 0.14 | 0.85 | 0.16 | 0.13 |
| chat | 43 | 0.069 | 1.969 | 9.83 | 12.44 | 9.69 | 10.42 |
| 2k | 24 | 0.388 | 1.178 | 0.47 | 1.77 | 1.14 | 0.47 |
| 8k | 14 | 1.449 | 2.417 | 1.53 | 2.53 | 1.93 | 1.53 |

## Speed

| load | ok | prompt | out_tokens | ttft_p50_s | ttft_p95_s | per_request_tok_s | total_tok_s | itl_p50_ms |
|---|---|---|---|---|---|---|---|---|
| short c=1 | 1/1 | 14 | 256 | 0.037 | 0.037 | 174.8 | 171.1 | 5.72 |
| short c=2 | 2/2 | 14 | 512 | 0.038 | 0.081 | 33.2 | 66.2 | 30.65 |
| short c=4 | 4/4 | 14 | 1024 | 0.081 | 0.211 | 32.2 | 127.4 | 31.36 |
| short c=8 | 8/8 | 14 | 2048 | 0.211 | 0.473 | 30.5 | 236.3 | 32.77 |
| short c=16 | 16/16 | 14 | 3887 | 0.473 | 1.047 | 24.5 | 349.7 | 39.86 |
| 8K cold | 1/1 | 8011 | 256 | 1.363 | 1.363 | 151.6 | 84.1 | 6.6 |
| 8K repeated | 1/1 | 8011 | 256 | 1.363 | 1.363 | 151.6 | 84.1 | 6.59 |
| 8K c=4 | 4/4 | 8011 | 512 | 2.738 | 5.614 | 16.7 | 49.1 | 38.45 |

## Every check

| Suite | Check | Result | Detail |
|---|---|---|---|
| correctness | answer_france | PASS | 'Paris' |
| correctness | answer_mul | PASS | '912' |
| correctness | answer_order | PASS | '7, 18, 41, 93' |
| correctness | answer_spell | PASS | 'enigne' |
| correctness | answer_german | PASS | 'Baum' |
| correctness | answer_code | PASS | '```python\nlambda x: x ** 2\n```' |
| correctness | completion_paris | PASS | ' Paris. In the course of history, the national capital has' |
| correctness | thinking | PASS | 194 characters of reasoning, answer 'No.' |
| correctness | answers_at_c16 | PASS | 16/16 right |
| correctness | alone_against_c8 | INFO | 0/8 greedy texts are the same, the others part at character 2 to 293 |
| correctness | greedy_is_deterministic | PASS | 1 different texts in 5 runs |
| correctness | stream_equals_plain | PASS | same text |
| correctness | seed | PASS | a seed repeats its text and others differ |
| correctness | stop_text | PASS | '1 2 3 4 5' finish=stop |
| correctness | unicode_stream | PASS | '你好, Zażółć gęślą 👩\u200d🚀 ✓' |
| correctness | token_limit | PASS | 5 tokens, finish=length |
| longctx | ladder | INFO | [4096, 8192, 16384, 28000]; the server takes 32768 tokens, --max-ctx is 28000 |
| longctx | needles_4096 | PASS | 7/7 exact, TTFT p50 0.68s |
| longctx | three_needles_4096 | PASS | codes in order: True, TTFT 0.67s, decode 157 tok/s |
| longctx | long_output_4096 | PASS | counts to 60 after the codes |
| longctx | needles_8192 | PASS | 8/8 exact, TTFT p50 1.39s |
| longctx | three_needles_8192 | PASS | codes in order: True, TTFT 1.39s, decode 153 tok/s |
| longctx | long_output_8192 | PASS | counts to 60 after the codes |
| longctx | needles_16384 | PASS | 8/8 exact, TTFT p50 2.91s |
| longctx | three_needles_16384 | PASS | codes in order: True, TTFT 2.91s, decode 142 tok/s |
| longctx | long_output_16384 | PASS | counts to 60 after the codes |
| longctx | needles_28000 | PASS | 8/8 exact, TTFT p50 5.33s |
| longctx | three_needles_28000 | PASS | codes in order: True, TTFT 5.32s, decode 130 tok/s |
| longctx | long_output_28000 | PASS | counts to 60 after the codes |
| longctx | largest_fully_verified | INFO | 27921 prompt tokens |
| kvcache | repeat_recall | PASS | 10/10 give the code |
| kvcache | repeat_identical | PASS | 1 different texts in 10 runs |
| kvcache | prefix_cache_works | WARN | cold TTFT 1.388s, warm 1.388s (1.0x), cached_tokens not reported |
| kvcache | cached_below_prompt | PASS | cached_tokens never covers the whole prompt |
| kvcache | edited_prompt | PASS | 3 edits in the middle, each answered with its own code |
| kvcache | turn_12_recalls_turn_1 | PASS | '597507', wanted 597507, at 4692 tokens |
| kvcache | turn_2_replay | PASS | grown (cached None), after eviction (cached None), again (cached None) |
| kvcache | turn_5_replay | PASS | grown (cached None), after eviction (cached None), again (cached None) |
| kvcache | turn_8_replay | PASS | grown (cached None), after eviction (cached None), again (cached None) |
| kvcache | turn_12_replay | PASS | grown (cached None), after eviction (cached None), again (cached None) |
| kvcache | four_suffixes_in_turn | PASS | 4/4 right, TTFT 1.38, 1.38, 1.38, 1.38s, cached [None, None, None, None] |
| kvcache | four_suffixes_together | PASS | 4/4 right, TTFT 1.38, 2.78, 4.18, 5.57s, cached [None, None, None, None] |
| kvcache | eviction_recall | PASS | 28/28 right over 20 prompts and 8 returns, cached on return [None, None, None, None, None, None, None, None] |
| kvcache | eviction_identical | PASS | 0/8 returns differ from the first answer |
| kvcache | retry_after_cut_prefill | PASS | '690334', wanted 690334, cached None |
| chaos | reset_after_3_events | PASS | 10 clients hung up; all slots free after 0.05s |
| chaos | reset_after_3_events_then_answer | PASS | '391' in 0.05s |
| chaos | close_after_3_events | PASS | 10 clients hung up; all slots free after 0.05s |
| chaos | close_after_3_events_then_answer | PASS | '391' in 0.05s |
| chaos | reset_during_prefill | PASS | 6 clients hung up; all slots free after 0.00s |
| chaos | reset_during_prefill_then_answer | PASS | '391' in 0.19s |
| chaos | reset_while_queued | PASS | 32 clients hung up; all slots free after 0.05s |
| chaos | reset_while_queued_then_answer | PASS | '391' in 0.05s |
| chaos | reset_without_stream | PASS | 6 clients hung up; all slots free after 0.05s |
| chaos | reset_without_stream_then_answer | PASS | '391' in 0.05s |
| chaos | disconnects_leak_no_vram | PASS | +0 MiB over all GPUs |
| chaos | mixed_wave | PASS | 16/16 got their own code in 20.6s |
| chaos | short_prompts_not_starved | WARN | worst TTFT of a 200-token prompt behind long ones is 20.53s |
| chaos | stream_during_prefill | WARN | longest pause between tokens 786 ms while a 16391-token prompt was read, 6 ms without one |
| chaos | three_times_oversubscribed | PASS | 48/48 right, TTFT p50 1.49s, worst 3.03s |
| chaos | fuzz: developer role | WARN | expected 2xx, got 400: '{"error": {"message": "unknown role \\"developer\\"", "type": "invalid_request_error"}}' |
| chaos | fuzz: 2 MB of text | WARN | 413, but not as a JSON error: 'Content Too Large\n' |
| chaos | fuzz: 20 MB of text | WARN | 413, but not as a JSON error: 'Content Too Large\n' |
| chaos | fuzz_statuses | PASS | 64x 2xx, 62x 4xx |
| chaos | http: GET on a POST route | PASS | status 405 |
| chaos | http: unknown path | PASS | status 404 |
| chaos | http: chunked body | PASS | status 200 |
| chaos | http: expect 100-continue | PASS | status 200 |
| chaos | http: not HTTP | PASS | status 400 |
| chaos | http: negative length | PASS | status 400 |
| chaos | http: two lengths | PASS | status 400 |
| chaos | http: length and chunked | PASS | status 400 |
| chaos | http: body cut short | PASS | connection closed |
| chaos | http: 200 KB header | PASS | status 431 |
| chaos | 200_silent_connections | PASS | '391' in 0.05s |
| chaos | server_ends_idle | PASS | idle after 0.00s |
| chaos | server_healthy_after_chaos | PASS | '391' in 0.05s |
| soak | soak | INFO | 60s with 8 clients |
| soak | soak_no_failures | PASS | 182 requests in 62s, 17 of them aborted on purpose, 0 failed |
| soak | soak_right_answers | PASS | 165/165 right |
| soak | soak_steady_short | PASS | median total 0.16s in the first third, 0.13s in the last |
| soak | soak_steady_chat | INFO | only 16 early and 11 late requests, too few to compare |
| soak | soak_steady_2k | INFO | only 8 early and 8 late requests, too few to compare |
| soak | soak_steady_8k | INFO | only 5 early and 5 late requests, too few to compare |
| soak | soak_no_slowdown | PASS | a fixed request takes 0.487s before the soak and 0.487s after it |
| soak | soak_no_vram_growth | PASS | +0 MiB at most, over all GPUs; hottest 43 C, 1982 W together |
| soak | soak_no_host_growth | PASS | +0 MiB of host memory |
| soak | soak_ends_idle | PASS | idle after 0.00s |
| soak | server_healthy_after_soak | PASS | '391' in 0.05s |
| tic | speed short c=1 | PASS | 1/1 ok, 175 tok/s each, 171 tok/s together, TTFT p50 0.037s |
| tic | speed short c=2 | PASS | 2/2 ok, 33 tok/s each, 66 tok/s together, TTFT p50 0.038s |
| tic | speed short c=4 | PASS | 4/4 ok, 32 tok/s each, 127 tok/s together, TTFT p50 0.081s |
| tic | speed short c=8 | PASS | 8/8 ok, 31 tok/s each, 236 tok/s together, TTFT p50 0.211s |
| tic | speed short c=16 | PASS | 16/16 ok, 25 tok/s each, 350 tok/s together, TTFT p50 0.473s |
| tic | speed 8K cold | PASS | 1/1 ok, 152 tok/s each, 84 tok/s together, TTFT p50 1.363s |
| tic | speed 8K repeated | PASS | 1/1 ok, 152 tok/s each, 84 tok/s together, TTFT p50 1.363s |
| tic | speed 8K c=4 | PASS | 4/4 ok, 17 tok/s each, 49 tok/s together, TTFT p50 2.738s |
