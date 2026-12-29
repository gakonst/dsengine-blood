# Stress results

`run_stress.py --suite longctx --max-ctx 32000 --json-out build/ctx32k.json --report ctx32k_report.md`, 2026-12-29 00:41 UTC. Server: 16 sequences of 32768 tokens.

| Suite | Passed | Failed | Warnings | Seconds |
|---|---:|---:|---:|---:|
| longctx | 15 | 0 | 0 | 199 |

## Long context, one needle

| tokens | needle | found | ttft_s | prefill_tok_s | cached | said | wanted |
|---|---|---|---|---|---|---|---|
| 4069 | 10% | yes | 0.674 | 6041 | - | 465659 | 465659 |
| 4065 | 50% | yes | 0.673 | 6042 | - | 633045 | 633045 |
| 4065 | 90% | yes | 0.673 | 6041 | - | 618172 | 618172 |
| 4085 | 120 from end | yes | 0.676 | 6043 | - | 389319 | 389319 |
| 4091 | 127 from end | yes | 0.676 | 6048 | - | 336464 | 336464 |
| 4092 | 128 from end | yes | 0.677 | 6047 | - | 402159 | 402159 |
| 4088 | 140 from end | yes | 0.677 | 6037 | - | 768766 | 768766 |
| 8161 | 10% | yes | 1.386 | 5890 | - | 669296 | 669296 |
| 8161 | 50% | yes | 1.385 | 5891 | - | 731354 | 731354 |
| 8161 | 90% | yes | 1.386 | 5888 | - | 291983 | 291983 |
| 8180 | 120 from end | yes | 1.392 | 5878 | - | 781346 | 781346 |
| 8188 | 127 from end | yes | 1.39 | 5890 | - | 707490 | 707490 |
| 8188 | 128 from end | yes | 1.39 | 5893 | - | 106926 | 106926 |
| 8184 | 140 from end | yes | 1.389 | 5890 | - | 283444 | 283444 |
| 8151 | across token 4096 | yes | 1.385 | 5885 | - | 499186 | 499186 |
| 16355 | 10% | yes | 2.911 | 5618 | - | 776045 | 776045 |
| 16353 | 50% | yes | 2.914 | 5613 | - | 406594 | 406594 |
| 16353 | 90% | yes | 2.912 | 5616 | - | 531440 | 531440 |
| 16372 | 120 from end | yes | 2.928 | 5591 | - | 115602 | 115602 |
| 16380 | 127 from end | yes | 2.921 | 5608 | - | 113273 | 113273 |
| 16380 | 128 from end | yes | 2.916 | 5618 | - | 391659 | 391659 |
| 16377 | 140 from end | yes | 2.915 | 5618 | - | 189036 | 189036 |
| 16342 | across token 12288 | yes | 2.91 | 5615 | - | 862677 | 862677 |
| 27987 | 10% | yes | 5.327 | 5254 | - | 299380 | 299380 |
| 27971 | 50% | yes | 5.326 | 5252 | - | 275337 | 275337 |
| 27985 | 90% | yes | 5.326 | 5255 | - | 570377 | 570377 |
| 27988 | 120 from end | yes | 5.327 | 5254 | - | 373050 | 373050 |
| 27996 | 127 from end | yes | 5.394 | 5190 | - | 208781 | 208781 |
| 27998 | 128 from end | yes | 6.155 | 4549 | - | 207199 | 207199 |
| 27992 | 140 from end | yes | 5.493 | 5096 | - | 243792 | 243792 |
| 27958 | across token 24576 | yes | 5.321 | 5255 | - | 673417 | 673417 |
| 31985 | 10% | yes | 6.219 | 5143 | - | 977984 | 977984 |
| 31973 | 50% | yes | 6.224 | 5137 | - | 161231 | 161231 |
| 31985 | 90% | yes | 6.261 | 5109 | - | 368134 | 368134 |
| 31988 | 120 from end | yes | 6.247 | 5120 | - | 983661 | 983661 |
| 31997 | 127 from end | yes | 6.226 | 5140 | - | 274131 | 274131 |
| 31996 | 128 from end | yes | 6.223 | 5141 | - | 979411 | 979411 |
| 31993 | 140 from end | yes | 6.223 | 5141 | - | 321326 | 321326 |
| 31958 | across token 28672 | yes | 6.216 | 5142 | - | 675477 | 675477 |

## Long context, speed

| tokens | ttft_s | prefill_tok_s | decode_tok_s | itl_p50_ms | itl_max_ms | out_tokens |
|---|---|---|---|---|---|---|
| 4051 | 0.673 | 6023 | 157.5 | 6.4 | 6.5 | 129 |
| 8143 | 1.388 | 5868 | 152.6 | 6.61 | 7.5 | 129 |
| 16337 | 2.915 | 5604 | 141.7 | 7.12 | 7.2 | 129 |
| 27921 | 5.324 | 5244 | 130.4 | 7.72 | 7.8 | 129 |
| 31955 | 6.225 | 5133 | 127.1 | 7.92 | 8.0 | 129 |

## Every check

| Suite | Check | Result | Detail |
|---|---|---|---|
| longctx | ladder | INFO | [4096, 8192, 16384, 28000, 32000]; the server takes 32768 tokens, --max-ctx is 32000 |
| longctx | needles_4096 | PASS | 7/7 exact, TTFT p50 0.68s |
| longctx | three_needles_4096 | PASS | codes in order: True, TTFT 0.67s, decode 157 tok/s |
| longctx | long_output_4096 | PASS | counts to 60 after the codes |
| longctx | needles_8192 | PASS | 8/8 exact, TTFT p50 1.39s |
| longctx | three_needles_8192 | PASS | codes in order: True, TTFT 1.39s, decode 153 tok/s |
| longctx | long_output_8192 | PASS | counts to 60 after the codes |
| longctx | needles_16384 | PASS | 8/8 exact, TTFT p50 2.91s |
| longctx | three_needles_16384 | PASS | codes in order: True, TTFT 2.92s, decode 142 tok/s |
| longctx | long_output_16384 | PASS | counts to 60 after the codes |
| longctx | needles_28000 | PASS | 8/8 exact, TTFT p50 5.33s |
| longctx | three_needles_28000 | PASS | codes in order: True, TTFT 5.32s, decode 130 tok/s |
| longctx | long_output_28000 | PASS | counts to 60 after the codes |
| longctx | needles_32000 | PASS | 8/8 exact, TTFT p50 6.22s |
| longctx | three_needles_32000 | PASS | codes in order: True, TTFT 6.23s, decode 127 tok/s |
| longctx | long_output_32000 | PASS | counts to 60 after the codes |
| longctx | largest_fully_verified | INFO | 31955 prompt tokens |
