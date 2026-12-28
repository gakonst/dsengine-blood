# host

The server. It runs the model in one of two ways:

- **--engine-lib FILE** serves the whole model through one shared library that implements ../engine_cu/ds_engine.h. This is the way to get real output.
- **Without it**, the process loads weights once and keeps them in GPU memory while the scheduler, the kernel dispatch and the CUDA kernels are replaced around them. This is the development loop for kernels. It has no sampler yet, so it serves only with --echo.

## Serving the model

    ./build_hot.sh host
    build/dshost --engine-lib ../engine_cu/libds_engine.so --gpus 0,1,2,3 --max-seqs 16 --max-seq-len 32768
    curl -N localhost:8000/v1/chat/completions -d '{"messages":[{"role":"user","content":"Hi"}],"stream":true}'

    ./build_hot.sh engine-e2e      # tests all of this against a stub engine, no GPU needed

| File | Does |
|---|---|
| server.blood | HTTP thread: parses and encodes a request before it is queued |
| generate.blood | engine thread: admits requests, alternates prefill chunks of 4096 tokens with decode steps, samples, ends replies |
| engine_lib.blood | calls the library |
| openai.blood | wire format |

Every running sequence shares each decode step. Behaviour a client may notice:

- /health answers 503 with engine.state "loading" until the weights are in, and so does every completion.
- Thinking comes in reasoning_content. "reasoning_effort": "none" turns it off.
- Stop texts are matched in the answer only, not in the reasoning.
- Without max_tokens a chat reply may fill the rest of the sequence. A text completion stops at 256 tokens.
- /v1/completions puts the begin-of-sentence token in front of a text prompt. Token ids are used as they are.
- n above 1, logprobs and images are refused.
- --bos-expert-guard turns on the library option of that name. It departs from the reference model; ds_engine.h says why.

/metrics has histograms and recent quantiles of time to first token (ttft_seconds, from the request's arrival) and time per token after it (tpot_seconds), and decode_tokens_per_second over the last 256 decode steps.

An engine that reports a runtime error ends the process with exit code 1, after open requests got the error. Run it under a supervisor.

## Kernel plugins and hot reload

| Part | Built as | Changes by |
|---|---|---|
| server.blood: HTTP, weights, engine loop | executable (--export-rt) | restart |
| tick.blood, batch.blood, graphs.blood, kernel_plugin.blood | tick.so (--emit dylib) | rebuilding tick.so |
| CUDA kernels, see ../abi/ds_kernel_plugin.h | libds_NAME.so, one per kernel | rebuilding that .so |

    ./build_hot.sh host     # once
    ./build_hot.sh tick     # after every edit; a running host picks it up
    ./build_hot.sh e2e      # tests all of this on a CPU, against a fake driver
    blood test              # unit tests

    build/dshost --plan-only --model-dir DIR --layers 0-42      # checks a checkpoint, no GPU needed
    build/dshost --model-dir DIR --kernel-dir DIR --tick build/tick.so

One process drives one GPU. For eight GPUs start eight, with --gpu, --port and --experts set for each.

## What a reload guarantees

- **Weights stay put.** /health reports weight_fingerprint, a digest of every weight's device address and size. No code path frees device memory.
- **A tick image** is refused if its EngineState layout differs from the running one. If it traps, its requests fail, the host goes back to the image before it, and the weights stay. A segfault or a CUDA abort still ends the process.
- **A kernel** must load, match the ABI, initialise and, with --graphs, replay its captured graphs to the same bytes as an eager run. Until it has, the old kernel keeps serving. /health shows why a kernel was refused.

## HTTP

/v1/chat/completions and /v1/completions (plain or SSE), /v1/models, /health, /metrics (Prometheus), and, for kernel plugins, POST /admin/reload-kernel with {"kernel": "mxfp4_moe", "file": "libds_mxfp4_moe.so"}. The server listens on 127.0.0.1 only. Set DS_ADMIN_TOKEN to require a bearer token on /admin.

With --echo each request gets its own prompt back, one code point per step, which exercises everything but the model.

## Scheduler plans on kernel plugins

The dscore scheduler and the kernels lay memory out differently: core/ds_slab_layout.h interleaves all KV sources and index keys in one arena, while the kernels want one dense pool per source with the same row number for a KV row and its key, and a ring at the batch row's own index. kernel_view.blood translates a plan: KernelStep.build once per step, then layer_plan and layer_inputs per layer. Block numbers and positions stay the same; the slab byte layout is not used.

- Block numbers cover the scheduler's whole arena, so each pool has rows for the slabs that hold rings too. Rings get their own pool.
- A step is reordered by sequence slot. KernelStep.row_of and token_of map results back.
- kernel_view_tests.blood runs random scheduler loads through the cache code of ../kernels on a CPU (../scripts/hot.sh test).
- After a prefix hit the scheduler replays the last tokens into an empty ring. The kernels can instead restore a ring from saved pages (DS_IO_SWA_CKPT), which nothing saves yet. A replayed row differs slightly from the original one, because its own window starts out short.

tick.blood still plans with batch.blood. Switching it to dscore needs dscore as a normal dependency, which its gen_header program prevents while it is in the same package.
