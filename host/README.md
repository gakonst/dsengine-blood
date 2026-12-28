# host

A process that loads the model weights into GPU memory once and keeps them there while everything around them changes: the scheduler, the kernel dispatch and the CUDA kernels.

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

/v1/chat/completions and /v1/completions (plain or SSE), /v1/models, /health, /metrics (Prometheus), and POST /admin/reload-kernel with {"kernel": "mxfp4_moe", "file": "libds_mxfp4_moe.so"}. The server listens on 127.0.0.1 only. Set DS_ADMIN_TOKEN to require a bearer token on /admin.

There is no tokenizer, chat template or sampler yet, so completions answer 503. With --echo each request gets its own prompt back, one token per step, which exercises everything but the model.
