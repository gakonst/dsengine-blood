# ops

Run, upgrade and watch the server on one machine.

| File | Does |
|---|---|
| swap_engine.sh | builds, starts, upgrades, rolls back and stops the server |
| watchdog.sh | logs health and GPU telemetry, restarts a server that stays down |
| install_service.sh | puts both under systemd |
| *.service.tmpl | the units |

Every script has `--help` and `--dry-run`. They need bash, curl, jq, ss, flock and nvidia-smi, and passwordless sudo once systemd is in use.

## Start or upgrade

    ./swap_engine.sh --build-engine --gpus 0,1,2,3 --max-seq-len 65536             # 4 GPUs
    ./swap_engine.sh --build-engine --gpus 0,1,2,3,4,5,6,7 --max-seq-len 131072    # 8 GPUs
    ./swap_engine.sh                    # new host build, same flags
    ./swap_engine.sh --rollback         # the release before this one
    ./swap_engine.sh --status

A flag that is not given keeps its value. Each swap:

1. builds, and copies the binary, the library, its tables and the flags into `build/releases/NAME`, so later builds in the tree cannot change what a restart runs;
2. asks the library whether it takes the flags, and checks that nothing else uses the GPUs;
3. waits up to 30 s for open requests, stops the old server and starts the new one;
4. waits for /health, asks three questions within 10 s (Paris, 391, "Hi") and prints the load time.

If step 1 or 2 fails, the old server keeps running. If step 3 or 4 fails, the old release is started again and the exit code is 3. **There is no server while weights load**: about 17 to 20 s on four GPUs.

8 GPUs need an engine library built from sources that support them. An older one is refused in step 2. No 8-GPU server, and no --max-seq-len above 32768, has been started with these scripts yet. The library does not say in advance whether the caches fit in GPU memory: if they do not, the swap rolls back.

**A server that was started by hand**, or from another `DSHOST_STATE`, is refused, because it may be someone else's. `--take-over` replaces it, after recording its files and flags to go back to.

A second server needs its own state, port and GPUs: `DSHOST_STATE=/data/second ./swap_engine.sh --port 8001 --gpus 4,5,6,7`. When testing the scripts, always set both `DSHOST_STATE` and `--port`; the default port is the live one.

## Swap kernels or the engine

- **Engine library** (engine_cu/): `./swap_engine.sh --no-build --build-engine`. Or `--no-build --engine-lib FILE` for a library built elsewhere; its `tables/` must be next to it.
- **Kernel plugins** (without --engine-lib) reload in place, see ../host/README.md. These scripts do not manage such a server.

## Run it under systemd

    ./install_service.sh --dry-run --with-watchdog
    ./install_service.sh --with-watchdog --now --gpus 0,1,2,3 --max-seq-len 65536    # add --take-over the first time

From then on swap_engine.sh restarts the unit instead of a bare process. systemd restarts the server 5 s after it exits. The server's output is in `journalctl -u dshost` and /data/bench/dshost.log. Without `--now` a running server is left alone and the unit takes over at the next boot.

## Overnight

    ./swap_engine.sh --adopt            # only for a server that was started by hand; no restart
    setsid ./watchdog.sh >/data/bench/watchdog.log 2>&1 </dev/null &      # or install it as a service

It writes one row every 30 s to /data/bench/watchdog.tsv: health, load, latency, and for each GPU utilisation, memory, power, temperature and ECC errors. After three failed checks in a row it runs `swap_engine.sh --restart`; a server that hangs is killed. Loading weights is not a failure for the first 300 s.

    column -t -s "$(printf '\t')" /data/bench/watchdog.tsv | tail
    awk -F'\t' 'NR == 1 || $21 != "-"' /data/bench/watchdog.tsv      # restarts and ECC errors

For maintenance use `./swap_engine.sh --stop`; the watchdog then leaves the server down until `--restart` or the next swap.

## Stress suite

    python3 ../stress/run_stress.py --suite all --max-ctx 28000 --soak-sec 60

It takes about five minutes and restarts nothing. Exit code 0 means that nothing failed.

## Metrics

    curl -s localhost:8000/metrics | grep -v '^#'

| Metric | Means |
|---|---|
| dshost_ready | 1 while requests can be served |
| dshost_requests_running, _waiting, _open | load now |
| dshost_ttft_seconds, dshost_tpot_seconds | histograms: time to first token, time per token after it |
| dshost_ttft_seconds_recent{quantile="0.95"} | the same over the last 256 requests |
| dshost_decode_tokens_per_second | all sequences together, last 256 steps |
| dshost_engine_load_seconds | how long the weights took |
| dshost_prefix_cache_hit_ratio, _tokens_saved_total, _evictions_total | in builds with the prefix cache |

Counters start from zero with every restart. The server listens on 127.0.0.1 only, so a Prometheus scraper has to run on the machine or come through a tunnel.

## When something is wrong

| You see | Do |
|---|---|
| "GPUs are in use by" | stop that process or choose other GPUs; `--force` risks running out of memory |
| "the engine refuses this configuration" | rebuild with `--build-engine`, or change the flag it names |
| exit code 3 | the old release serves; the server log says why the new one failed |
| "the server is DOWN" | `tail /data/bench/dshost.log`, then `--restart` or `--rollback` |
| "cannot be killed" | the process is stuck in the GPU driver: check `dmesg` for Xid errors; it may need a reboot |
| ecc in the event column | `nvidia-smi -q -d ECC`; move the server to other GPUs with `--gpus` |
