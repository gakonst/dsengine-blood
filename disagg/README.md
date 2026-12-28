# disagg

Compares ways to split DeepSeek-V4.1-Flash-1214 over one 8x B300 node, and moves
data between the parts over NVLink without host waits or allocations.

| File | What it does |
|---|---|
| `topology.blood` | Roles, memory per GPU, handoff sizes, elastic prefill/decode split |
| `roofline_sim.blood` | Throughput, TTFT and time per token of each split, from measured ceilings |
| `afd_pipeline.blood` | Micro-batch schedule between attention and expert GPUs, and the actors that queue it |
| `nvlink_ring.blood` | Lock-free rings with GPU fences, IPC descriptors, CUDA driver layer |

```sh
blood check && blood test
blood run --release                  # comparison tables
blood run dsdisagg.gen_header.main   # C header of the shared structs
```

## Reading the tables

Inputs are measured on the node: 6.574 TB/s HBM, 776.6 GB/s one-way NVLink within and
across NUMA nodes, 4,244 TFLOPS FP8, 4,055 MXFP8, 2,173 BF16. Everything else is
arithmetic on the model's shape. The results are upper bounds: they assume every
kernel reaches its measured peak, experts are evenly loaded, and each transfer adds
2 us of latency (assumed). Use them to rank splits, not as benchmarks.

- **Experts are HBM-bound below about 10.5K rows per micro-batch.** Splitting a batch
  into two reads the expert weights twice, so attention/expert overlap only pays off
  above that.
- **Colocated EP8 has the best throughput in every case tested.** Decode leaves
  arithmetic idle while it streams expert weights, and prompt chunks can use it.
- **Prefill/decode splits buy steady decoding.** Decode steps never carry prompt work.
  The price is reading the same expert weights over fewer GPUs.
- **The n-gram tables can live anywhere.** The whole node reads about 15 GB/s of them
  at full load, and the rows are known as soon as the token ids are.

## Ring protocol

    producer stream: wait free >= t + 1 - slots, fill slot t, write ready = t + 1
    consumer stream: wait ready >= t + 1, use slot t in place, write free = t + 1

A stream only waits for work that is already queued, so a queue that fills up always
drains, even when one host thread drives all GPUs. Zero both fence words before the
first send, and again with a new epoch when a peer restarts.
