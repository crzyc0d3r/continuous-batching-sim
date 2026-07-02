# continuous-batching-sim

A CPU-only, numpy-based simulator that shows *why* modern LLM serving engines
such as [vLLM](https://github.com/vllm-project/vllm) beat naive deployments,
without needing a GPU or a real model.

## Why

Optimizing inference makes a single forward pass fast. **Serving** is a
different problem: keeping a model reliably available to many concurrent
users. Two scheduler/memory ideas dominate that layer:

1. **Continuous batching.** A static batcher launches a fixed batch and waits
   for the *longest* sequence to finish before admitting anyone new — short
   requests strand their slots. A continuous batcher evicts finished
   sequences and admits queued ones after **every decode iteration**, so the
   batch stays full and throughput stays high.
2. **Paged KV-cache allocation.** Reserving contiguous memory for the maximum
   possible sequence length wastes most of it. Handing out small fixed-size
   blocks on demand (the idea behind
   [PagedAttention](https://arxiv.org/abs/2309.06180)) bounds waste to less
   than one block per sequence, which is what lets large batches fit in
   memory in the first place.

This repo simulates both effects with a discrete-time model: one iteration =
one token for every running sequence.

## Code map

| File | What it does |
|------|--------------|
| `batching.py` | Workload generator (Poisson arrivals, exponential output lengths) plus the two schedulers: `simulate_static` and `simulate_continuous`. Reports makespan, throughput, latency percentiles, and slot utilization. |
| `kv_paging.py` | Toy KV-cache allocators: contiguous max-length preallocation vs. block-based (paged) allocation, compared on admitted sequences and memory utilization. |
| `main.py` | Entry point. Runs a head-to-head at one load, sweeps arrival rates into a throughput chart, then runs the KV allocation demo. |
| `requirements.txt` | numpy (matplotlib optional, for the chart). |

## How the pieces fit

```mermaid
flowchart LR
    W[Workload generator\nPoisson arrivals] --> Q[Request queue]
    Q --> S[Static scheduler\nadmit only between batches]
    Q --> C[Continuous scheduler\nadmit every iteration]
    S --> M[Metrics: throughput,\nlatency, utilization]
    C --> M
    K[KV allocator demo\ncontiguous vs paged] --> M
    M --> R[Console report +\nthroughput_vs_load.png]
```

## Run it

```bash
pip install -r requirements.txt
python main.py
```

Expected outcome: continuous batching shows substantially higher slot
utilization and lower mean/p95 latency at every load level, and the paged
allocator admits several times more concurrent sequences from the same
memory budget than contiguous preallocation.

The simulation is intentionally minimal — no prefill/decode distinction, no
per-token cost variation — so the scheduling effect is isolated and easy to
reason about.
