"""Run the serving experiments: batching schedulers + KV allocation.

Usage:
    python main.py
"""

from __future__ import annotations

import numpy as np

from batching import make_workload, simulate_continuous, simulate_static
from kv_paging import run_kv_demo


def batching_experiment(seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    requests = make_workload(
        n_requests=800, arrival_rate=0.25, mean_output_len=120.0, rng=rng
    )
    batch_size = 16

    print("=" * 100)
    print(f"Batching experiment: 800 requests, batch capacity {batch_size}, "
          "Poisson arrivals, exponential output lengths (mean 120 tokens)")
    print("=" * 100)
    static = simulate_static(requests, batch_size)
    cont = simulate_continuous(requests, batch_size)
    print(static.summary())
    print(cont.summary())
    speedup = static.latencies.mean() / cont.latencies.mean()
    print(f"\nContinuous batching cut mean latency by {speedup:.1f}x and lifted "
          f"throughput from {static.throughput:.2f} to {cont.throughput:.2f} tok/step.")

    sweep(batch_size)


def sweep(batch_size: int) -> None:
    """Throughput vs. offered load, saved as a chart if matplotlib is present."""
    rates = [0.05, 0.1, 0.2, 0.4, 0.8]
    rows = []
    for rate in rates:
        rng = np.random.default_rng(7)
        reqs = make_workload(500, rate, 120.0, rng)
        s = simulate_static(reqs, batch_size)
        c = simulate_continuous(reqs, batch_size)
        rows.append((rate, s.throughput, c.throughput))

    print("\narrival rate | static tok/step | continuous tok/step")
    for rate, st, ct in rows:
        print(f"{rate:12.2f} | {st:15.2f} | {ct:19.2f}")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        rates_, st_, ct_ = zip(*rows)
        plt.figure(figsize=(7, 4.5))
        plt.plot(rates_, st_, "o-", label="static batching")
        plt.plot(rates_, ct_, "s-", label="continuous batching")
        plt.xlabel("arrival rate (requests / step)")
        plt.ylabel("throughput (tokens / step)")
        plt.title("Throughput vs. offered load")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig("throughput_vs_load.png", dpi=130)
        print("\nSaved chart to throughput_vs_load.png")
    except ImportError:
        print("\n(matplotlib not installed; skipping chart)")


def kv_experiment() -> None:
    print("\n" + "=" * 100)
    print("KV-cache allocation: 200k tokens of memory, sequences up to 2048 tokens "
          "(mean ~220)")
    print("=" * 100)
    for stats in run_kv_demo():
        print(stats.summary())
    print("\nPaged allocation admits far more concurrent sequences from the same "
          "memory, which is what makes large continuous batches possible at all.")


if __name__ == "__main__":
    batching_experiment()
    kv_experiment()
