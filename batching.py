"""Discrete-time simulator comparing static and continuous batching for LLM serving.

The model is deliberately simple: the "GPU" advances in decode iterations.
One iteration generates exactly one token for every sequence currently in
the running batch, and costs one simulated time unit. The batch holds at
most `batch_size` sequences.

- Static batching: the server waits for a full batch (or a timeout),
  launches it, and cannot admit new requests until *every* sequence in the
  batch has finished. Short sequences leave their slot idle while long ones
  finish.
- Continuous batching (the vLLM-style scheduler): after every iteration,
  finished sequences are evicted and queued requests are admitted
  immediately, so slots are almost never idle.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


@dataclass
class Request:
    rid: int
    arrival: float
    output_len: int
    generated: int = 0
    start: Optional[float] = None
    finish: Optional[float] = None

    @property
    def done(self) -> bool:
        return self.generated >= self.output_len

    @property
    def latency(self) -> float:
        return self.finish - self.arrival


@dataclass
class SimResult:
    name: str
    makespan: float
    total_tokens: int
    latencies: np.ndarray
    idle_slot_steps: int
    busy_slot_steps: int

    @property
    def throughput(self) -> float:
        return self.total_tokens / self.makespan

    @property
    def utilization(self) -> float:
        total = self.idle_slot_steps + self.busy_slot_steps
        return self.busy_slot_steps / total if total else 0.0

    def summary(self) -> str:
        return (
            f"{self.name:<22} makespan={self.makespan:8.0f}  "
            f"throughput={self.throughput:7.2f} tok/step  "
            f"mean latency={self.latencies.mean():8.1f}  "
            f"p95 latency={np.percentile(self.latencies, 95):8.1f}  "
            f"slot utilization={self.utilization:6.1%}"
        )


def make_workload(
    n_requests: int,
    arrival_rate: float,
    mean_output_len: float,
    rng: np.random.Generator,
) -> List[Request]:
    """Poisson arrivals with geometric-ish (exponential, clipped) output lengths."""
    gaps = rng.exponential(1.0 / arrival_rate, size=n_requests)
    arrivals = np.cumsum(gaps)
    lengths = np.clip(rng.exponential(mean_output_len, size=n_requests), 1, None)
    return [
        Request(rid=i, arrival=float(arrivals[i]), output_len=int(round(lengths[i])))
        for i in range(n_requests)
    ]


def simulate_static(requests: List[Request], batch_size: int) -> SimResult:
    reqs = [Request(r.rid, r.arrival, r.output_len) for r in requests]
    pending = sorted(reqs, key=lambda r: r.arrival)
    t = 0.0
    idle_slot_steps = 0
    busy_slot_steps = 0
    total_tokens = 0
    i = 0

    while i < len(pending):
        batch = pending[i : i + batch_size]
        i += len(batch)
        # The batch launches once its last member has arrived.
        t = max(t, max(r.arrival for r in batch))
        steps = max(r.output_len for r in batch)
        for step in range(steps):
            for r in batch:
                if not r.done:
                    r.generated += 1
                    busy_slot_steps += 1
                    total_tokens += 1
                    if r.done:
                        r.finish = t + step + 1
                else:
                    idle_slot_steps += 1
            # Slots beyond the batch are idle capacity too.
            idle_slot_steps += batch_size - len(batch)
        t += steps

    latencies = np.array([r.latency for r in reqs])
    return SimResult("static batching", t, total_tokens, latencies, idle_slot_steps, busy_slot_steps)


def simulate_continuous(requests: List[Request], batch_size: int) -> SimResult:
    reqs = [Request(r.rid, r.arrival, r.output_len) for r in requests]
    pending = sorted(reqs, key=lambda r: r.arrival)
    queue: List[Request] = []
    running: List[Request] = []
    t = 0.0
    idx = 0
    idle_slot_steps = 0
    busy_slot_steps = 0
    total_tokens = 0
    n_done = 0

    while n_done < len(reqs):
        # Admit everything that has arrived, up to capacity.
        while idx < len(pending) and pending[idx].arrival <= t:
            queue.append(pending[idx])
            idx += 1
        while queue and len(running) < batch_size:
            running.append(queue.pop(0))

        if not running:
            # Fast-forward to the next arrival instead of spinning.
            t = pending[idx].arrival
            continue

        # One decode iteration: every running sequence emits one token.
        for r in running:
            r.generated += 1
            total_tokens += 1
        busy_slot_steps += len(running)
        idle_slot_steps += batch_size - len(running)
        t += 1.0

        still_running = []
        for r in running:
            if r.done:
                r.finish = t
                n_done += 1
            else:
                still_running.append(r)
        running = still_running

    latencies = np.array([r.latency for r in reqs])
    return SimResult(
        "continuous batching", t, total_tokens, latencies, idle_slot_steps, busy_slot_steps
    )
