"""A toy PagedAttention-style KV-cache allocator vs. contiguous preallocation.

Real serving engines must reserve GPU memory for every sequence's KV cache.
The naive approach reserves a contiguous region sized for the *maximum
possible* sequence length, so most of it is wasted when generations stop
early. PagedAttention (introduced by vLLM) instead hands out small
fixed-size blocks on demand, exactly like virtual-memory pages, so waste is
bounded by less than one block per sequence.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class AllocStats:
    name: str
    admitted: int
    tokens_stored: int
    tokens_reserved: int

    @property
    def utilization(self) -> float:
        return self.tokens_stored / self.tokens_reserved if self.tokens_reserved else 0.0

    def summary(self) -> str:
        return (
            f"{self.name:<26} sequences admitted={self.admitted:5d}  "
            f"tokens stored={self.tokens_stored:8d}  "
            f"tokens reserved={self.tokens_reserved:8d}  "
            f"memory utilization={self.utilization:6.1%}"
        )


def contiguous_alloc(lengths: np.ndarray, memory_tokens: int, max_seq_len: int) -> AllocStats:
    """Reserve max_seq_len tokens per sequence, admit until memory runs out."""
    admitted = 0
    stored = 0
    reserved = 0
    for length in lengths:
        if reserved + max_seq_len > memory_tokens:
            break
        reserved += max_seq_len
        stored += int(length)
        admitted += 1
    return AllocStats("contiguous preallocation", admitted, stored, reserved)


def paged_alloc(lengths: np.ndarray, memory_tokens: int, block_size: int) -> AllocStats:
    """Allocate ceil(length / block_size) blocks per sequence on demand."""
    total_blocks = memory_tokens // block_size
    used_blocks = 0
    admitted = 0
    stored = 0
    for length in lengths:
        need = int(np.ceil(length / block_size))
        if used_blocks + need > total_blocks:
            break
        used_blocks += need
        stored += int(length)
        admitted += 1
    return AllocStats(f"paged (block={block_size})", admitted, stored, used_blocks * block_size)


def run_kv_demo(
    n_requests: int = 2000,
    memory_tokens: int = 200_000,
    max_seq_len: int = 2048,
    block_size: int = 16,
    mean_len: float = 220.0,
    seed: int = 0,
) -> list[AllocStats]:
    rng = np.random.default_rng(seed)
    lengths = np.clip(rng.exponential(mean_len, size=n_requests), 1, max_seq_len)
    return [
        contiguous_alloc(lengths, memory_tokens, max_seq_len),
        paged_alloc(lengths, memory_tokens, block_size),
    ]
