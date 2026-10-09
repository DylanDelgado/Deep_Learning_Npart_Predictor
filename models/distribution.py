"""Utilities for stable differentiable target-distribution penalties."""

import torch


def soft_cdf(values, centers, temperature=0.08, chunk_size=None):
    """Evaluate a sigmoid-smoothed empirical CDF, optionally in chunks.

    Chunking bounds memory for the full training target distribution while
    retaining an exact event-weighted average. The returned tensor remains
    differentiable with respect to ``values``.
    """
    values = values.reshape(-1)
    if chunk_size is None or len(values) <= chunk_size:
        return torch.sigmoid((centers[None, :] - values[:, None]) / temperature).mean(0)
    total = torch.zeros_like(centers)
    for start in range(0, len(values), chunk_size):
        part = values[start:start + chunk_size]
        total += torch.sigmoid((centers[None, :] - part[:, None]) / temperature).sum(0)
    return total / len(values)
