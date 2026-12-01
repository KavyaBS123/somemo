"""Percentile bootstrap over questions (deterministic given the seed)."""
from __future__ import annotations

import math
import random


def _percentiles(samples: list[float], ci: float) -> tuple[float, float]:
    s = sorted(samples)
    alpha = (1.0 - ci) / 2.0
    lo = s[max(0, math.floor(alpha * (len(s) - 1)))]
    hi = s[min(len(s) - 1, math.ceil((1.0 - alpha) * (len(s) - 1)))]
    return lo, hi


def bootstrap_mean(values: list[float], *, samples: int, seed: int, ci: float) -> tuple[float, float, float] | None:
    """(mean, lo, hi) resampling the values with replacement; ``None`` for an empty list."""
    n = len(values)
    if n == 0:
        return None
    rng = random.Random(seed)
    stats = [sum(rng.choices(values, k=n)) / n for _ in range(samples)]
    lo, hi = _percentiles(stats, ci)
    return sum(values) / n, lo, hi


def paired_bootstrap_diff(a: list[float], b: list[float], *, samples: int, seed: int,
                          ci: float) -> tuple[float, float, float] | None:
    """mean(a) - mean(b) over the same questions, resampling question indices jointly."""
    if len(a) != len(b):
        raise ValueError("paired samples must have equal length")
    return bootstrap_mean([x - y for x, y in zip(a, b)], samples=samples, seed=seed, ci=ci)
