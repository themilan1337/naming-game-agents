"""Cluster bootstrap for rates over rows that belong to games.

Rows of one recorded game are not independent (same players, same convention), so the interval of a
hit rate resamples whole games, not rows. ``cluster_ratio`` returns the point estimate and the
percentile interval of ``sum(num) / sum(den)`` over the rows; a paired difference of two rates on
the same rows is ``cluster_ratio`` of the per-row differences.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def cluster_ratio(
    clusters: Sequence,
    num: Sequence[float],
    den: Sequence[float] | None = None,
    n_boot: int = 2000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """(estimate, low, high) of sum(num) / sum(den) with whole clusters resampled."""
    num = np.asarray(num, dtype=float)
    den = np.ones_like(num) if den is None else np.asarray(den, dtype=float)
    if len(num) == 0:
        return float("nan"), float("nan"), float("nan")
    _, idx = np.unique(np.asarray(clusters), return_inverse=True)
    k = idx.max() + 1
    sn = np.bincount(idx, weights=num, minlength=k)
    sd = np.bincount(idx, weights=den, minlength=k)
    est = sn.sum() / sd.sum()
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, k, size=(n_boot, k))
    dens = sd[pick].sum(axis=1)
    ok = dens > 0
    vals = sn[pick].sum(axis=1)[ok] / dens[ok]
    a = (1 - level) / 2
    lo, hi = np.quantile(vals, [a, 1 - a])
    return float(est), float(lo), float(hi)
