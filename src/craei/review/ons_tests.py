"""Tests against the ONS series (review blocks E2 to E4, D232). Pure functions."""

import numpy as np
from scipy.stats import rankdata

from craei.exposure import hedge


def spearman(x, y):
    rx, ry = rankdata(x), rankdata(y)
    return float(np.corrcoef(rx, ry)[0, 1])


def spearman_rows(x, y):
    """Spearman of every row of x (n_sim, n) against the matching row of y."""
    rx, ry = rankdata(x, axis=1), rankdata(y, axis=1)
    rx = rx - rx.mean(axis=1, keepdims=True)
    ry = ry - ry.mean(axis=1, keepdims=True)
    return (rx * ry).sum(1) / np.sqrt((rx**2).sum(1) * (ry**2).sum(1))


def lagged(x, y, lag):
    """x at t - lag against y at t."""
    n = len(x)
    return np.asarray(x, float)[: n - lag], np.asarray(y, float)[lag:]


def boot_p(draws, null=0.0):
    """Two-sided percentile-bootstrap p-value against `null`, (1 + count) / (1 + n)."""
    d = np.asarray(draws, float)
    d = d[~np.isnan(d)]
    lo = (1 + np.sum(d <= null)) / (1 + len(d))
    hi = (1 + np.sum(d >= null)) / (1 + len(d))
    return float(min(1.0, 2 * min(lo, hi)))


def corr_with_ci(x, y, block, n_sim, rng):
    """(rho, lo, hi, p) with a moving-block bootstrap of the pairs."""
    idx = hedge.mbb_indices(len(x), block, n_sim, rng)
    r = spearman_rows(x[idx], y[idx])
    lo, hi = hedge.percentile_ci(r)
    return spearman(x, y), lo, hi, boot_p(r)


def paired_corr_diff(x1, x2, y, block, n_sim, rng):
    """rho(x1, y) - rho(x2, y) with the same block resamples for both (paired). Returns (rho1, rho2, diff, lo, hi, p)."""
    idx = hedge.mbb_indices(len(y), block, n_sim, rng)
    yb = y[idx]
    d = spearman_rows(x1[idx], yb) - spearman_rows(x2[idx], yb)
    r1, r2 = spearman(x1, y), spearman(x2, y)
    lo, hi = hedge.percentile_ci(d)
    return r1, r2, r1 - r2, lo, hi, boot_p(d)


def detrend(x):
    """Residual of a linear trend in time."""
    t = np.arange(len(x), dtype=float)
    return x - np.polyval(np.polyfit(t, x, 1), t)


def basin_equal_weight(index, basin_ids, cap):
    """Capacity-weighted index per basin, then the plain mean over basins. index (n_plants, T)."""
    out = []
    for b in np.unique(basin_ids):
        m = basin_ids == b
        out.append((cap[m, None] * index[m]).sum(0) / cap[m].sum())
    return np.mean(out, axis=0)
