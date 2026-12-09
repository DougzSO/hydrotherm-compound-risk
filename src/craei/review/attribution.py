"""Shapley split of the change of a product and descriptive statistics of drought series (review blocks B5 and B6, D226). Pure functions."""

from itertools import permutations

import numpy as np

from craei.review.robustness import runs


def shapley_product(base, fut):
    """Shapley parts of f(fut) - f(base) for f = prod(x); `base`, `fut` sequences of factors. Parts add up to the change exactly."""
    base = np.asarray(base, dtype=float)
    fut = np.asarray(fut, dtype=float)
    n = len(base)
    parts = np.zeros(n)
    perms = list(permutations(range(n)))
    for order in perms:
        x = base.copy()
        for i in order:
            before = x.prod()
            x[i] = fut[i]
            parts[i] += x.prod() - before
    return parts / len(perms)


def drought_stats(flags, values=None):
    """Frequency, mean episode duration (months) and mean value in drought of the unit series in `flags` (n_units, T) bool.

    Per unit: frequency = share of months in drought; duration = mean run length (NaN without episodes); intensity = mean of `values`
    in the drought months (NaN without). Returns three arrays of length n_units.
    """
    f = np.asarray(flags, dtype=bool)
    freq = f.mean(axis=1)
    dur = np.array([np.mean([e - s + 1 for s, e in runs(r)]) if r.any() else np.nan for r in f])
    if values is None:
        return freq, dur, np.full(len(f), np.nan)
    v = np.asarray(values, dtype=float)
    inten = np.array([v[i][f[i]].mean() if f[i].any() else np.nan for i in range(len(f))])
    return freq, dur, inten


def decay_length(dist, r, grid=None):
    """Length L (km) of the exponential r = exp(-d / L) that minimises the squared error over the pairs; NaN pairs are dropped."""
    d, r = np.asarray(dist, dtype=float).ravel(), np.asarray(r, dtype=float).ravel()
    ok = ~np.isnan(r)
    d, r = d[ok], r[ok]
    grid = np.arange(25.0, 5001.0, 25.0) if grid is None else np.asarray(grid)
    sse = [((np.exp(-d / L) - r) ** 2).sum() for L in grid]
    return float(grid[int(np.argmin(sse))])
