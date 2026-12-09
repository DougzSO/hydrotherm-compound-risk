"""Random relocation of the water-dependent thermal fleet among eligible cells (review block A1 and A2, D224). Pure functions.

A draw gives every plant a new 0.5-degree cell; its capacity, technology and number of units do not change (all units of a plant move
together). The monthly capacity share in drought of a draw is a weighted sum of the per-cell drought flags, so all draws are one
matrix product.
"""

import numpy as np

from craei.exposure import hedge


def draw_global(rng, cap, n_cells, n_draws):
    """Weight matrix (n_draws, n_cells): each plant to a uniformly random eligible cell, independently."""
    cap = np.asarray(cap, dtype=float)
    w = np.zeros((n_draws, n_cells))
    for i in range(n_draws):
        np.add.at(w[i], rng.integers(0, n_cells, size=len(cap)), cap)
    return w


def draw_stratified(rng, cap, strata, cell_strata, n_draws):
    """As `draw_global`, but each plant goes to a random eligible cell of its own stratum (macro-region)."""
    cap = np.asarray(cap, dtype=float)
    strata, cell_strata = np.asarray(strata), np.asarray(cell_strata)
    pools = {s: np.flatnonzero(cell_strata == s) for s in np.unique(strata)}
    if any(len(v) == 0 for v in pools.values()):
        raise ValueError("a stratum has no eligible cell")
    w = np.zeros((n_draws, len(cell_strata)))
    for i in range(n_draws):
        for s, pool in pools.items():
            m = strata == s
            np.add.at(w[i], pool[rng.integers(0, len(pool), size=int(m.sum()))], cap[m])
    return w


def draw_cluster(rng, site_cap, n_cells, n_draws):
    """Each occupied site (all plants of an observed cell) moves as a block to a random eligible cell."""
    return draw_global(rng, site_cap, n_cells, n_draws)


def metrics_of_weights(w, flags, h_share):
    """P(H), P(T), P(T|H), D of each draw. `flags` (n_cells, T) bool drought flags, `h_share` (T,) hydro share series.

    Own-P90 events (variant B of the E1) for both series; the hydro series is the same in every draw.
    """
    t = (w @ flags.astype(float)) / w.sum(axis=1, keepdims=True)
    qt = np.quantile(t, hedge.Q_EVENT, axis=1, keepdims=True)
    h_ev = hedge.events(h_share, hedge.p90_threshold(h_share))
    return hedge.joint_metrics(h_ev, t > qt)


def position_of_observed(obs, sims):
    """Mid-rank percentile of `obs` in `sims` (ties count half) and p_ge = (1 + #{sim >= obs}) / (1 + n); NaN draws are dropped."""
    s = np.asarray(sims, dtype=float)
    s = s[~np.isnan(s)]
    pct = 100.0 * ((s < obs).mean() + 0.5 * (s == obs).mean())
    return float(pct), float((1 + (s >= obs - 1e-12).sum()) / (1 + len(s))), len(s)
