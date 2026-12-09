"""Metrics of the fleet null for the exposure ratio R_D and a season-preserving block bootstrap (review blocks D1 to D3, D228). Pure functions.

Counts are months at or below the drought threshold: `cb` in the baseline (n_b months) and `cf` in the future (n_f months) of each site;
R_D = (cf / n_f) / (cb / n_b), defined when cb > 0. Shares are capacity weighted, in percent.
"""

import numpy as np

METRICS = ("rd_ge_1.5", "rd_ge_2", "rd_ge_3", "rd_ge_2_or_emergence", "mean_dF_pp", "share_dF_positive")


def metrics_of_counts(cb, cf, cap, n_b, n_f, thresholds=(1.5, 2.0, 3.0)):
    """Dict of arrays (n_sim,) from site counts cb, cf (n_sites, n_sim) and capacities cap (n_sites,).

    rd_ge_<t>: share of the capacity with R_D >= t among the sites with a defined R_D; rd_ge_2_or_emergence: sites with no baseline month
    in drought and some future month count as exceeding, and every site stays in the denominator; mean_dF_pp: capacity-weighted mean of the
    absolute change of the drought frequency F = months / n, in percentage points; share_dF_positive: share of the capacity with F_f > F_b.
    """
    cb, cf = np.asarray(cb), np.asarray(cf)
    cap = np.asarray(cap, dtype=float)
    dfn = cb > 0
    out = {}
    for t in thresholds:
        ge = dfn & (cf * n_b >= t * cb * n_f)
        out[f"rd_ge_{t:g}"] = 100.0 * (cap @ ge) / np.maximum(cap @ dfn, 1e-12)
    emerg = (~dfn) & (cf > 0)
    ge2 = dfn & (cf * n_b >= 2.0 * cb * n_f)
    out["rd_ge_2_or_emergence"] = 100.0 * (cap @ (ge2 | emerg)) / cap.sum()
    d_f = cf / n_f - cb / n_b
    out["mean_dF_pp"] = 100.0 * (cap @ d_f) / cap.sum()
    out["share_dF_positive"] = 100.0 * (cap @ (d_f > 0)) / cap.sum()
    return out


def emergence_counts(cb, cf, cap):
    """(n_sites, GW) with no baseline month in drought (F_b = 0), and the subset with some future month ('emergence')."""
    cb, cf = np.asarray(cb), np.asarray(cf)
    cap = np.asarray(cap, dtype=float)
    f0 = cb == 0
    em = f0 & (cf > 0)
    return int(f0.sum()), float(cap[f0].sum()) / 1000.0, int(em.sum()), float(cap[em].sum()) / 1000.0


def season_starts(rng, n, n_blocks, block, n_total, first_month_index):
    """Block starts (n, n_blocks) in a series of n_total months such that every resampled block begins in the calendar month of its target.

    The target series begins in calendar month `first_month_index` (0 = January of the first year of the source series) and its blocks are
    multiples of 12 months, so every start is congruent to `first_month_index` modulo 12 and fits in the source: start <= n_total - block.
    """
    if block % 12:
        raise ValueError("a season-preserving block must be a multiple of 12 months")
    k_max = (n_total - block - first_month_index) // 12
    if k_max < 0:
        raise ValueError("block does not fit in the series")
    return first_month_index + 12 * rng.integers(0, k_max + 1, size=(n, n_blocks))
