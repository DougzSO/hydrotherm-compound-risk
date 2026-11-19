"""Helpers of the x2 phase: derating of thermal capacity by ambient temperature (D179, D182).

Daily loss = min(1, a x max(0, T - T_ref)) with `a` in % per degree C divided by 100; derated GW = capacity x the
monthly mean of the daily losses. While the cap of 100% never acts (gate G3) the monthly mean is linear in `a`, so the
phase stores the monthly mean of max(0, T - T_ref) per cell, which does not depend on `a`, and applies the range of `a`
afterwards. Nothing here draws random numbers except `bootstrap_weights`, which takes the generator as an argument.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from craei.exposure import hedge

KELVIN_OFFSET_C = 273.15
CLASSES = ("gas", "steam", "union", "engine")


# ---- loss --------------------------------------------------------------------------------------------------
def daily_loss(t_c, a_pct_per_c: float, t_ref_c: float = 15.0):
    """Fraction of capacity lost on a day: min(1, a/100 x max(0, T - T_ref)); `a` in % per degree C."""
    return np.minimum(1.0, a_pct_per_c / 100.0 * np.maximum(0.0, np.asarray(t_c, dtype=float) - t_ref_c))


def excess_c(t_c, t_ref_c: float = 15.0):
    """max(0, T - T_ref) in degrees C (the part of the loss that does not depend on `a`)."""
    return np.maximum(0.0, np.asarray(t_c, dtype=float) - t_ref_c)


def monthly_mean(index: pd.DatetimeIndex, values: np.ndarray):
    """(month starts, (months, cells) mean over the days of each calendar month) of daily `values` (days, cells).

    Every day weighs the same, so 28 and 29 February and 30 and 31 day months follow the calendar of the file.
    """
    ym = index.year.values * 100 + index.month.values
    order = np.unique(ym)
    out = np.vstack([np.asarray(values[ym == k], dtype=float).mean(axis=0) for k in order])
    months = pd.DatetimeIndex([pd.Timestamp(year=int(k // 100), month=int(k % 100), day=1) for k in order])
    return months, out


def derate_gw(capacity_gw, a_pct_per_c: float, monthly_excess):
    """Derated GW per month: sum over units of capacity x a/100 x monthly mean excess of the unit's cell.

    `capacity_gw` (units,), `monthly_excess` (months, units) already mapped to the unit's cell.
    """
    return (np.asarray(monthly_excess, dtype=float) * np.asarray(capacity_gw, dtype=float)[None, :]).sum(axis=1) * a_pct_per_c / 100.0


# ---- unit classes ---------------------------------------------------------------------------------------------
def classify_units(fuel_class: pd.Series, technology: pd.Series, by_technology: dict, without_technology: dict) -> pd.Series:
    """D179 class of each unit: by the GEM Technology when it maps (also multi-fuel units); bioenergy has no
    Technology and takes `without_technology['bioenergy']`; any other unit without a mapped technology
    (`unknown`) takes `without_technology['other']`. A technology label that is not in the map is an error."""
    tech = technology.astype("string")
    out = pd.Series(index=fuel_class.index, dtype="object")
    for i in fuel_class.index:
        t = tech.loc[i]
        if pd.isna(t):
            out.loc[i] = without_technology["bioenergy"] if fuel_class.loc[i] == "bioenergy" else without_technology["other"]
        elif t in by_technology:
            out.loc[i] = by_technology[t]
        elif t == "unknown":
            out.loc[i] = without_technology["other"]
        else:
            raise ValueError(f"GEM technology {t!r} is not in x2_class_by_technology")
    return out


# ---- paired bootstrap -------------------------------------------------------------------------------------------
def bootstrap_weights(n: int, block: int, n_sim: int, rng) -> np.ndarray:
    """(n_sim, n) counts: how many times each month enters each moving-block resample.

    One index matrix is drawn (`hedge.mbb_indices`) and applied to the H series and to every thermal series, so the
    pairing between them is kept. A statistic of the resample is a ratio of two products `W @ x`.
    """
    idx = hedge.mbb_indices(n, block, n_sim, rng)
    w = np.zeros((n_sim, n), dtype=np.float64)
    rows = np.repeat(np.arange(n_sim), n)
    np.add.at(w, (rows, idx.ravel()), 1.0)
    return w


def conditional_difference(h_event: np.ndarray, d: np.ndarray, w: np.ndarray | None = None):
    """E[d | H] - E[d] and E[d | H] / E[d] for series d (series, n) and the event vector h (n,).

    Without `w` the point estimate on the observed months; with `w` (n_sim, n) the same on every resample,
    returning arrays (n_sim, series). A resample with no H month gives NaN. E[d] is the plain mean of d.
    """
    h = np.asarray(h_event, dtype=float)
    d = np.atleast_2d(np.asarray(d, dtype=float))
    if w is None:
        w = np.ones((1, d.shape[1]))
    with np.errstate(invalid="ignore", divide="ignore"):
        cond = (w @ (h[:, None] * d.T)) / (w @ h)[:, None]
        unc = (w @ d.T) / w.sum(axis=1)[:, None]
        diff = cond - unc
        ratio = cond / unc
    return cond, unc, diff, ratio
