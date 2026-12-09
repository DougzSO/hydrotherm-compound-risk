"""Time-coincident drought-heat events and co-location of the two exposures (review blocks D7 and D9, D231). Pure functions."""

import numpy as np


def run_lengths(flags):
    """Runs of consecutive True per row of a boolean (n, T) array: (row index, length) of every run."""
    f = np.asarray(flags, dtype=bool)
    pad = np.zeros((f.shape[0], 1), dtype=np.int8)
    d = np.diff(np.concatenate([pad, f.astype(np.int8), pad], axis=1), axis=1)
    rs, cs = np.nonzero(d == 1)
    re, ce = np.nonzero(d == -1)
    return rs, ce - cs


def compound_metrics(drought, heat, ok, cap):
    """Capacity-weighted metrics of the months in which a site is in drought and in the heat event.

    drought, heat, ok: boolean (n_sites, T); `ok` marks the months in which the drought index is valid, drought is
    ignored outside it. cap: (n_sites,) capacity in MW.
    """
    ok = np.asarray(ok, dtype=bool)
    d = np.asarray(drought, dtype=bool) & ok
    h = np.asarray(heat, dtype=bool) & ok
    c = d & h
    cap = np.asarray(cap, dtype=float)
    w = cap / cap.sum()
    nv = ok.sum(axis=1).astype(float)
    fd, fh, fc = (x.sum(axis=1) / nv for x in (d, h, c))
    pd_, ph, pc = float(w @ fd), float(w @ fh), float(w @ fc)
    rows, ln = run_lengths(c)
    runs = np.bincount(rows, minlength=len(cap))
    per_month = cap @ c
    return {
        "pct_months_drought": 100 * pd_, "pct_months_heat": 100 * ph, "pct_months_compound": 100 * pc,
        "dependence_ratio": pc / (pd_ * ph) if pd_ * ph > 0 else np.nan,
        "events_per_decade": float(w @ (runs / (nv / 120.0))),
        "mean_duration_months": float((cap[rows] * ln).sum() / cap[rows].sum()) if len(ln) else np.nan,
        "gw_mean_compound": float(per_month.mean() / 1000), "gw_peak_compound": float(per_month.max() / 1000),
        "gw_ever_compound": float(cap[c.any(axis=1)].sum() / 1000),
        "share_gw_ever_compound": float(100 * cap[c.any(axis=1)].sum() / cap.sum()),
    }


def colocation(cb, cf, nb, nf, dheat, cap, rd=2.0, heat_days=30.0):
    """Capacity in each drought x heat category. Drought exposed: R_D >= rd with a baseline drought month.

    cb, cf: months in drought in the baseline and in the future; nb, nf: valid months; dheat: change of the mean annual
    hot days. Sites without a baseline drought month leave the denominator and are reported apart ('emergence' when the
    future has some drought month), as in the fleet null.
    """
    cb, cf, nb, nf = (np.asarray(x, dtype=float) for x in (cb, cf, nb, nf))
    cap = np.asarray(cap, dtype=float)
    hot = np.asarray(dheat, dtype=float) >= heat_days
    defined = cb > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        dr = defined & ((cf / nf) / (cb / nb) >= rd)
    den = cap[defined].sum()
    out = {"gw_defined": den / 1000}
    for name, m in (("both", dr & hot), ("drought_only", dr & ~hot), ("heat_only", defined & ~dr & hot),
                    ("neither", defined & ~dr & ~hot)):
        out[f"gw_{name}"] = cap[m].sum() / 1000
    em = (~defined) & (cf > 0)
    out["gw_emergence"], out["gw_emergence_heat"] = cap[em].sum() / 1000, cap[em & hot].sum() / 1000
    pdr, ph, pb = cap[dr].sum() / den, cap[defined & hot].sum() / den, cap[dr & hot].sum() / den
    out["pct_drought"], out["pct_heat"], out["pct_both"] = 100 * pdr, 100 * ph, 100 * pb
    out["lift"] = pb / (pdr * ph) if pdr * ph > 0 else np.nan
    return out
