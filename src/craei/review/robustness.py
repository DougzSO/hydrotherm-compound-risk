"""Robustness of the hedge dependence D (review blocks B1, B2, B4; D223). Pure functions, no I/O.

All of it is exploratory post-hoc and reuses `craei.exposure.hedge` for the event and D definitions.
"""

import numpy as np
import pandas as pd

from craei.exposure import hedge


def grid_metrics(h_share, t_share, q_h, q_t) -> dict:
    """P(H), P(T), P(H and T), P(T|H), D of two share series with fixed event thresholds (strict exceedance)."""
    m = hedge.joint_metrics(hedge.events(h_share, q_h), hedge.events(t_share, q_t))
    out = {k: float(m[k]) for k in hedge.METRICS}
    out.update({"q_H": float(q_h), "q_T": float(q_t), "n_months": int(len(h_share)), "q_zero": bool(q_h == 0 or q_t == 0)})
    return out


def runs(x) -> list[tuple[int, int]]:
    """(start, end) inclusive index pairs of the runs of True in a boolean series."""
    x = np.asarray(x, dtype=bool)
    if not x.any():
        return []
    d = np.diff(np.concatenate([[0], x.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def decluster(rs: list[tuple[int, int]], gap: int) -> list[tuple[int, int]]:
    """Merge runs separated by fewer than `gap` months without a joint event (independent episodes)."""
    out: list[list[int]] = []
    for s, e in rs:
        if out and s - out[-1][1] - 1 < gap:
            out[-1][1] = e
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def n_effective(x, max_lag: int) -> float:
    """n / (1 + 2 sum rho_k) over lags 1..max_lag, cut at the first non-positive autocorrelation; NaN if x is constant."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    xc = x - x.mean()
    var = (xc * xc).sum()
    if var == 0:
        return float("nan")
    s = 0.0
    for k in range(1, min(max_lag, n - 1) + 1):
        rho = (xc[:-k] * xc[k:]).sum() / var
        if rho <= 0:
            break
        s += rho
    return float(n / (1 + 2 * s))


def episode_stats(h_share, t_share, h_ev, t_ev, gap: int, max_lag: int) -> dict:
    """Joint-event episodes: months, raw runs, declustered episodes, duration, severity and effective sample size."""
    joint = np.asarray(h_ev, bool) & np.asarray(t_ev, bool)
    sev = (np.asarray(h_share, float) + np.asarray(t_share, float)) / 2
    rs = runs(joint)
    ep = decluster(rs, gap)
    dur = [e - s + 1 for s, e in rs]
    ep_dur = [e - s + 1 for s, e in ep]
    return {"n_months": len(joint), "n_joint_months": int(joint.sum()), "n_runs": len(rs), "n_episodes": len(ep),
            "mean_run_months": float(np.mean(dur)) if dur else float("nan"), "max_run_months": max(dur) if dur else 0,
            "mean_episode_span_months": float(np.mean(ep_dur)) if ep_dur else float("nan"),
            "mean_run_severity": float(np.mean([sev[s:e + 1].sum() for s, e in rs])) if rs else float("nan"),
            "n_eff_joint": n_effective(joint.astype(float), max_lag),
            "n_eff_H": n_effective(np.asarray(h_ev, float), max_lag), "n_eff_T": n_effective(np.asarray(t_ev, float), max_lag)}


def holm(p) -> np.ndarray:
    """Holm (1979) step-down adjusted p-values; NaN entries stay NaN and do not count as tests."""
    p = np.asarray(p, dtype=float)
    adj = np.full(len(p), np.nan)
    ok = np.flatnonzero(~np.isnan(p))
    order = ok[np.argsort(p[ok])]
    m = len(order)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[j]))
        adj[j] = run
    return adj


def simultaneous_intervals(draws: np.ndarray, est: np.ndarray, alpha: float) -> pd.DataFrame:
    """Simultaneous intervals for m estimates from joint bootstrap draws (n_sim, m).

    bonferroni: percentile interval at alpha / m. max_t: est +/- t* se, t* the 1 - alpha quantile of
    max_r |draw_r - est_r| / se_r over the draws with no NaN; lower bound clipped at 0 (D >= 0).
    """
    n_sim, m = draws.shape
    lo_b = np.nanpercentile(draws, 100 * alpha / (2 * m), axis=0)
    hi_b = np.nanpercentile(draws, 100 * (1 - alpha / (2 * m)), axis=0)
    complete = ~np.isnan(draws).any(axis=1)
    se = np.nanstd(draws, axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        tmax = np.nanmax(np.abs(draws[complete] - est) / se, axis=1) if complete.any() and (se > 0).all() else np.array([np.nan])
    tstar = float(np.nanquantile(tmax, 1 - alpha)) if not np.isnan(tmax).all() else float("nan")
    return pd.DataFrame({"sim_lo_bonferroni": lo_b, "sim_hi_bonferroni": hi_b, "sim_lo_maxt": np.maximum(est - tstar * se, 0.0),
                         "sim_hi_maxt": est + tstar * se, "maxt_critical": tstar, "se_boot": se, "n_boot_complete": int(complete.sum())})
