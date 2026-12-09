"""SPI of any accumulation window from monthly precipitation (review block B1, D223).

Same functions as production (`craei.hazards.spei`): rolling sum by group, gamma fit on 1985-2014 of each series
only (Rule 4), standardisation clipped to the configured bound. SPI-12 uses the single baseline fit of the V0
(D54, 12 months remove the seasonality); shorter windows fit one gamma per calendar month (MCKEE; DOESKEN;
KLEIST, 1993), since they keep a seasonal cycle, with the zero-inflated form of EDWARDS; MCKEE (1997) because their dry-season
accumulation is often zero.
"""

import numpy as np
import pandas as pd
from scipy import stats

from craei.hazards import spei

KEYS = ["id", "model", "scenario", "period", "month"]
ZERO_MM = 1e-6  # an accumulated precipitation below this is a zero (dry calendar-month accumulation)


def mixed_gamma_calendar(acc: pd.DataFrame, col: str, clip: float, out_col: str) -> pd.DataFrame:
    """SPI with a zero-inflated gamma per series and calendar month (EDWARDS; MCKEE, 1997).

    H(x) = q + (1 - q) G(x), q = share of zero accumulations in the 1985-2014 baseline, G the gamma (loc 0) fitted to the
    positive baseline values. Needed for short windows, whose dry-season accumulation is often exactly zero (the plain
    gamma of the V0 fails there). Undefined (NaN, never replaced): fewer than `spei.MIN_FIT_SAMPLES` positive baseline values,
    or a failed fit. Baseline data only (Rule 4).
    """
    d = acc.copy()
    d["cal_month"] = d["month"].dt.month
    base = d[(d["period"] == "baseline") & (d["month"] >= f"{spei.BASELINE_START_YEAR}-01-01")].dropna(subset=[col])
    spei._check_baseline_years(base)
    rows = []
    for (i, m, c), g in base.groupby(["id", "model", "cal_month"], sort=False):
        v = g[col].to_numpy(dtype=float)
        pos = v[v > ZERO_MM]
        params = spei._fit_group_mle(pos, stats.gamma, floc=0.0) if len(pos) >= spei.MIN_FIT_SAMPLES else None
        rows.append((i, m, c, (v <= ZERO_MM).mean(), *(params if params is not None else (np.nan, np.nan, np.nan))))
    fit = pd.DataFrame(rows, columns=["id", "model", "cal_month", "q0", "a", "loc", "scale"])
    mg = d.merge(fit, on=["id", "model", "cal_month"], how="left")
    x = mg[col].to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        g_cdf = stats.gamma.cdf(np.where(x > ZERO_MM, x, 1.0), mg["a"].to_numpy(), mg["loc"].to_numpy(), mg["scale"].to_numpy())
    q0 = mg["q0"].to_numpy()
    h = np.where(x > ZERO_MM, q0 + (1 - q0) * g_cdf, q0)
    h = np.where(np.isfinite(mg["a"].to_numpy()) & np.isfinite(x), h, np.nan)
    mg[out_col] = np.clip(stats.norm.ppf(np.clip(h, 1e-10, 1 - 1e-10)), -clip, clip)
    mg.loc[np.isnan(h), out_col] = np.nan
    return mg.drop(columns=["cal_month", "q0", "a", "loc", "scale"])


def _standardize_acc(acc: pd.DataFrame, k: int, clip: float, fit_kind: str) -> pd.DataFrame:
    group_cols = ["id", "model"]
    col = f"x_acc{k}"
    base = acc[(acc["period"] == "baseline") & (acc["month"] >= f"{spei.BASELINE_START_YEAR}-01-01")]
    if fit_kind == "calendar_month":
        out = mixed_gamma_calendar(acc, col, clip, f"SPI_{k}")
    elif fit_kind == "single":
        fitted = spei.fit_baseline_single(base, col, group_cols, spei.gamma_fit_fn)
        out = spei.standardize(acc, col, fitted, group_cols, clip, f"SPI_{k}")
    else:
        raise ValueError(f"unknown fit_kind {fit_kind}")
    return out[KEYS + [f"SPI_{k}"]]


def spi_continuous(bal: pd.DataFrame, k: int, clip: float, fit_kind: str) -> pd.DataFrame:
    """Like `spi_from_precip`, but the k-month sum runs over one continuous monthly series per (id, model).

    `spi_from_precip` accumulates inside each `period` label, so a series split in disjoint blocks (W5E5: 1984, 1985-2014,
    2015-2019) mixes months across the gap (audit, finding 2). Here the accumulation ignores the label; the baseline fit still
    uses the rows labelled "baseline" whose window lies in the baseline. The months of every series must be consecutive.
    """
    src = bal[KEYS + ["P"]].rename(columns={"P": "x"})
    n = src.groupby(["id", "model"])["month"].agg(["min", "max", "count"])
    if (((n["max"].dt.year - n["min"].dt.year) * 12 + n["max"].dt.month - n["min"].dt.month + 1) != n["count"]).any():
        raise ValueError("months are not consecutive")
    acc = spei.accumulate(src.assign(period="continuous", scenario="continuous"), window=k, value_col="x")
    lab = src[["id", "model", "month", "scenario", "period"]]
    acc = acc.drop(columns=["period", "scenario"]).merge(lab, on=["id", "model", "month"], how="left")
    # the baseline fit keeps the sums whose whole window lies in the baseline, as in `spi_from_precip`
    first_full = pd.Timestamp(f"{spei.BASELINE_START_YEAR}-01-01") + pd.DateOffset(months=k - 1)
    early = (acc["period"] == "baseline") & (acc["month"] < first_full)
    acc.loc[early, "period"] = "observed"
    return _standardize_acc(acc, k, clip, fit_kind)


def spi_from_precip(bal: pd.DataFrame, k: int, clip: float, fit_kind: str) -> pd.DataFrame:
    """`bal` has id, model, scenario, period, month, P (baseline rows labelled period == "baseline").

    Returns id, model, scenario, period, month, SPI_<k>.
    """
    group_cols = ["id", "model"]
    src = bal[KEYS + ["P"]].rename(columns={"P": "x"})
    acc = spei.accumulate(src, window=k, value_col="x")
    col = f"x_acc{k}"
    base = acc[(acc["period"] == "baseline") & (acc["month"] >= f"{spei.BASELINE_START_YEAR}-01-01")]
    if fit_kind == "calendar_month":
        out = mixed_gamma_calendar(acc, col, clip, f"SPI_{k}")
    elif fit_kind == "single":
        fitted = spei.fit_baseline_single(base, col, group_cols, spei.gamma_fit_fn)
        out = spei.standardize(acc, col, fitted, group_cols, clip, f"SPI_{k}")
    else:
        raise ValueError(f"unknown fit_kind {fit_kind}")
    return out[KEYS + [f"SPI_{k}"]]
