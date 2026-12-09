"""E1 follow-up: circular-shift test with whole-year lags versus arbitrary monthly lags.

The test of D > 1 in e1_hedge.py shifts the thermal event series by any lag in [12, n - 12]
months, which also breaks the alignment of the calendar month. Here both nulls are computed
exactly, by enumerating every admissible lag, on the stored series of e1_hedge_series.csv:

  arbitrary : lags 12, 13, ..., n - 12          (as in e1_hedge.py, enumerated not sampled)
  year      : lags 12, 24, ..., n - 12          (keeps the calendar month aligned, so the null is
                                                 independence conditional on the season)

p = (1 + #{D_null >= D_obs}) / (1 + number of lags). With whole-year lags there are only n/12 - 1
distinct shifts (28 for 348 months, 29 for 360), so the smallest attainable p is 1/29 = 0.034 (348 months)
or 1/30 = 0.033 (360 months).
Main pair (SPI-12, SPI-12), operating fleet; variants A (baseline P90 fixed) and B (own P90).
Reads e1_hedge_series.csv; writes e1_shift_years.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from craei.config import load_paths
from craei.exposure import hedge

PAIR = ("spi", "spi")
FLEET = "operating"


def d_null(h, u, lags):
    n = len(h)
    shifted = u[(np.arange(n)[None, :] + np.asarray(lags)[:, None]) % n]
    return hedge.joint_metrics(np.broadcast_to(h, shifted.shape), shifted)["D"]


def p_value(h, u, lags):
    d_obs = hedge.joint_metrics(h, u)["D"]
    if np.isnan(d_obs):
        return np.nan, np.nan
    dn = d_null(h, u, lags)
    return float(d_obs), float((1 + np.nansum(dn >= d_obs - 1e-12)) / (1 + len(lags)))


def main():
    tab = Path(load_paths()["outputs_tables_dir"])
    s = pd.read_csv(tab / "e1_hedge_series.csv")
    hs = s[(s["series"] == "H") & (s["channel"] == PAIR[0])].set_index(["model", "period"])
    ts = s[(s["series"] == "T") & (s["fleet"] == FLEET) & (s["channel"] == PAIR[1])].set_index(["model", "period"])
    rows = []
    for (model, period) in sorted(hs.index.unique()):
        h = hs.loc[(model, period)].sort_values("t")["value"].to_numpy()
        u = ts.loc[(model, period)].sort_values("t")["value"].to_numpy()
        n = len(h)
        base = (model, "baseline")
        qh0 = hedge.p90_threshold(hs.loc[base]["value"].to_numpy()) if base in hs.index else np.nan
        qt0 = hedge.p90_threshold(ts.loc[base]["value"].to_numpy()) if base in ts.index else np.nan
        for variant in ("A", "B"):
            if period == "observed" and variant == "A":
                continue
            qh = qh0 if variant == "A" else hedge.p90_threshold(h)
            qt = qt0 if variant == "A" else hedge.p90_threshold(u)
            he, ue = hedge.events(h, qh), hedge.events(u, qt)
            d_obs, p_arb = p_value(he, ue, range(12, n - 12 + 1))
            _, p_yr = p_value(he, ue, range(12, n - 12 + 1, 12))
            rows.append({"model": model, "period": period, "variant": variant, "n_months": n,
                         "D": d_obs, "p_arbitrary_lags": p_arb, "p_year_lags": p_yr,
                         "n_lags_year": len(range(12, n - 12 + 1, 12))})
    out = pd.DataFrame(rows)
    out.to_csv(tab / "e1_shift_years.csv", index=False)
    pd.set_option("display.width", 200)
    print(out[out["variant"] == "B"].round(4).to_string(index=False))
    gcm = out[out["model"] != "w5e5"]
    print("\nshare of model x period with p < 0.05 (arbitrary / year lags):")
    print(gcm.groupby(["period", "variant"]).apply(
        lambda g: pd.Series({"arbitrary": (g.p_arbitrary_lags < 0.05).mean(),
                             "year": (g.p_year_lags < 0.05).mean(),
                             "n": len(g)}), include_groups=False).round(2).to_string())


if __name__ == "__main__":
    main()
