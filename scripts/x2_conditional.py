"""X2, step 3: derating conditional on hydro drought, with a paired block bootstrap (D179, D182 Y5-Y7).

H_t = capacity share of the operating hydro fleet (Itaipu at 7,000 MW, the E1 population) whose 12-month index is <=
drought_spei_threshold. Main indicator: SPI-12 (the E1 control channel for the GCMs, `CONTROL` in e1_hedge.py); range:
SPEI-HS (SPEI_12), SPEI-PM (SPEI_PM_12) and SRI-12 (share per water model, then the median of the 4). Event = H_t > P90 of the
baseline H of the same GCM (E1 variant A). Window 349 months (baseline 1985-12..2014-12, future 2041-12..2070-12).
Statistic: E[derate | H] - E[derate] (GW; ratio secondary), for each scope x class x bound x variant of x2_derate_monthly.parquet.
CI: one moving-block index (12 months) drawn per GCM x indicator x period and applied to H and to every thermal series
(paired), 5,000 draws, 95% percentile interval; across GCMs the median of the per-GCM point, lower and upper bound, with the
minimum and maximum of the point. Seeds default_rng([23, 42, 1, indicator, gcm, period]) (SEEDS.md). The change future minus
baseline uses the draws of the two periods, which are independent.
Tables: x2_h_series.csv, x2_conditional_gcm.csv, x2_conditional.csv, x2_conditional_delta.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from craei.config import load_datasets, load_params, load_paths
from craei.exposure import hedge
from craei.hazards import x2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_populations as pops  # noqa: E402
from x2_derate import BASE_MONTHS, FUT_MONTHS  # noqa: E402

INDICATORS = ["spi", "spei_hs", "spei_pm", "sri"]
MAIN = "spi"
PERIODS = ["historical", "ssp126", "ssp370", "ssp585"]
SEED_ROOT = (23, 42, 1)
KEYS = ["scope", "cls", "bound", "variant"]


def share_series(df, ids, months, col, thr, cap):
    """(months,) capacity-weighted share of plants with `col` <= thr; raises on gaps."""
    m = df.pivot(index="id", columns="month", values=col).reindex(index=list(ids), columns=list(months))
    if m.isna().any().any():
        raise ValueError(f"NaN or missing entries in {col}")
    return hedge.weighted_share(m.to_numpy(float) <= thr, cap)


def h_series(proc, x_dir, hydro, thr, models):
    """{(indicator, gcm, period): share series (349,)}."""
    ids, cap = list(hydro["plant_uid"]), hydro["capacity_mw"].to_numpy(float)
    sp = pd.read_parquet(proc / "spei.parquet", columns=["id", "model", "scenario", "month", "SPEI_12", "SPI_12"],
                         filters=[("scale", "==", "catchment"), ("id", "in", ids)])
    pm = pd.read_parquet(x_dir / "x1_spei_pm.parquet", columns=["id", "model", "scenario", "month", "SPEI_PM_12"],
                         filters=[("scale", "==", "catchment"), ("id", "in", ids)])
    sri = pd.concat([pd.read_parquet(f, columns=["id", "model", "water_model", "scenario", "month", "SRI_12"],
                                     filters=[("scale", "==", "catchment"), ("id", "in", ids)])
                     for f in sorted(x_dir.glob("x1_sri_*.parquet"))], ignore_index=True)
    out = {}
    for g in models:
        for per in PERIODS:
            months = BASE_MONTHS if per == "historical" else FUT_MONTHS
            a = sp[(sp["model"] == g) & (sp["scenario"] == per)]
            out[("spi", g, per)] = share_series(a, ids, months, "SPI_12", thr, cap)
            out[("spei_hs", g, per)] = share_series(a, ids, months, "SPEI_12", thr, cap)
            out[("spei_pm", g, per)] = share_series(pm[(pm["model"] == g) & (pm["scenario"] == per)], ids, months, "SPEI_PM_12", thr, cap)
            s = sri[(sri["model"] == g) & (sri["scenario"] == per)]
            wms = sorted(s["water_model"].unique())
            if len(wms) != 4:
                raise ValueError(f"{g}/{per}: {len(wms)} water models in the SRI, expected 4")
            out[("sri", g, per)] = np.median(
                [share_series(s[s["water_model"] == w], ids, months, "SRI_12", thr, cap) for w in wms], axis=0)
    return out


def agg(df, point, lo, hi, by, extra=()):
    """Across GCMs: median of the point and of the CI bounds, min and max of the point, k of GCMs whose CI excludes 0."""
    df = df.assign(_ex=((df[lo] > 0) | (df[hi] < 0)).astype(int))
    r = df.groupby(by, as_index=False).agg(
        n_gcm=("gcm", "nunique"), point_median=(point, "median"), point_min=(point, "min"), point_max=(point, "max"),
        ci_lo_median=(lo, "median"), ci_hi_median=(hi, "median"), k_ci_excludes_zero=("_ex", "sum"),
        **{f"{c}_median": (c, "median") for c in extra})
    r["is_main_indicator"] = r["indicator"] == MAIN
    return r


def main():
    paths, params, datasets = load_paths(), load_params(), load_datasets()
    proc, x_dir, tab = Path(paths["processed_dir"]), Path(paths["x_dir"]), Path(paths["outputs_tables_dir"])
    thr = float(params["drought_spei_threshold"]["value"])
    n_sim, block = int(params["x2_n_sim"]["value"]), int(params["x2_ci_block_months"]["value"])
    models = datasets["models"]
    hydro = pops.load_populations(proc)["hydro"]
    hs = h_series(proc, x_dir, hydro, thr, models)
    rows = [(i, g, p, str(m.date()), float(v)) for (i, g, p), s in hs.items()
            for m, v in zip(BASE_MONTHS if p == "historical" else FUT_MONTHS, s)]
    pd.DataFrame(rows, columns=["indicator", "gcm", "period", "month", "share"]).to_csv(
        tab / "x2_h_series.csv", index=False, lineterminator="\n")

    mon = pd.read_parquet(x_dir / "x2_derate_monthly.parquet")
    recs, draws = [], {}
    for gi, g in enumerate(models):
        sub = mon[mon["gcm"] == g]
        piv = {per: sub[sub["scenario"] == per].pivot_table(index=KEYS, columns="month", values="derate_gw") for per in PERIODS}
        series_ix = piv["historical"].index
        for per in PERIODS:
            if not piv[per].index.equals(series_ix) or piv[per].shape[1] != 349:
                raise ValueError(f"{g}/{per}: derating series differ ({piv[per].shape})")
        for ii, ind in enumerate(INDICATORS):
            q = hedge.p90_threshold(hs[(ind, g, "historical")])
            for pi, per in enumerate(PERIODS):
                h = hedge.events(hs[(ind, g, per)], q)
                d = piv[per].to_numpy(float)
                cond, unc, diff, ratio = x2.conditional_difference(h, d)
                w = x2.bootstrap_weights(349, block, n_sim, np.random.default_rng([*SEED_ROOT, ii, gi, pi]))
                _, _, bdiff, bratio = x2.conditional_difference(h, d, w)
                draws[(ind, g, per)] = bdiff
                lo, hi = np.nanpercentile(bdiff, 2.5, axis=0), np.nanpercentile(bdiff, 97.5, axis=0)
                rlo, rhi = np.nanpercentile(bratio, 2.5, axis=0), np.nanpercentile(bratio, 97.5, axis=0)
                nn = np.isnan(bdiff).sum(axis=0)
                for k, key in enumerate(series_ix):
                    recs.append({"indicator": ind, "gcm": g, "period": per, **dict(zip(KEYS, key)), "n_h_months": int(h.sum()),
                                 "q_h_baseline_p90": q, "e_derate_given_h_gw": cond[0, k], "e_derate_gw": unc[0, k],
                                 "diff_gw": diff[0, k], "diff_lo": lo[k], "diff_hi": hi[k], "ratio": ratio[0, k],
                                 "ratio_lo": rlo[k], "ratio_hi": rhi[k], "n_nan_draws": int(nn[k])})
        print(f"{g} done", flush=True)
    gcm = pd.DataFrame(recs)
    gcm.to_csv(tab / "x2_conditional_gcm.csv", index=False, lineterminator="\n")

    drows = []
    for ind in INDICATORS:
        for per in PERIODS[1:]:
            for g in models:
                gg = gcm[(gcm["indicator"] == ind) & (gcm["gcm"] == g)]
                b = gg[gg["period"] == "historical"].reset_index(drop=True)
                f = gg[gg["period"] == per].reset_index(drop=True)
                dd = draws[(ind, g, per)] - draws[(ind, g, "historical")]
                lo, hi = np.nanpercentile(dd, 2.5, axis=0), np.nanpercentile(dd, 97.5, axis=0)
                for k in range(len(b)):
                    drows.append({"indicator": ind, "gcm": g, "scenario": per, **{c: b.loc[k, c] for c in KEYS},
                                  "diff_baseline_gw": b.loc[k, "diff_gw"], "diff_future_gw": f.loc[k, "diff_gw"],
                                  "delta_diff_gw": f.loc[k, "diff_gw"] - b.loc[k, "diff_gw"], "delta_lo": lo[k], "delta_hi": hi[k]})
    dg = pd.DataFrame(drows)
    agg(gcm, "diff_gw", "diff_lo", "diff_hi", ["indicator", "period", *KEYS],
        extra=("e_derate_given_h_gw", "e_derate_gw", "ratio", "ratio_lo", "ratio_hi", "n_h_months")).to_csv(
        tab / "x2_conditional.csv", index=False, lineterminator="\n")
    agg(dg, "delta_diff_gw", "delta_lo", "delta_hi", ["indicator", "scenario", *KEYS],
        extra=("diff_baseline_gw", "diff_future_gw")).to_csv(tab / "x2_conditional_delta.csv", index=False, lineterminator="\n")
    print("conditional rows", len(gcm), "delta rows", len(dg))


if __name__ == "__main__":
    main()
