"""Review blocks E2 to E4 (command 73, D232): ONS series against the drought and heat exposure, correlation differences, SPI windows and lags.

Window Jan/2000-Dec/2019 (240 months: ONS and W5E5 in common). Groups SE/CO, S, NE, N (macro-region as the ONS subsystem, as the E3 validation, D144)
and SIN. Hydro by plant (Itaipu b) and operating water-dependent thermal by cell are the E1 populations (scripts/e1_populations.py).
E2: events of high thermal generation (level and detrended) and of low EAR against the events of H (hydro in drought) and T (thermal in drought):
P, conditional probability, D, bootstrap interval (blocks of 12) and circular-shift p, lags 0-3, Holm; episodes of 2001, 2014, 2015 and 2021
(2021 has no W5E5 hazard series, ONS only). E3: paired block-bootstrap differences of the Spearman correlation with ENA (SPEI-12 minus SPI-12,
lag minus lag 0). E4: SPI-6, 12 and 24, lags 0-3, Holm, capacity weights and (SE/CO) equal weight per basin.
Gates: SPI-12 recomputed equals the stored W5E5 series; the national D of H and T over 1986-2014 equals e1_hedge_observed.csv; the Spearman
point estimates of SPEI-12 and SPI-12 against ENA equal e3_spearman.csv (lags 0-3). N and NE carry the O82 flag.
Writes e2_ons_events.csv, e2_episodes.csv, e3_corr_differences.csv and e4_spi_lags_holm.csv to outputs_review_dir.
"""

import importlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_colocation as col  # noqa: E402
import e1_hedge as eh  # noqa: E402
import e1_populations as pops  # noqa: E402

from craei.config import load_params, load_paths  # noqa: E402
from craei.exposure import hedge  # noqa: E402
from craei.review import ons_tests as ot  # noqa: E402
from craei.review import robustness as rb  # noqa: E402
from craei.review.spi import spi_continuous  # noqa: E402
from craei.review.tables import write_review_table  # noqa: E402

w5i = importlib.import_module("e1_w5e5_inputs")
MONTHS = pd.date_range("2000-01-01", "2019-12-01", freq="MS")
ONS_KEY = {"SE/CO": "SE", "S": "S", "NE": "NE", "N": "N"}


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def ons_series(proc_tab, groups):
    """{group: DataFrame indexed by month (2000-2024): thermal_mwmed, ear_pct, ena_mwmed}."""
    d = pd.read_csv(proc_tab / "e1_ons_monthly.csv", parse_dates=["month"])
    out = {}
    for g in groups:
        if g == "SIN":
            x = d.groupby("month").agg(thermal=("thermal_mwmed", "sum"), ena=("ena_bruta_mwmed", "sum"), ear=("ear_end_mwmes", "sum"))
            cap = d.assign(c=d["ear_end_mwmes"] / d["ear_end_pct"] * 100).groupby("month")["c"].sum()
            x["ear_pct"] = 100 * x["ear"] / cap
        else:
            s = d[d["id_subsistema"] == ONS_KEY[g]].set_index("month").sort_index()
            x = pd.DataFrame({"thermal": s["thermal_mwmed"], "ena": s["ena_bruta_mwmed"], "ear_pct": s["ear_end_pct"]})
        out[g] = x
    return out


def ena_anomaly(x):
    """Standardised by calendar month over the window (mean and sd of the same calendar month)."""
    w = x.loc[MONTHS, "ena"]
    cal = w.index.month
    mu, sd = w.groupby(cal).transform("mean"), w.groupby(cal).transform("std")
    return ((w - mu) / sd).to_numpy()


def populations(proc):
    p = pops.load_populations(proc)
    hy = col.region_of_plants(proc, p["hydro"])
    th = col.region_of_plants(proc, p["operating"])
    cfg = load_params()["review_e2_e4_ons"]["value"]["group_of_region"]
    hy["grp"], th["grp"] = hy["macro_region"].map(cfg), th["macro_region"].map(cfg)
    assert hy["grp"].notna().all() and th["grp"].notna().all()
    pl = pd.read_parquet(proc / "plants.parquet", columns=["plant_uid", "basin_id"])
    hy = hy.merge(pl, on="plant_uid", how="left")
    assert hy["basin_id"].notna().all()
    return hy, th


def hazard_shares(proc, hy, th, thr, months):
    """{group: (H, T)} shares in drought (W5E5 SPI-12) over `months`; plus the matrices for the gate."""
    cells = list(th["cell_id"].drop_duplicates())
    row = np.array([cells.index(c) for c in th["cell_id"]])
    w = pd.read_parquet(proc / "w5e5_hydro_spi12.parquet")
    tw = pd.read_parquet(proc / "w5e5_thermal_cells_monthly.parquet", columns=["id", "month", "SPI_12"])
    hf = eh.pivot(w[w["month"].isin(months)], hy["plant_uid"], months, "SPI_12") <= thr
    tf = (eh.pivot(tw[tw["month"].isin(months)], cells, months, "SPI_12") <= thr)[row]
    out = {}
    for g in ("SE/CO", "S", "NE", "N", "SIN"):
        sh = (hy["grp"] == g).to_numpy() if g != "SIN" else np.ones(len(hy), bool)
        st = (th["grp"] == g).to_numpy() if g != "SIN" else np.ones(len(th), bool)
        out[g] = (hedge.weighted_share(hf[sh], hy.loc[sh, "capacity_mw"].to_numpy()),
                  hedge.weighted_share(tf[st], th.loc[st, "capacity_mw"].to_numpy()))
    return out


def gate_national(proc, hy, th, thr, tab):
    s = hazard_shares(proc, hy, th, thr, eh.OBS_MONTHS)["SIN"]
    est = hedge.joint_metrics(hedge.events(s[0], hedge.p90_threshold(s[0])), hedge.events(s[1], hedge.p90_threshold(s[1])))
    ref = pd.read_csv(tab / "e1_hedge_observed.csv")
    ref = ref[(ref["h_channel"] == "spi") & (ref["t_channel"] == "spi") & (ref["fleet"] == "operating")]["D"].iloc[0]
    log(f"gate national D 1986-2014: {est['D']:.6f} against e1_hedge_observed {ref:.6f}")
    assert abs(est["D"] - ref) < 1e-9


def ons_events(x, variant):
    t = x.loc[MONTHS, "thermal"].to_numpy(float)
    e = -x.loc[MONTHS, "ear_pct"].to_numpy(float)
    return (ot.detrend(t) if variant == "detrended" else t), e


def e2_rows(ons, shares, groups, cfg, rng_seed):
    rows, k = [], 0
    for g in groups:
        for var, name in (("level", "thermal_level"), ("detrended", "thermal_detrended"), (None, "ear_low")):
            tser, eser = ons_events(ons[g], var or "level")
            y = eser if var is None else tser
            for hz, hs in zip(("H", "T"), shares[g]):
                for lag in cfg["lags"]:
                    x, yy = ot.lagged(hs, y, lag)
                    h, u = hedge.events(x, hedge.p90_threshold(x)), hedge.events(yy, hedge.p90_threshold(yy))
                    est = hedge.joint_metrics(h, u)
                    rng = np.random.default_rng([23, 73, 2, k])
                    bt = hedge.bootstrap_period(x, yy, "B", None, None, cfg["block"], cfg["n_boot"], rng)
                    lo, hi = hedge.percentile_ci(bt["D"])
                    p = hedge.circular_shift_pvalue(h, u, cfg["n_shift"], np.random.default_rng([23, 73, 3, k]))
                    k += 1
                    rows.append({"group": g, "ons_variable": name, "hazard": hz, "lag": lag, "n": len(x), "P_hazard": est["P_H"], "P_ons": est["P_T"],
                                 "P_joint": est["P_HT"], "P_ons_given_hazard": est["P_T_given_H"], "D": est["D"], "D_lo": lo, "D_hi": hi,
                                 "p_shift_D_gt_1": p, "o82_flag": g in ("N", "NE")})
    out = pd.DataFrame(rows)
    out["p_holm"] = rb.holm(out["p_shift_D_gt_1"].to_numpy())
    return out


def episodes(ons, shares, groups, years):
    rows = []
    for g in groups:
        x = ons[g]
        w = x.loc[MONTHS]
        t, e = w["thermal"].to_numpy(float), -w["ear_pct"].to_numpy(float)
        td = ot.detrend(t)
        thr = {"thermal_level": (t, hedge.p90_threshold(t)), "thermal_detrended": (td, hedge.p90_threshold(td)), "ear_low": (e, hedge.p90_threshold(e))}
        hz = {h: (s, hedge.p90_threshold(s)) for h, s in zip(("H", "T"), shares[g])}
        for yr in years:
            m = x.loc[f"{yr}-01-01":f"{yr}-12-01"]
            row = {"group": g, "year": yr, "thermal_mean_mwmed": m["thermal"].mean(), "ear_min_pct": m["ear_pct"].min(),
                   "ear_min_month": str(m["ear_pct"].idxmin())[:7], "o82_flag": g in ("N", "NE")}
            for name, (ser, p90) in thr.items():
                src = {"thermal_level": x["thermal"], "thermal_detrended": None, "ear_low": -x["ear_pct"]}[name]
                # the trend is only defined on the window, so the detrended event is NaN outside it
                ev = pd.Series(td > p90, index=MONTHS) if src is None else src > p90
                ev = ev.reindex(m.index)
                row[f"months_{name}"] = int(ev.sum()) if ev.notna().all() else np.nan
            for h, (s, p90) in hz.items():
                ev = pd.Series(s > p90, index=MONTHS).reindex(m.index)
                row[f"months_event_{h}"] = int(ev.sum()) if ev.notna().all() else np.nan
                if ev.notna().all():
                    row[f"months_{h}_and_thermal_level"] = int((ev & (m["thermal"] > hedge.p90_threshold(t))).sum())
                    row[f"months_{h}_and_ear_low"] = int((ev & (-m["ear_pct"] > hedge.p90_threshold(e))).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def hydro_spi(proc, hy, scales, fit_kind, clip):
    """{k: (n_plants, 240) continuous SPI-k, "12v0": the stored SPI-12 (continuous accumulation since command 76, D235)}."""
    wb = pd.read_parquet(proc / "water_balance_catchment_w5e5.parquet")
    wb = wb[wb["id"].isin(set(hy["plant_uid"]))][["id", "model", "scenario", "period", "month", "P"]]
    wb = w5i.label_period(wb.drop(columns="period"))
    stored = pd.read_parquet(proc / "w5e5_hydro_spi12.parquet")
    ids = list(hy["plant_uid"])
    out = {"12v0": stored.pivot(index="id", columns="month", values="SPI_12").reindex(index=ids, columns=MONTHS).to_numpy(float)}
    for k in scales:
        s = spi_continuous(wb, k, clip, fit_kind[str(k)] if str(k) in fit_kind else fit_kind[k])
        c = f"SPI_{k}"
        if k == 12:
            mg = s.merge(stored, on=["id", "month"], suffixes=("", "_old")).dropna(subset=[c, "SPI_12_old"])
            d = (mg[c] - mg["SPI_12_old"]).abs()
            log(f"gate SPI-12 continuous vs stored (continuous accumulation, D235): n={len(d)}, max|diff|={d.max():.2e}")
            assert d.max() < 1e-6
        mat = s.pivot(index="id", columns="month", values=c).reindex(index=ids, columns=MONTHS)
        assert not mat.isna().any().any(), f"SPI-{k} undefined in the window"
        out[k] = mat.to_numpy(float)
    return out


def group_index(mat, hy, g, weighting):
    sel = (hy["grp"] == g).to_numpy()
    cap = hy.loc[sel, "capacity_mw"].to_numpy()
    if weighting == "basin":
        return ot.basin_equal_weight(mat[sel], hy.loc[sel, "basin_id"].to_numpy(), cap)
    return (cap[:, None] * mat[sel]).sum(0) / cap.sum()


def main():
    t0 = time.time()
    paths, prm = load_paths(), load_params()
    cfg = prm["review_e2_e4_ons"]["value"]
    proc, tab = Path(paths["processed_dir"]), Path(paths["outputs_tables_dir"])
    rev = Path(paths["outputs_review_dir"])
    thr = float(prm["drought_spei_threshold"]["value"])
    clip = float(prm["spei_clip_bound"]["value"])
    hy, th = populations(proc)
    gate_national(proc, hy, th, thr, tab)
    ons = ons_series(rev, cfg["groups"])
    shares = hazard_shares(proc, hy, th, thr, MONTHS)

    e2 = e2_rows(ons, shares, cfg["groups"], cfg, 0)
    ep = episodes(ons, shares, cfg["groups"], cfg["episodes"])
    log(f"E2: {len(e2)} rows, {len(ep)} episode rows")

    spi = hydro_spi(proc, hy, cfg["spi_scales"], cfg["fit_kind"], clip)
    spei_w = pd.read_parquet(proc / "spei_w5e5.parquet", columns=["id", "month", "SPEI_12"])
    spei_w = spei_w[spei_w["id"].isin(set(hy["plant_uid"]))].pivot(index="id", columns="month", values="SPEI_12")
    spei = spei_w.reindex(index=list(hy["plant_uid"]), columns=MONTHS).to_numpy(float)
    assert not np.isnan(spei).any()
    ref = pd.read_csv(tab / "e3_spearman.csv")
    groups4 = ["SE/CO", "S", "NE", "N"]
    ena = {g: ena_anomaly(ons[g]) for g in groups4}
    # gate: point estimates against the stored E3 correlations
    worst = 0.0
    for g in groups4:
        for name, mat in (("SPEI_12", spei), ("SPI_12", spi["12v0"])):
            x = group_index(mat, hy, g, "capacity")
            for lag in cfg["lags"]:
                xs, ys = ot.lagged(x, ena[g], lag)
                r = ref[(ref["group"] == g) & (ref["index"] == name) & (ref["lag"] == lag)]["rho"].iloc[0]
                worst = max(worst, abs(ot.spearman(xs, ys) - r))
    log(f"gate E3 correlations (lags 0-3) against e3_spearman.csv: max |diff| {worst:.2e}")
    assert worst < 1e-6

    e3, k = [], 0
    for g in groups4:
        xs = {"SPEI_12": group_index(spei, hy, g, "capacity"), "SPI_12": group_index(spi["12v0"], hy, g, "capacity")}
        for lag in cfg["lags"]:
            a, y = ot.lagged(xs["SPEI_12"], ena[g], lag)
            b, _ = ot.lagged(xs["SPI_12"], ena[g], lag)
            r1, r2, d, lo, hi, p = ot.paired_corr_diff(a, b, y, cfg["block"], cfg["n_boot"], np.random.default_rng([23, 73, 4, k]))
            k += 1
            e3.append({"group": g, "comparison": "SPEI_12_minus_SPI_12", "lag": lag, "n": len(y), "rho_a": r1, "rho_b": r2, "diff": d,
                       "ci_lo": lo, "ci_hi": hi, "p": p, "o82_flag": g in ("N", "NE")})
        for name, x in xs.items():
            y0 = ena[g]
            for lag in cfg["lags"][1:]:
                a, y = ot.lagged(x, y0, lag)
                n = len(a)
                # rho(x at t - lag, y at t) - rho(x at t, y at t) on the same months t = lag .. 239
                r1, r2, d, lo, hi, p = ot.paired_corr_diff(a, x[lag:], np.asarray(y), cfg["block"], cfg["n_boot"],
                                                           np.random.default_rng([23, 73, 5, k]))
                k += 1
                e3.append({"group": g, "comparison": f"{name}_lag{lag}_minus_lag0_same_months", "lag": lag, "n": n, "rho_a": r1, "rho_b": r2,
                           "diff": d, "ci_lo": lo, "ci_hi": hi, "p": p, "o82_flag": g in ("N", "NE")})
    e3 = pd.DataFrame(e3)

    e4, k = [], 0
    for weighting, gs in (("capacity", groups4), ("basin", ["SE/CO"])):
        for g in gs:
            for sc in [*cfg["spi_scales"], "12v0"]:
                x = group_index(spi[sc], hy, g, weighting)
                for lag in cfg["lags"]:
                    a, y = ot.lagged(x, ena[g], lag)
                    r, lo, hi, p = ot.corr_with_ci(a, y, cfg["block"], cfg["n_boot"], np.random.default_rng([23, 73, 6, k]))
                    k += 1
                    e4.append({"weighting": weighting, "group": g, "spi_scale": str(sc).replace("12v0", "12_stored"), "lag": lag, "n": len(y), "rho": r, "ci_lo": lo, "ci_hi": hi, "p": p,
                               "o82_flag": g in ("N", "NE")})
    e4 = pd.DataFrame(e4)
    e4["p_holm"] = np.nan
    for w in e4["weighting"].unique():
        m = e4["weighting"] == w
        e4.loc[m, "p_holm"] = rb.holm(e4.loc[m, "p"].to_numpy())
    e4["holm_significant_05"] = e4["p_holm"] < 0.05

    for df, name in ((e2, "e2_ons_events"), (ep, "e2_episodes"), (e3, "e3_corr_differences"), (e4, "e4_spi_lags_holm")):
        write_review_table(df, name, paths)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    m = e2[(e2["lag"] == 0) & (e2["group"].isin(["SE/CO", "S", "SIN"]))]
    print(m[["group", "ons_variable", "hazard", "P_hazard", "P_ons", "P_ons_given_hazard", "D", "D_lo", "D_hi", "p_shift_D_gt_1", "p_holm"]].round(3).to_string(index=False))
    print(ep.round(1).to_string(index=False))
    print(e3[e3["comparison"] == "SPEI_12_minus_SPI_12"].round(3).to_string(index=False))
    print(e4[e4["holm_significant_05"]].round(3).to_string(index=False))
    log(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
