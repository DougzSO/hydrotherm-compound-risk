"""X8: the five pre-registered sensitivities of the X7 trigger and their propagation to the C1 of the X7 in the X3 (D195, docs/extension/X8_PRERUN.txt).

On the X7 primary (default soc_variant: histsoc baseline and 2015soc future, 4 water models, 5 GCMs, 25 km, GW under the trigger, delta 10 to 100%):
S1 P5, S2 P20, S3 at or below the P10, S4 own cell without the 3 x 3 snap, S5 P10 of 2000-2014 (15 values per calendar month) with the trigger evaluated
over 1985-2014. The primary is recomputed by the same code (rule None) and is compared with the published series. Sensitivities are compared by
increments and ratios future over baseline, never by levels (P2). Materiality (P3): the S5 median increment outside the 95% CI of the primary increment
of x7_ci.csv in at least one scenario. P6: for each sensitivity the C1 of the X7 in the X3 (H by the SPI-12, delta 100%, 25 km, window of 349 months,
paired bootstrap of K8, seeds [23, 48, 1, sensitivity, scenario, GCM]). Refuses to run unless the digest of docs/extension/X8_PRERUN.txt matches params.yaml.
Cache D174: the dis windows of tmp_dir/x7_cache (x7_trigger.member_cache). Writes x8_gw_trigger, x8_derate, x8_ci, x8_materiality, x8_p10_zero, x8_nosnap,
x8_x3_c1 and x8_sanity.
"""

import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from craei.config import load_datasets, load_params, load_paths
from craei.exposure import hedge
from craei.hazards import x3, x7, x8

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_populations as pops  # noqa: E402
import x3_conditional as x3c  # noqa: E402
import x7_trigger as xt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FLOAT = "%.10g"
SCEN_L = {"historical": "baseline", "ssp126": "ssp126", "ssp370": "ssp370", "ssp585": "ssp585"}


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def check_prerun(params):
    txt = (REPO / "docs" / "extension" / "X8_PRERUN.txt").read_text(encoding="utf-8")
    rec = re.search(r"\n([0-9a-f]{64})\n", txt)
    if rec is None or rec.group(1) != x8.prerun_digest(params):
        raise SystemExit("X8_PRERUN.txt digest differs from the x8_* settings in params.yaml: stop (G8)")
    log(f"G8 digest {rec.group(1)[:16]}... equals the recomputed one")


def build_grid(plants, raw, root, gcm0):
    f0 = x7.dis_path(raw, root, "h08", gcm0, "historical")
    with xr.open_dataset(f0) as ds:
        lat, lon = ds["lat"].values, ds["lon"].values
    nlat, nlon = len(lat), len(lon)
    ia = np.abs(lat[None, :] - plants["cell_lat"].to_numpy()[:, None]).argmin(1)
    ib = np.abs(lon[None, :] - plants["cell_lon"].to_numpy()[:, None]).argmin(1)
    own = sorted(set(zip(ia.tolist(), ib.tolist())))
    pcell = {"unique": own, "plant_to_unique": np.array([own.index(c) for c in zip(ia.tolist(), ib.tolist())])}
    uni = sorted({c for a, b in own for c in x7.neighbours(a, b, nlat, nlon, 3)})
    ucol = {c: i for i, c in enumerate(uni)}
    return (nlat, nlon, uni, ucol, pcell), lat, lon


def monthly_median(res, sens, models, gcm, sc, ci=0):
    """(months, median over the water models of the monthly GW under the trigger at the 25 km scope)."""
    ms = res[(sens, models[0], gcm)]["months"][sc]
    arr = np.stack([res[(sens, wm, gcm)]["gw"][sc][:, ci] for wm in models])
    for wm in models:
        if not (res[(sens, wm, gcm)]["months"][sc] == ms).all():
            raise ValueError("months differ among water models")
    return pd.DatetimeIndex(ms), np.median(arr, axis=0)


def agg_summary(vals):
    v = np.asarray(vals, dtype=float)
    return float(np.median(v)), float(v.min()), float(v.max())


def main():
    t0 = time.time()
    paths, params, datasets = load_paths(), load_params(), load_datasets()
    check_prerun(params)
    raw, tab, tmp = Path(paths["raw_dir"]), Path(paths["outputs_tables_dir"]), Path(paths["tmp_dir"])
    x_dir, proc = Path(paths["x_dir"]), Path(paths["processed_dir"])
    root = Path(paths["isimip_sets_dir"])
    gcms = datasets["models"]
    models = list(xt.WATER_MODELS)
    sc_ = params["x7_scope"]["value"]
    xt.COASTS = [int(sc_["coastal_exit_km"])] + [int(k) for k in sc_["sensitivity_coastal_km"]]
    km0 = xt.COASTS[0]
    plants = xt.load_plants(paths)
    grid, lat, lon = build_grid(plants, raw, root, gcms[0])
    nlat, nlon, uni, ucol, pcell = grid
    p2c = pcell["plant_to_unique"]
    cap_all = plants["capacity_gw"].to_numpy()
    cap_25 = cap_all * (plants["dist_km"].to_numpy() >= km0)
    fleet25 = float(cap_25.sum())
    log(f"plants {len(plants)}, {cap_all.sum():.3f} GW, fleet at {km0} km {fleet25:.4f} GW")
    cache_dir = tmp / "x7_cache"

    res = {}
    for wm in models:
        for gcm in gcms:
            data = xt.member_data("default", x7.SOC_DEFAULT, wm, gcm, params, raw, root, cache_dir, uni)
            for sens in x8.SENS:
                rl = None if sens == "primary" else x8.rule(params, sens)
                r = xt.run_member("default", x7.SOC_DEFAULT, wm, gcm, plants, grid, params, raw, root, cache_dir, rule=rl, data=data)
                r.pop("cell_trig_baseline_any", None)
                res[(sens, wm, gcm)] = r
        log(f"{wm}: 5 GCMs x 6 rules done")
    sanity = []

    # the primary recomputed by the same code against the published monthly series (G1)
    nat = pd.read_parquet(x_dir / "x7_national_monthly.parquet")
    nat = nat[(nat["variant"] == 0) & (nat["coast_km"] == km0)]
    err = 0.0
    for wm in models:
        for gcm in gcms:
            for sc in xt.SCENARIOS:
                pub = nat[(nat["water_model"] == wm) & (nat["gcm"] == gcm) & (nat["scenario"] == SCEN_L[sc])].sort_values("month")["gw_trigger"].to_numpy()
                err = max(err, float(np.abs(res[("primary", wm, gcm)]["gw"][sc][:, 0] - pub).max()))
    sanity.append({"item": "primary_vs_published_monthly_series_max_abs", "sensitivity": "primary", "value": err, "detail": "x7_national_monthly.parquet, variant 0, 25 km, 20 members x 4 periods x 360 months"})

    # ---- G2: baseline months under the trigger of each cell-member-calendar-month ----------------------------
    for sens in x8.SENS:
        r0 = res[(sens, models[0], gcms[0])]
        rl = None if sens == "primary" else x8.rule(params, sens)
        q = float(params["x7_trigger_quantile"]["value"]) if rl is None else rl["q"]
        le = False if rl is None else rl["le"]
        exp = x8.expected_below(r0["n_window"], q, le)
        counts = {"as_expected": 0, "zero_p10": 0, "tie": 0, "nan_cell": 0, "other": 0}
        total = 0
        for wm in models:
            for gcm in gcms:
                r = res[(sens, wm, gcm)]
                nb = r["n_below"]
                total += nb.size
                ok = nb == exp
                zero = r["zero"] & ~ok
                tie = r["tie"] & ~ok & ~zero
                nan = ~r["valid"][None, :].repeat(12, 0) & ~ok
                nan_only = nan & ~zero & ~tie
                other = ~ok & ~zero & ~tie & ~nan_only
                counts["as_expected"] += int(ok.sum())
                counts["zero_p10"] += int(zero.sum())
                counts["tie"] += int(tie.sum())
                counts["nan_cell"] += int(nan_only.sum())
                counts["other"] += int(other.sum())
        sanity.append({"item": f"baseline_months_under_trigger_{sens}", "sensitivity": sens, "value": counts["other"],
                       "detail": f"expected {exp} of {r0['n_window']} per calendar month; cell-member-calendar-months {total}: {counts}"})

    # ---- x8_gw_trigger -----------------------------------------------------------------------------------------
    rows = []
    for sens in x8.SENS:
        for wm in models:
            for gcm in gcms:
                r = res[(sens, wm, gcm)]
                for sc in xt.SCENARIOS:
                    g = r["gw"][sc][:, 0]
                    rows.append({"sensitivity": sens, "water_model": wm, "gcm": gcm, "scenario": SCEN_L[sc], "mean_gw": g.mean(), "fleet_gw": fleet25, "mean_fraction": g.mean() / fleet25})
    mem = pd.DataFrame(rows)
    gcm_l = mem.groupby(["sensitivity", "scenario", "gcm"], as_index=False)[["mean_gw", "mean_fraction"]].median()
    wm_l = mem.groupby(["sensitivity", "scenario", "water_model"], as_index=False)[["mean_gw", "mean_fraction"]].median()
    summ = []

    def inc_ratio(sens):
        g = gcm_l[gcm_l["sensitivity"] == sens]
        b = g[g["scenario"] == "baseline"].set_index("gcm")
        out = {}
        for sc in x3.SCEN:
            f = g[g["scenario"] == sc].set_index("gcm")
            out[sc] = {"increment_gw": (f["mean_gw"] - b["mean_gw"]).reindex(gcms), "increment_pp": ((f["mean_fraction"] - b["mean_fraction"]) * 100).reindex(gcms),
                       "ratio_future_over_baseline": (f["mean_gw"] / b["mean_gw"]).reindex(gcms)}
        return out

    incs = {s: inc_ratio(s) for s in x8.SENS}
    for sens in x8.SENS:
        for sc in ["baseline", *x3.SCEN]:
            for col in ("mean_gw", "mean_fraction"):
                g = gcm_l[(gcm_l["sensitivity"] == sens) & (gcm_l["scenario"] == sc)][col]
                w = wm_l[(wm_l["sensitivity"] == sens) & (wm_l["scenario"] == sc)][col]
                summ.append({"sensitivity": sens, "scenario": sc, "metric": col, "median_over_gcms": g.median(), "gcm_min": g.min(), "gcm_max": g.max(), "model_min": w.min(), "model_max": w.max()})
        for sc in x3.SCEN:
            for k, v in incs[sens][sc].items():
                m, lo, hi = agg_summary(v)
                summ.append({"sensitivity": sens, "scenario": sc, "metric": k, "median_over_gcms": m, "gcm_min": lo, "gcm_max": hi, "model_min": np.nan, "model_max": np.nan})
            if sens != "primary":
                for k, v in incs[sens][sc].items():
                    d = v - incs["primary"][sc][k]
                    m, lo, hi = agg_summary(d)
                    summ.append({"sensitivity": sens, "scenario": sc, "metric": f"{k}_minus_primary_per_gcm", "median_over_gcms": m, "gcm_min": lo, "gcm_max": hi, "model_min": np.nan, "model_max": np.nan})
    summ = pd.DataFrame(summ)
    gcm_out = gcm_l.assign(level="gcm_median_over_models", water_model="")
    out = pd.concat([mem.assign(level="member"), gcm_out, summ.assign(level="summary")], ignore_index=True)
    out.to_csv(tab / "x8_gw_trigger.csv", index=False, lineterminator="\n", float_format=FLOAT)

    # ---- x8_derate (delta scaling of the means and increments, 25 km) ----------------------------------------------
    der = []
    for r in summ[summ["metric"].isin(["mean_gw", "increment_gw", "increment_gw_minus_primary_per_gcm"])].itertuples():
        for d in params["x7_delta_pct"]["value"]:
            der.append({"sensitivity": r.sensitivity, "scenario": r.scenario, "measure": r.metric, "delta_pct": d, "gw_median": r.median_over_gcms, "gw_gcm_min": r.gcm_min, "gw_gcm_max": r.gcm_max,
                        "derate_gw_median": float(x7.derate_gw(r.median_over_gcms, d)), "derate_gw_gcm_min": float(x7.derate_gw(r.gcm_min, d)), "derate_gw_gcm_max": float(x7.derate_gw(r.gcm_max, d)),
                        "derate_pct_of_eligible_fleet_median": 100 * float(x7.derate_gw(r.median_over_gcms, d)) / fleet25})
    pd.DataFrame(der).to_csv(tab / "x8_derate.csv", index=False, lineterminator="\n", float_format=FLOAT)

    # ---- x8_ci: monthly national fraction (H6 of the X7), median of the water models of each GCM ----------------
    nb_, blk, lvl = int(params["x7_n_boot"]["value"]), int(params["x7_block_months"]["value"]), float(params["x7_ci_level"]["value"])
    pre_ci = params["x8_seed"]["value"]["prefix_ci"]
    ci_rows, pts = [], {}
    for sens in x8.SENS:
        for sc in x3.SCEN:
            per = []
            for gi, gcm in enumerate(gcms):
                _, fb = monthly_median(res, sens, models, gcm, "historical")
                _, ff = monthly_median(res, sens, models, gcm, sc)
                fb, ff = fb / fleet25, ff / fleet25
                seed = x8.seed_ci(pre_ci, sens, sc, gi + 1)
                b = x7.bootstrap_means(fb, ff, nb_, blk, np.random.default_rng(seed), lvl)
                for st in ("baseline", "future", "diff"):
                    pt, lo, hi = b[st]
                    ci_rows.append({"sensitivity": sens, "scenario": sc, "gcm": gcm, "stat": st, "point_fraction": pt, "lo_fraction": lo, "hi_fraction": hi, "point_gw": pt * fleet25, "lo_gw": lo * fleet25,
                                    "hi_gw": hi * fleet25, "point_pp": pt * 100, "lo_pp": lo * 100, "hi_pp": hi * 100, "n_boot": nb_, "block_months": blk, "seed": str(seed)})
                    per.append((st, pt, lo, hi))
            for st in ("baseline", "future", "diff"):
                a = np.array([x[1:] for x in per if x[0] == st])
                m = np.median(a, axis=0)
                ci_rows.append({"sensitivity": sens, "scenario": sc, "gcm": "median_of_5", "stat": st, "point_fraction": m[0], "lo_fraction": m[1], "hi_fraction": m[2], "point_gw": m[0] * fleet25,
                                "lo_gw": m[1] * fleet25, "hi_gw": m[2] * fleet25, "point_pp": m[0] * 100, "lo_pp": m[1] * 100, "hi_pp": m[2] * 100, "n_boot": nb_, "block_months": blk, "seed": ""})
                if st == "diff":
                    pts[(sens, sc)] = float(m[0] * 100)
    cdf = pd.DataFrame(ci_rows)
    cdf.to_csv(tab / "x8_ci.csv", index=False, lineterminator="\n", float_format=FLOAT)

    # ---- x8_materiality (P3) -----------------------------------------------------------------------------------------
    pub = pd.read_csv(tab / "x7_ci.csv")
    pub = pub[(pub["variant"] == 0) & (pub["stat"] == "diff") & (pub["gcm"] == "median_of_5")].set_index("scenario")
    mrows = []
    crit = params["x8_materiality"]["value"]["sensitivity"]
    for sens in x8.SENS[1:]:
        for sc in x3.SCEN:
            lo, hi = float(pub.loc[sc, "lo_fraction"]) * 100, float(pub.loc[sc, "hi_fraction"]) * 100
            mrows.append({"sensitivity": sens, "scenario": sc, "role": "criterion" if sens == crit else "information_only", "sensitivity_median_increment_pp": pts[(sens, sc)],
                          "primary_median_increment_pp": pts[("primary", sc)], "published_primary_median_increment_pp": float(pub.loc[sc, "point_fraction"]) * 100,
                          "primary_ci_lo_pp": lo, "primary_ci_hi_pp": hi, "outside_primary_ci": x8.material(pts[(sens, sc)], lo, hi)})
    mdf = pd.DataFrame(mrows)
    verdict = [{"sensitivity": s, "scenario": "any_of_3", "role": "criterion" if s == crit else "information_only", "outside_primary_ci": bool(mdf[mdf["sensitivity"] == s]["outside_primary_ci"].any()),
                "n_scenarios_outside": int(mdf[mdf["sensitivity"] == s]["outside_primary_ci"].sum())} for s in x8.SENS[1:]]
    pd.concat([mdf, pd.DataFrame(verdict)], ignore_index=True).to_csv(tab / "x8_materiality.csv", index=False, lineterminator="\n", float_format=FLOAT)
    # x7_ci.csv keeps 10 significant digits (D194 M1): the difference is read against half a unit of the last published digit
    half = [0.5 * 10.0 ** (np.floor(np.log10(abs(float(pub.loc[sc, "point_fraction"])))) - 9) * 100 for sc in x3.SCEN]
    ratio = max(abs(pts[("primary", sc)] - float(pub.loc[sc, "point_fraction"]) * 100) / h for sc, h in zip(x3.SCEN, half))
    sanity.append({"item": "primary_increment_pp_vs_published_ratio_to_half_unit", "sensitivity": "primary", "value": float(ratio),
                   "detail": "median of 5 GCMs of the per-GCM increment: this run against x7_ci.csv (variant 0), as a ratio to half a unit of the last published digit (10 significant digits)"})

    # ---- x8_p10_zero (S3 and the other rules; P4) and x8_nosnap (S4; P5) -------------------------------------------
    zr = []
    for sens in x8.SENS:
        for wm in models:
            n_pm, gws, gws25, anyp, allp = 0, [], [], set(), set()
            cnt = np.zeros(len(plants), dtype=int)
            for gcm in gcms:
                r = res[(sens, wm, gcm)]
                zp = r["zero"].any(0)[p2c]
                n_pm += int(zp.sum())
                cnt += zp.astype(int)
                gws.append(float(cap_all[zp].sum()))
                gws25.append(float(cap_25[zp].sum()))
                anyp |= set(np.where(zp)[0].tolist())
                allp |= set(np.where(r["zero"].all(0)[p2c])[0].tolist())
            zr.append({"kind": "summary", "sensitivity": sens, "water_model": wm, "plants_with_zero_p10_any_month": len(anyp), "plant_members_with_zero_p10": n_pm,
                       "plants_zero_p10_in_all_12_months": len(allp), "gw_whole_fleet_mean_over_gcms": float(np.mean(gws)), "gw_eligible_25km_mean_over_gcms": float(np.mean(gws25))})
            for i in np.where(cnt > 0)[0]:
                zr.append({"kind": "plant", "sensitivity": sens, "water_model": wm, "plant_uid": plants.loc[i, "plant_uid"], "capacity_gw": float(cap_all[i]), "dist_km": float(plants.loc[i, "dist_km"]),
                           "eligible_25km": bool(plants.loc[i, "dist_km"] >= km0), "n_gcm_members_with_zero_p10": int(cnt[i])})
    pd.DataFrame(zr).to_csv(tab / "x8_p10_zero.csv", index=False, lineterminator="\n", float_format=FLOAT)

    nr = []
    for wm in models:
        cnt_nan, cnt_zero = np.zeros(len(plants), dtype=int), np.zeros(len(plants), dtype=int)
        for gcm in gcms:
            r = res[("S4", wm, gcm)]
            cnt_nan += (~r["valid"])[p2c].astype(int)
            cnt_zero += (r["always_zero"] & r["valid"])[p2c].astype(int)
        for kind, cnt in (("no_valid_discharge", cnt_nan), ("always_zero_baseline", cnt_zero)):
            idx = np.where(cnt > 0)[0]
            gw_g = []
            for g in gcms:
                rr = res[("S4", wm, g)]
                msk = (~rr["valid"]) if kind == "no_valid_discharge" else (rr["always_zero"] & rr["valid"])
                gw_g.append(float(cap_all[msk[p2c]].sum()))
            nr.append({"kind": "summary", "reason": kind, "water_model": wm, "plants_any_gcm": len(idx), "gw_any_gcm": float(cap_all[idx].sum()), "plant_members": int(cnt.sum()),
                       "gw_mean_over_gcms": float(np.mean(gw_g))})
            for i in idx:
                nr.append({"kind": "plant", "reason": kind, "water_model": wm, "plant_uid": plants.loc[i, "plant_uid"], "capacity_gw": float(cap_all[i]), "cell_lat": float(plants.loc[i, "cell_lat"]),
                           "cell_lon": float(plants.loc[i, "cell_lon"]), "dist_km": float(plants.loc[i, "dist_km"]), "plant_members": int(cnt[i])})
    # a NaN discharge never fires and a discharge never falls strictly below a P10 of zero: these plants stay in the GW of the fleet and never fire (strict rule)
    pd.DataFrame(nr).to_csv(tab / "x8_nosnap.csv", index=False, lineterminator="\n", float_format=FLOAT)

    # ---- x8_x3_c1: the C1 of the X7 in the X3 under each sensitivity (P6) -----------------------------------------
    c1 = params["x8_x3_c1"]["value"]
    thr = float(params["drought_spei_threshold"]["value"])
    n_sim, block = int(params["x3_ci"]["value"]["n_sim"]), int(params["x3_ci"]["value"]["block_months"])
    pre_c1 = params["x8_seed"]["value"]["prefix_c1"]
    hydro = pops.load_populations(proc)["hydro"]
    H, _, _ = x3c.h_arrays(proc, x_dir, tmp, hydro, thr, gcms)
    ph = ["baseline", *x3.SCEN]
    recs = []
    for sens in x8.SENS:
        for gi, gcm in enumerate(gcms):
            q = hedge.p90_threshold(H[0, gi, 0])
            h_members, d_members, seeds = {}, {}, {}
            for pi, per in enumerate(ph):
                sc = "historical" if per == "baseline" else per
                ms, g = monthly_median(res, sens, models, gcm, sc)
                keep = ms.isin(x3.window_index(per))
                if keep.sum() != x3.N_MONTHS or not (ms[keep] == x3.window_index(per)).all():
                    raise ValueError("window mismatch (G3 of the X3)")
                h_members[per] = [{"event": hedge.events(H[0, gi, pi], q)}]
                d_members[per] = [g[keep][None, :] * float(c1["delta_pct"]) / 100.0]
                seeds[per] = x8.seed_c1(pre_c1, sens, per, gi + 1)
            pt, dr, ex = x3c.run_block(h_members, d_members, seeds, n_sim, block)
            for rec in x3c.emit([{"family": "x7", "coast_km": km0, "delta_pct": int(c1["delta_pct"])}], pt, dr, ex):
                recs.append({**rec, "variant": x8.SENS_CODE[sens], "indicator": "spi", "gcm": gcm, "scope": None, "cls": None, "bound": None, "tvariant": None})
        log(f"C1 of the X3 under {sens}: 5 GCMs done")
    long = pd.DataFrame(recs)
    long["level"] = "gcm"
    agg = x3c.aggregate(long)
    agg["level"] = "median_of_5_gcms"
    allr = pd.concat([long, agg], ignore_index=True)
    allr.insert(0, "sensitivity", allr["variant"].map({v: k for k, v in x8.SENS_CODE.items()}))
    cols = ["level", "sensitivity", "scenario", "gcm", "p_h", "n_h", *[f"{k}{s}" for k in x3c.STATS for s in ("", "_lo", "_hi")], *[f"d_{k}{s}" for k in x3c.STATS for s in ("", "_lo", "_hi")],
            "diff_min", "diff_max", "d_diff_min", "d_diff_max", "n_gcm", "k_ci_excludes_zero_diff", "k_ci_excludes_zero_d_diff"]
    allr = allr[cols]
    allr["forcing_label"] = params["x8_output"]["value"]["label"]
    allr.to_csv(tab / "x8_x3_c1.csv", index=False, lineterminator="\n", float_format=FLOAT)
    # the primary under the new seeds has the point of the X3 (G1 of the X3 propagation)
    x3t = pd.read_csv(tab / "x3_conditional.csv")
    x3t = x3t[(x3t["level"] == "gcm") & (x3t["indicator"] == "spi") & (x3t["coast_km"] == km0) & (x3t["delta_pct"] == 100)]
    mine = allr[(allr["level"] == "gcm") & (allr["sensitivity"] == "primary")]
    m = mine.merge(x3t, on=["gcm", "scenario"], suffixes=("", "_x3"))
    sanity.append({"item": "primary_c1_point_vs_x3_conditional_max_abs", "sensitivity": "primary",
                   "value": float(max((m[k] - m[f"{k}_x3"]).abs().max() for k in ("cond", "unc", "diff"))), "detail": f"{len(m)} rows, E[G|H], E[G] and the difference of x3_conditional (variant 0, SPI-12, 25 km, delta 100%)"})
    pd.DataFrame(sanity).to_csv(tab / "x8_sanity.csv", index=False, lineterminator="\n", float_format=FLOAT)
    log(f"done in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
