"""X6: ENA emulator E3 fit, out-of-sample validation, grid, CI, distribution check and future ENA (D180, D183, D187).

Reads x6_subsystem_map.csv (phase x6_map), the ONS ENA (`raw_dir/validation/ons_ena`), the catchment weights, the obsclim
gswp3-w5e5 qtot and dis (ISIMIP3a) and the ISIMIP3b qtot of `isimip3b_water` of `raw_dir` (read through `x6.water_path` with
the `soc_variant` of params). Nothing under CRAEI_isimip is read. Refuses to run unless the digest of docs/extension/X6_PRERUN.txt
matches the one recomputed from params.yaml (G6). Writes in tables: x6_gates, x6_params, x6_grid, x6_ci, x6_dist_check,
x6_ena_summary, x6_cells, x6_sens_e1, x6_sens_no_itaipu, x6_sens_macro; in x_dir: x6_ena_future.parquet (validated combinations only).
Cache D174: tmp_dir/x6_cache, one .npz per water model, GCM and scenario.
"""

import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from craei import storage
from craei.config import load_datasets, load_params, load_paths
from craei.hazards import x1, x6

REPO = Path(__file__).resolve().parents[1]
MONTHS = pd.date_range("2000-01-01", "2019-12-01", freq="MS")
CACHE_VERSION = 1
FLOAT = "%.10g"


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def check_prerun(params):
    txt = (REPO / "docs" / "extension" / "X6_PRERUN.txt").read_text(encoding="utf-8")
    rec = re.search(r"\n([0-9a-f]{64})\n", txt)
    if rec is None or rec.group(1) != x6.prerun_digest(params):
        raise SystemExit("X6_PRERUN.txt digest differs from the x6_* thresholds and form in params.yaml: stop (G6)")
    log(f"G6 digest {rec.group(1)[:16]}... equals the recomputed one")


def ena_monthly(raw):
    fs = sorted((raw / "validation" / "ons_ena").glob("ENA_Diario_por_Subsistema-*.csv"))
    d = pd.concat([pd.read_csv(f, sep=";", parse_dates=["ena_data"]) for f in fs], ignore_index=True)
    d["id_subsistema"] = d["id_subsistema"].str.strip()
    d["month"] = d["ena_data"].dt.to_period("M").dt.to_timestamp()
    m = d.groupby(["id_subsistema", "month"], as_index=False).agg(ena=("ena_bruta_regiao_mwmed", "mean"), n_days=("ena_data", "nunique"))
    m = m[(m["month"] >= MONTHS[0]) & (m["month"] <= MONTHS[-1])]
    out = {}
    for s in x6.SUBSYSTEMS:
        v = m[m["id_subsistema"] == s].set_index("month").reindex(MONTHS)
        out[s] = v["ena"].to_numpy(float)
        if v["ena"].isna().any() or len(v) != 240:
            raise SystemExit(f"G3: ENA of {s} has missing months")
        if not (v["n_days"].to_numpy() == MONTHS.days_in_month).all():
            raise SystemExit(f"G3: ENA of {s} has months with missing days")
    return out


def membership(map_df, weights, variant_col, exclude_col=None):
    """(cells, 4) 0/1 matrix over the catchment cells of the plants in the map, ordered as x6.SUBSYSTEMS."""
    cells = weights[["cell_lat", "cell_lon"]].drop_duplicates().sort_values(["cell_lat", "cell_lon"]).reset_index(drop=True)
    pos = {(a, b): i for i, (a, b) in enumerate(zip(cells["cell_lat"], cells["cell_lon"]))}
    mem = np.zeros((len(cells), 4), dtype=np.int8)
    sub = map_df if exclude_col is None else map_df[~map_df[exclude_col]]
    sid = dict(zip(sub["plant_uid"], sub[variant_col]))
    for p, a, b in zip(weights["plant_uid"], weights["cell_lat"], weights["cell_lon"]):
        if p in sid:
            mem[pos[(a, b)], x6.SUBSYSTEMS.index(sid[p])] = 1
    return cells, mem


def load_cells_series(path, var, cells, first_year, last_year):
    """(years, months, calendar, values (time, cells)) of `var` at the nearest grid cells, years in range."""
    with xr.open_dataset(path) as ds:
        years, months = ds["time"].dt.year.values, ds["time"].dt.month.values
        keep = np.where(x1.year_month_mask(years, months, first_year, last_year))[0]
        da = ds[var].isel(time=keep).load().sel(lat=xr.DataArray(cells["cell_lat"].to_numpy(), dims="c"),
                                              lon=xr.DataArray(cells["cell_lon"].to_numpy(), dims="c"), method="nearest")
        return years[keep], months[keep], da.values.astype(float), ds["lat"].values, ds["lon"].values


def grid_area(cells, lat_axis, lon_axis, params):
    dlat, dlon = abs(float(np.diff(lat_axis).mean())), abs(float(np.diff(lon_axis).mean()))
    return x6.cell_area_m2(cells["cell_lat"].to_numpy(), dlat, dlon, float(params["x6_earth_radius_m"]["value"])), dlat, dlon


def future_cache(raw, cache_dir, wm, gcm, scenario, var, cells, mem, area, soc, params):
    path = x6.water_path(raw, wm, gcm, scenario, var, soc)
    keys = [f"{a}|{b}" for a, b in zip(cells["cell_lat"], cells["cell_lon"])] + [f"set{i}|{int(mem[:, i].sum())}" for i in range(4)]
    y0, y1 = params["x6_periods"]["value"]["baseline" if scenario == "historical" else "future"]
    sig = x1.signature(keys, [f"{var}|{path.name}|{path.stat().st_size}"], {"years": [y0, y1], "version": CACHE_VERSION, "soc": soc,
                                                                            "density": params["x6_water_density_kg_m3"]["value"],
                                                                            "radius": params["x6_earth_radius_m"]["value"]}, n_rows=0)
    f = cache_dir / f"x6_{wm}_{gcm}_{scenario}_{var}.npz"
    if f.exists():
        z = np.load(f)
        if not x1.cache_mismatch(z, sig):
            return z["years"], z["months"], z["R"]
    years, months, q, la, lo = load_cells_series(path, var, cells, y0, y1)
    R = x6.sum_over_sets(q, area, mem, float(params["x6_water_density_kg_m3"]["value"]))
    storage.assert_heavy_path(f)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, years=years, months=months, R=R, **sig)
    return years, months, R


def metrics_rows(variant, wm_i, wm, sub_i, sub, obs, R, months, halves, thr, params, ci=True):
    rows, ci_rows = [], []
    nb, blk = int(params["x6_n_boot"]["value"]), int(params["x6_block_months"]["value"])
    yrs = np.asarray(MONTHS.year)
    for d, (f0, f1, t0, t1) in halves.items():
        fit, test = (yrs >= f0) & (yrs <= f1), (yrs >= t0) & (yrs <= t1)
        e = x6.evaluate(obs, R, months, fit, test)
        ok = x6.passes(e["r"], e["pbias_pct"], e["nse"], *thr)
        rows.append({"variant": variant, "subsystem": sub, "water_model": wm, "direction": int(d), "a": e["a"], "b": e["b"],
                     "r": e["r"], "pbias_pct": e["pbias_pct"], "nse": e["nse"], "nse_anomaly": e["nse_anomaly"],
                     "n_test": int(test.sum()), "pass_direction": ok})
        if ci:
            seed = list(params["x6_seed_prefix"]["value"]) + [variant, int(d), wm_i + 1, sub_i + 1]
            lo, hi = x6.bootstrap_r(e["anom_obs"], e["anom_sim"], nb, blk, np.random.default_rng(seed))
            ci_rows.append({"variant": variant, "subsystem": sub, "water_model": wm, "direction": int(d), "r": e["r"], "ci_lo": lo,
                            "ci_hi": hi, "n_boot": nb, "block_months": blk, "seed": str(seed)})
    return rows, ci_rows


def worst(df):
    """One row per variant x subsystem x water model: the worse direction of each metric and the verdict of both."""
    g = df.groupby(["variant", "subsystem", "water_model"], sort=False)
    out = g.agg(r=("r", "min"), pbias_abs_max=("pbias_pct", lambda s: float(s.abs().max())), nse=("nse", "min"),
                nse_anomaly=("nse_anomaly", "min"), passes=("pass_direction", "all")).reset_index()
    sg = g["pbias_pct"].apply(lambda s: ",".join(f"{v:+.2f}" for v in s)).reset_index(name="pbias_signed_by_direction")
    return out.merge(sg, on=["variant", "subsystem", "water_model"])


def validated(w):
    """Mandatory SE/CO with at least the minimum number of water models passing."""
    return w[(w["subsystem"] == "SE") & w["passes"]]["water_model"].nunique()


def main():
    t0 = time.time()
    paths, params, datasets = load_paths(), load_params(), load_datasets()
    check_prerun(params)
    raw, proc = Path(paths["raw_dir"]), Path(paths["processed_dir"])
    tab, x_dir, tmp = Path(paths["outputs_tables_dir"]), Path(paths["x_dir"]), Path(paths["tmp_dir"])
    soc = params["x6_soc_variant"]["value"]
    thr = (float(params["x6_r_min"]["value"]), float(params["x6_pbias_max_pct"]["value"]), float(params["x6_nse_min"]["value"]))
    halves = {int(k): v for k, v in params["x6_halves"]["value"].items()}
    months = np.asarray(MONTHS.month)

    ena = ena_monthly(raw)
    log("G3 ENA: 240 months per subsystem, 120 per half, 0 NaN, complete days")
    mp = pd.read_csv(tab / "x6_subsystem_map.csv")
    mp["sens_in"] = mp["sensitivity_exclude"].astype(bool)
    w = pd.read_parquet(proc / "catchment_weights.parquet")
    w = w[w["plant_uid"].isin(set(mp["plant_uid"]))]
    pc = pd.read_parquet(proc / "plant_cell.parquet", columns=["plant_uid", "cell_lat", "cell_lon"]).drop_duplicates("plant_uid")
    pc = pc[pc["plant_uid"].isin(set(mp["plant_uid"]))].merge(mp[["plant_uid", "id_subsistema"]], on="plant_uid")

    cells, mem0 = membership(mp, w, "id_subsistema")
    _, mem2 = membership(mp, w, "id_subsistema", "sens_in")
    _, mem3 = membership(mp, w, "macro_subsystem")
    # E1: distinct output cells of the plants of each subsystem (dis, m3 s-1)
    oc = pc[["cell_lat", "cell_lon"]].drop_duplicates().sort_values(["cell_lat", "cell_lon"]).reset_index(drop=True)
    opos = {(a, b): i for i, (a, b) in enumerate(zip(oc["cell_lat"], oc["cell_lon"]))}
    mem1 = np.zeros((len(oc), 4), dtype=np.int8)
    for a, b, s in zip(pc["cell_lat"], pc["cell_lon"], pc["id_subsistema"]):
        mem1[opos[(a, b)], x6.SUBSYSTEMS.index(s)] = 1

    cell_rows = []
    for v, m in ((0, mem0), (2, mem2), (3, mem3)):
        multi = int((m.sum(1) > 1).sum())
        cell_rows.append({"variant": v, "subsystem": "ALL", "n_cells": int((m.sum(1) > 0).sum()), "cells_in_more_than_one_subsystem": multi,
                          "audit_cells": 1654, "audit_overlap": 486})
        for i, s in enumerate(x6.SUBSYSTEMS):
            cell_rows.append({"variant": v, "subsystem": s, "n_cells": int(m[:, i].sum()), "cells_in_more_than_one_subsystem": int((m[:, i] & (m.sum(1) > 1)).sum()),
                              "audit_cells": np.nan, "audit_overlap": np.nan})
    log(f"G2 cells: union {len(cells)}, overlap primary {cell_rows[0]['cells_in_more_than_one_subsystem']}, macro {cell_rows[10]['cells_in_more_than_one_subsystem']} (audit 486 of 1,654)")

    # obsclim series: R per water model (variants 0, 2, 3 on qtot; variant 1 on dis)
    series = {}  # (variant, wm) -> (240, 4)
    nan_rows = []
    for wm in x6.WATER_MODELS:
        yq, mq, q, la, lo = load_cells_series(x6.obsclim_path(raw, wm, "qtot"), "qtot", cells, 2000, 2019)
        area, dlat, dlon = grid_area(cells, la, lo, params)
        if len(yq) != 240 or not (np.asarray(MONTHS.month) == mq).all():
            raise SystemExit(f"{wm}: obsclim qtot does not have the 240 months of 2000-2019")
        nan_cells = np.isnan(q).any(0)
        for v, m in ((0, mem0), (2, mem2), (3, mem3)):
            series[(v, wm)] = x6.sum_over_sets(q, area, m, float(params["x6_water_density_kg_m3"]["value"]))
        nan_rows.append({"water_model": wm, "cells_with_nan": int(nan_cells.sum()), "cells_with_nan_in_primary_sets": int((nan_cells & (mem0.sum(1) > 0)).sum())})
        yd, md, dq, _, _ = load_cells_series(x6.obsclim_path(raw, wm, "dis"), "dis", oc, 2000, 2019)
        series[(1, wm)] = np.where(np.isfinite(dq), dq, 0.0) @ mem1.astype(float)
        log(f"{wm}: R ready (grid {dlat} x {dlon} deg, NaN cells {int(nan_cells.sum())})")

    rows, ci_rows = [], []
    for v in (0, 1, 2, 3):
        for wi, wm in enumerate(x6.WATER_MODELS):
            for si, s in enumerate(x6.SUBSYSTEMS):
                r_, c_ = metrics_rows(v, wi, wm, si, s, ena[s], series[(v, wm)][:, si], months, halves, thr, params)
                rows += r_
                ci_rows += c_
    res = pd.DataFrame(rows)
    ci = pd.DataFrame(ci_rows)
    wst = worst(res)
    log("metrics and CI done")

    # grid (primary variant only, no power of decision)
    gr = []
    p0 = res[res["variant"] == 0]
    for r_min in params["x6_grid_r"]["value"]:
        for pb in params["x6_grid_pbias_pct"]["value"]:
            for ns in params["x6_grid_nse"]["value"]:
                ok = p0.assign(ok=[x6.passes(a, b, c, r_min, pb, ns) for a, b, c in zip(p0["r"], p0["pbias_pct"], p0["nse"])])
                both = ok.groupby(["subsystem", "water_model"])["ok"].all().reset_index()
                n_se = int(both[both["subsystem"] == "SE"]["ok"].sum())
                gr.append({"r_min": r_min, "pbias_max_pct": pb, "nse_min": ns, "n_pass_of_16": int(both["ok"].sum()),
                           "n_pass_SE": n_se, "n_pass_S": int(both[both["subsystem"] == "S"]["ok"].sum()),
                           "n_pass_NE": int(both[both["subsystem"] == "NE"]["ok"].sum()), "n_pass_N": int(both[both["subsystem"] == "N"]["ok"].sum()),
                           "validated": n_se >= int(params["x6_min_models_secoc"]["value"]),
                           "is_gate_point": bool((r_min, pb, ns) == thr)})
    grid = pd.DataFrame(gr)

    # parameters: per direction (in res) and the full fit of 240 months (the one applied to the GCMs)
    full = []
    for v in (0, 1, 2, 3):
        for wm in x6.WATER_MODELS:
            for si, s in enumerate(x6.SUBSYSTEMS):
                a, b = x6.fit_ols(series[(v, wm)][:, si], ena[s])
                full.append({"variant": v, "subsystem": s, "water_model": wm, "direction": 0, "a": a, "b": b, "n_fit": 240})
    fulld = pd.DataFrame(full)
    prm = pd.concat([res[["variant", "subsystem", "water_model", "direction", "a", "b"]].assign(n_fit=120), fulld], ignore_index=True)

    ok_pri = wst[wst["variant"] == 0]
    n_se = validated(ok_pri)
    is_valid = n_se >= int(params["x6_min_models_secoc"]["value"])
    log(f"primary: SE/CO models passing {n_se} of 4 -> emulator {'VALIDATED' if is_valid else 'NOT validated'} (Z7)")

    # distribution check on the historical GCMs and the future (primary variant, qtot)
    cache_dir = tmp / "x6_cache"
    fp = {(r.subsystem, r.water_model): (r.a, r.b) for r in fulld[fulld["variant"] == 0].itertuples()}
    okc = {(r.subsystem, r.water_model): bool(r.passes) for r in ok_pri.itertuples()}
    dist, fut_rows, fut_months = [], [], []
    P = params["x6_periods"]["value"]
    for wm in x6.WATER_MODELS:
        for gcm in datasets["models"]:
            per = {}
            for sc in datasets["scenarios"]:
                ys, ms, R = future_cache(raw, cache_dir, wm, gcm, sc, "qtot", cells, mem0, grid_area(cells, la, lo, params)[0], soc, params)
                per[sc] = (ys, ms, R)
            for si, s in enumerate(x6.SUBSYSTEMS):
                a, b = fp[(s, wm)]
                ys, ms, R = per["historical"]
                sim = a + b * R[:, si]
                dm = (ys >= P["dist_check"][0]) & (ys <= P["dist_check"][1])
                obs_d = ena[s][(np.asarray(MONTHS.year) <= P["dist_check"][1])]
                sc_s, sc_o = [], []
                for k in range(1, 13):
                    sc_s.append(sim[dm & (ms == k)].mean())
                    sc_o.append(obs_d[months[: len(obs_d)] == k].mean())
                sc_s, sc_o = np.array(sc_s), np.array(sc_o)
                dist.append({"subsystem": s, "water_model": wm, "gcm": gcm, "validated": okc[(s, wm)], "n_months_sim": int(dm.sum()),
                             "mean_sim": sim[dm].mean(), "mean_obs": obs_d.mean(), "mean_ratio": sim[dm].mean() / obs_d.mean(),
                             "sd_sim": sim[dm].std(ddof=1), "sd_obs": obs_d.std(ddof=1), "sd_ratio": sim[dm].std(ddof=1) / obs_d.std(ddof=1),
                             "seasonal_r": float(np.corrcoef(sc_s, sc_o)[0, 1]),
                             "seasonal_rmse_pct_of_obs_mean": float(100 * np.sqrt(((sc_s - sc_o) ** 2).mean()) / obs_d.mean()),
                             "n_negative_months": int((sim[dm] < 0).sum())})
                if is_valid and okc[(s, wm)]:
                    bm = (ys >= P["baseline"][0]) & (ys <= P["baseline"][1])
                    base = sim[bm]
                    bmon = ms[bm]
                    p10c = np.array([np.quantile(base[bmon == k], float(params["x6_p10_quantile"]["value"])) for k in range(1, 13)])
                    p10p = float(np.quantile(base, float(params["x6_p10_quantile"]["value"])))
                    fut_months.append(pd.DataFrame({"subsystem": s, "water_model": wm, "gcm": gcm, "scenario": "historical",
                                                    "month": pd.to_datetime({"year": ys[bm], "month": ms[bm], "day": 1}), "ena_mwmed": base}))
                    for sc in ("ssp126", "ssp370", "ssp585"):
                        yf, mf, Rf = per[sc]
                        sf = a + b * Rf[:, si]
                        fm = (yf >= P["future"][0]) & (yf <= P["future"][1])
                        fut_months.append(pd.DataFrame({"subsystem": s, "water_model": wm, "gcm": gcm, "scenario": sc,
                                                        "month": pd.to_datetime({"year": yf[fm], "month": mf[fm], "day": 1}), "ena_mwmed": sf[fm]}))
                        f = sf[fm]
                        fut_rows.append({"subsystem": s, "water_model": wm, "gcm": gcm, "scenario": sc, "mean_baseline": base.mean(), "mean_future": f.mean(),
                                         "change_mean_pct": 100 * (f.mean() / base.mean() - 1),
                                         "freq_below_p10_calendar_baseline": float((base < p10c[bmon - 1]).mean()),
                                         "freq_below_p10_calendar_future": float((f < p10c[mf[fm] - 1]).mean()),
                                         "freq_below_p10_pooled_baseline": float((base < p10p).mean()),
                                         "freq_below_p10_pooled_future": float((f < p10p).mean()),
                                         "n_negative_future": int((f < 0).sum())})
            log(f"{wm}/{gcm}: distribution check and future done")
    dd = pd.DataFrame(dist)
    med = dd.groupby(["subsystem", "water_model", "validated"], as_index=False)[["mean_ratio", "sd_ratio", "seasonal_r", "seasonal_rmse_pct_of_obs_mean"]].median()
    med["gcm"] = "median_of_5"
    dd = pd.concat([dd, med], ignore_index=True)

    fs = pd.DataFrame(fut_rows)
    if len(fs):
        fs["delta_freq_below_p10_calendar_pp"] = 100 * (fs["freq_below_p10_calendar_future"] - fs["freq_below_p10_calendar_baseline"])
        fs["delta_freq_below_p10_pooled_pp"] = 100 * (fs["freq_below_p10_pooled_future"] - fs["freq_below_p10_pooled_baseline"])
        g = fs.groupby(["subsystem", "water_model", "scenario"])
        summ = g[["change_mean_pct", "delta_freq_below_p10_calendar_pp", "delta_freq_below_p10_pooled_pp"]].agg(["median", "min", "max"])
        summ.columns = ["_".join(c) for c in summ.columns]
        summ = summ.reset_index()
        summ["gcm"] = "median_min_max_of_5"
        fs["label"] = "climate plus forcing change"
        summ["label"] = "climate plus forcing change"
        ena_summary = pd.concat([fs.rename(columns={"change_mean_pct": "change_mean_pct"}), summ], ignore_index=True)
        pd.concat(fut_months, ignore_index=True).to_parquet(storage.assert_heavy_path(x_dir / "x6_ena_future.parquet"), index=False)
    else:
        ena_summary = pd.DataFrame(columns=["subsystem", "water_model", "gcm", "scenario", "change_mean_pct", "label"])

    def out(df, name):
        df.to_csv(tab / name, index=False, lineterminator="\n", float_format=FLOAT)

    wv = wst.assign(direction="worst", scope="worst_of_directions")
    out(pd.concat([res[res["variant"] == 0].assign(scope="direction"), wv[wv["variant"] == 0].rename(columns={"passes": "pass_direction"})], ignore_index=True), "x6_gates.csv")
    out(prm[prm["variant"] == 0], "x6_params.csv")
    out(grid, "x6_grid.csv")
    out(ci[ci["variant"] == 0], "x6_ci.csv")
    out(dd, "x6_dist_check.csv")
    out(ena_summary, "x6_ena_summary.csv")
    out(pd.DataFrame(cell_rows), "x6_cells.csv")
    out(pd.DataFrame(nan_rows), "x6_nan_cells.csv")
    for v, name in ((1, "x6_sens_e1.csv"), (2, "x6_sens_no_itaipu.csv"), (3, "x6_sens_macro.csv")):
        a = res[res["variant"] == v].merge(ci[ci["variant"] == v][["subsystem", "water_model", "direction", "ci_lo", "ci_hi"]],
                                           on=["subsystem", "water_model", "direction"])
        out(pd.concat([a.assign(scope="direction"), wst[wst["variant"] == v].rename(columns={"passes": "pass_direction"}).assign(direction="worst", scope="worst_of_directions")], ignore_index=True), name)
    out(prm[prm["variant"] != 0], "x6_params_sens.csv")
    log(f"done in {time.time() - t0:.0f} s; validated={is_valid}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
