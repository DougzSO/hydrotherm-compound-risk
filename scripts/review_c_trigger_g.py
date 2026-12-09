"""Review block C (command 72, D227): the low-flow trigger on a grid of quantile x coastal exit x forcing variant, and G split into water,
heat and their overlap.

Part 1 (c_trigger_grid.csv): GW of the water-dependent fleet under the X7 trigger (dis, strict, snap 3 x 3, P of the member's own 1985-2014
calendar month) for quantile 5/10/20%, coastal exit 5/10/25/50 km and the forcing variants 0 (default), 1 (consistent) and 2 (default restricted
to the 3 models of variant 1); aggregated as the X7 (member mean -> median over water models -> median over GCMs). Gate: the P10 members equal
x7_gw_trigger.csv for 10/25/50 km.
Part 2 (c_g_components.csv): for variant 0, P10, 25 km, delta 100%: water component (GW under the trigger), heat component (X2 total, a high,
tasmax), the overlap (heat derating of the units of the plants under the trigger in the same month) and G = water + heat (the X3 sum) and
G net of the overlap; E[G], E[G given H] and the difference (H = SPI-12, E1 series) per GCM and the median of 5. Gates: the water series equals the
X7 national series, the unit-level heat derating of the water scope equals x2_derate_monthly.parquet and the difference of the sum equals
x3_thermal_sum.csv.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_populations as pops  # noqa: E402
import x2_common as common  # noqa: E402
import x3_conditional as x3c  # noqa: E402
import x7_trigger as xt  # noqa: E402

from craei.config import load_datasets, load_params, load_paths  # noqa: E402
from craei.exposure import hedge  # noqa: E402
from craei.hazards import x3, x7  # noqa: E402
from craei.review.tables import write_review_table  # noqa: E402

SOC = {0: ("default", x7.SOC_DEFAULT), 1: ("consistent", x7.SOC_CONSISTENT)}


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def setup(paths, params, datasets):
    raw, root = Path(paths["raw_dir"]), Path(paths["isimip_sets_dir"])
    plants = xt.load_plants(paths)
    f0 = x7.dis_path(raw, root, "h08", datasets["models"][0], "historical")
    with xr.open_dataset(f0) as ds:
        lat, lon = ds["lat"].values, ds["lon"].values
    nlat, nlon = len(lat), len(lon)
    ia = np.abs(lat[None, :] - plants["cell_lat"].to_numpy()[:, None]).argmin(1)
    ib = np.abs(lon[None, :] - plants["cell_lon"].to_numpy()[:, None]).argmin(1)
    own = sorted(set(zip(ia.tolist(), ib.tolist())))
    pcell = {"unique": own, "plant_to_unique": np.array([own.index(c) for c in zip(ia.tolist(), ib.tolist())])}
    uni = sorted({c for a, b in own for c in x7.neighbours(a, b, nlat, nlon, 3)})
    ucol = {c: i for i, c in enumerate(uni)}
    return plants, (nlat, nlon, uni, ucol, pcell), raw, root


def aggregate_grid(mem, fleet, gcms):
    key = ["variant", "quantile", "coast_km", "scenario"]
    g = mem.groupby(key + ["gcm"], as_index=False)["mean_gw"].median()
    w = mem.groupby(key + ["water_model"], as_index=False)["mean_gw"].median()
    rows = []
    for k, gg in g.groupby(key):
        ww = w[(w["variant"] == k[0]) & (w["quantile"] == k[1]) & (w["coast_km"] == k[2]) & (w["scenario"] == k[3])]
        rows.append({"variant": k[0], "quantile": k[1], "coast_km": k[2], "scenario": k[3], "metric": "mean_gw",
                     "median_over_gcms": gg["mean_gw"].median(), "gcm_min": gg["mean_gw"].min(), "gcm_max": gg["mean_gw"].max(),
                     "model_min": ww["mean_gw"].min(), "model_max": ww["mean_gw"].max(), "fleet_gw": fleet[k[2]],
                     "fraction": gg["mean_gw"].median() / fleet[k[2]]})
    out = pd.DataFrame(rows)
    inc = []
    for (v, q, km), gg in g.groupby(["variant", "quantile", "coast_km"]):
        b = gg[gg["scenario"] == "baseline"].set_index("gcm")["mean_gw"]
        for sc in x3.SCEN:
            d = (gg[gg["scenario"] == sc].set_index("gcm")["mean_gw"] - b).reindex(gcms)
            inc.append({"variant": v, "quantile": q, "coast_km": km, "scenario": sc, "metric": "increment_gw", "median_over_gcms": d.median(),
                        "gcm_min": d.min(), "gcm_max": d.max(), "model_min": np.nan, "model_max": np.nan, "fleet_gw": fleet[km],
                        "fraction": d.median() / fleet[km], "k_gcm_up": int((d > 0).sum())})
    return pd.concat([out, pd.DataFrame(inc)], ignore_index=True)


def main():
    t0 = time.time()
    paths, params, datasets = load_paths(), load_params(), load_datasets()
    cfg = params["review_c_trigger"]["value"]
    tab, x_dir, tmp = Path(paths["outputs_tables_dir"]), Path(paths["x_dir"]), Path(paths["tmp_dir"])
    gcms = datasets["models"]
    xt.COASTS = [int(k) for k in cfg["coast_km"]]
    plants, grid, raw, root = setup(paths, params, datasets)
    cache_dir = tmp / "x7_cache"
    cons = list(params["x7_soc_consistent_models"]["value"])
    fleet = {km: float(plants.loc[plants["dist_km"] >= km, "capacity_gw"].sum()) for km in xt.COASTS}
    log(f"plants {len(plants)}, fleet GW by coastal exit: {fleet}")
    pidx = grid[4]["plant_to_unique"]
    rows, held = [], {}
    for v, models in ((0, xt.WATER_MODELS), (1, cons)):
        tag, soc = SOC[v]
        for wm in models:
            for gcm in gcms:
                data = xt.member_data(tag, soc, wm, gcm, params, raw, root, cache_dir, grid[2])
                for q in cfg["quantiles"]:
                    rule = {"q": float(q), "le": False, "snap": True, "years": None}
                    r = xt.run_member(tag, soc, wm, gcm, plants, grid, params, raw, root, cache_dir, rule=rule, data=data)
                    for ci, km in enumerate(xt.COASTS):
                        for sc in xt.SCENARIOS:
                            rows.append({"variant": v, "quantile": q, "coast_km": km, "scenario": xt.LABEL[sc], "water_model": wm, "gcm": gcm,
                                         "mean_gw": float(r["gw"][sc][:, ci].mean())})
                    if v == 0 and abs(q - 0.10) < 1e-12:  # per-plant trigger of the primary member, for the overlap
                        cols = np.array([grid[3][c] for c in r["chosen"]])
                        trig = {}
                        for sc in xt.SCENARIOS:
                            ys, ms, vf = data[sc]
                            trig[sc] = (x7.trigger(vf[:, cols], ms, r["p10"])[:, pidx], r["months"][sc], r["gw"][sc][:, xt.COASTS.index(25)])
                        held[(wm, gcm)] = trig
            log(f"variant {v} {wm}: done")
    mem = pd.DataFrame(rows)
    mem2 = mem[(mem["variant"] == 0) & (mem["water_model"].isin(cons))].assign(variant=2)
    mem = pd.concat([mem, mem2], ignore_index=True)

    ref = pd.read_csv(tab / "x7_gw_trigger.csv").query("level == 'member'")
    gate = 0.0
    for v in (0, 1, 2):
        a = mem[(mem["quantile"].round(2) == 0.10) & (mem["variant"] == v) & (mem["coast_km"] != 5)]
        b = ref[ref["variant"] == v].rename(columns={"mean_gw": "ref"})[["variant", "coast_km", "scenario", "water_model", "gcm", "ref"]]
        m = a.merge(b, on=["variant", "coast_km", "scenario", "water_model", "gcm"])
        assert len(m) == len(a), (v, len(m), len(a))
        gate = max(gate, float((m["mean_gw"] - m["ref"]).abs().max()))
    assert gate < 1e-7, gate  # x7_gw_trigger.csv is written with 10 significant digits
    log(f"gate OK: the P10 members reproduce x7_gw_trigger.csv, max diff {gate:.1e} (csv has 10 significant digits)")
    grid_tab = aggregate_grid(mem, {**fleet}, gcms)

    # ---- part 2: G split ------------------------------------------------------------------------------------------
    u = common.load_units()
    uw = u[u["scope"] == "water"]
    ap = common.class_params(params)
    a_high = np.array([ap[c][1] for c in uw["cls"]])
    ex = pd.read_parquet(x_dir / "x2_excess.parquet")
    mon = pd.read_parquet(x_dir / "x2_derate_monthly.parquet")
    nat = pd.read_parquet(x_dir / "x7_national_monthly.parquet")
    hydro = pops.load_populations(Path(paths["processed_dir"]))["hydro"]
    H, _, _ = x3c.h_arrays(Path(paths["processed_dir"]), x_dir, tmp, hydro, float(params["drought_spei_threshold"]["value"]), gcms)
    ii = x3.INDICATORS.index("spi")
    cell_sorted = sorted(u["cell_id"].unique())
    cix = {c: i for i, c in enumerate(cell_sorted)}
    uw_cell = uw["cell_id"].map(cix).to_numpy()
    uw_w = uw["capacity_gw"].to_numpy() * a_high / 100.0
    p_of_unit = pd.Series(range(len(plants)), index=plants["plant_uid"]).reindex(uw["plant_uid"]).to_numpy()
    assert not np.isnan(p_of_unit).any(), "water unit of a plant outside the X7 plants"
    p_of_unit = p_of_unit.astype(int)
    elig = (plants["dist_km"].to_numpy() >= 25).astype(float)
    cap_p = plants["capacity_gw"].to_numpy()
    per_lab = {"baseline": "historical", **{s: s for s in x3.SCEN}}
    series = {}  # (gcm, wm, period) -> dict of 349 series
    gate_heat = 0.0
    for gi, g in enumerate(gcms):
        for per, scen in per_lab.items():
            months = x3.window_index(per)
            e = ex[(ex["gcm"] == g) & (ex["scenario"] == scen)]
            e = e[e["month"].isin(months)].pivot(index="month", columns="cell_id", values="excess_tasmax_c").sort_index()
            assert list(e.columns) == cell_sorted and len(e) == 349
            du = e.to_numpy()[:, uw_cell] * uw_w[None, :]  # (349, units)
            dplant = np.zeros((349, len(plants)))
            np.add.at(dplant.T, p_of_unit, du.T)
            tot = mon[(mon["gcm"] == g) & (mon["scenario"] == scen) & (mon["scope"] == "water") & (mon["cls"] == "all") & (mon["bound"] == "high")
                      & (mon["variant"] == "tasmax")].sort_values("month")["derate_gw"].to_numpy()
            gate_heat = max(gate_heat, float(np.abs(du.sum(axis=1) - tot).max()))
            heat_total = mon[(mon["gcm"] == g) & (mon["scenario"] == scen) & (mon["scope"] == "total") & (mon["cls"] == "all") & (mon["bound"] == "high")
                             & (mon["variant"] == "tasmax")].sort_values("month")["derate_gw"].to_numpy()
            for wm in xt.WATER_MODELS:
                t, mths, gw25 = held[(wm, g)][scen]
                keep = np.isin(pd.DatetimeIndex(mths).astype("datetime64[ns]"), pd.DatetimeIndex(months).astype("datetime64[ns]"))
                tt = t[keep].astype(float)
                water = (tt * (cap_p * elig)[None, :]).sum(axis=1)
                ref_w = x3c.x7_series(nat, 0, wm, g, 25, per)
                assert np.abs(water - ref_w).max() < 1e-9, (g, wm, per)
                overlap = (tt * elig[None, :] * dplant).sum(axis=1)
                series[(g, wm, per)] = {"water": water, "heat": heat_total, "overlap": overlap, "g_sum": water + heat_total,
                                        "g_net": water + heat_total - overlap}
    assert gate_heat < 1e-9, gate_heat
    log(f"gates OK: water series equal x7_national_monthly, unit-level heat derating equals x2_derate_monthly (max diff {gate_heat:.1e})")

    comp = ["water", "heat", "overlap", "g_sum", "g_net"]
    rec = []
    for gi, g in enumerate(gcms):
        qh = hedge.p90_threshold(H[ii, gi, 0])
        for pi, per in enumerate(["baseline", *x3.SCEN]):
            h = hedge.events(H[ii, gi, pi], qh)
            for c in comp:
                s = np.median(np.stack([series[(g, wm, per)][c] for wm in xt.WATER_MODELS]), axis=0)
                cond, unc = float(s[h].mean()), float(s.mean())
                rec.append({"level": "gcm", "gcm": g, "scenario": per, "component": c, "E_G_gw": unc, "E_G_given_H_gw": cond, "diff_gw": cond - unc,
                            "n_H_months": int(h.sum())})
    gc = pd.DataFrame(rec)
    ref3 = pd.read_csv(tab / "x3_thermal_sum.csv")
    ref3 = ref3[(ref3["level"] == "gcm") & (ref3["indicator"] == "spi") & (ref3["coast_km"] == 25) & (ref3["delta_pct"] == 100) & (ref3["variant"] == 0)]
    chk = gc[gc["component"] == "g_sum"].merge(ref3[["gcm", "scenario", "diff", "unc", "cond"]], on=["gcm", "scenario"])
    assert len(chk) == len(gcms) * 4
    e3 = float(max((chk["diff_gw"] - chk["diff"]).abs().max(), (chk["E_G_gw"] - chk["unc"]).abs().max()))
    assert e3 < 1e-8, e3
    log(f"gate OK: G sum equals x3_thermal_sum.csv (max diff {e3:.1e})")
    med = gc.groupby(["scenario", "component"], as_index=False).agg(
        E_G_gw=("E_G_gw", "median"), E_G_given_H_gw=("E_G_given_H_gw", "median"), diff_gw=("diff_gw", "median"),
        diff_gcm_min=("diff_gw", "min"), diff_gcm_max=("diff_gw", "max"), n_H_months=("n_H_months", "median"))
    med.insert(0, "gcm", "median_of_5")
    med.insert(0, "level", "median_of_5_gcms")
    out = pd.concat([gc, med], ignore_index=True)
    for c in ("E_G_gw", "diff_gw"):  # change against the baseline, per GCM and for the median row
        base = out[out["scenario"] == "baseline"].set_index(["gcm", "component"])[c]
        out["d_" + c] = out.apply(lambda r, b=base, c=c: r[c] - b.loc[(r["gcm"], r["component"])], axis=1)
    write_review_table(grid_tab, "c_trigger_grid", paths)
    write_review_table(out, "c_g_components", paths)
    pd.set_option("display.width", 250)
    m = grid_tab[(grid_tab["metric"] == "increment_gw") & (grid_tab["scenario"] == "ssp370") & (grid_tab["coast_km"] == 25)]
    print(m[["variant", "quantile", "median_over_gcms", "gcm_min", "gcm_max", "k_gcm_up"]].round(3).to_string(index=False))
    print(med[med["scenario"].isin(["baseline", "ssp370"])].round(3).to_string(index=False))
    log(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
