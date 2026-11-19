"""X10: sensitivity of the capacity under the X7 trigger and of the X3 coincidence to the water-dependence classification (D205, D211).

Variants (config/x10.yaml): V0 base, V1 steam bioenergy out of the water-dependent class, V2 combined cycle counted at f = 1/3. A variant changes only
the capacity weight of the units of the water-dependent fleet: the trigger flags of X7 (same 20 members, same cache) and the X2 total component of the
X3 sum are those of the base. Delta 100%, coastal exit 25 km, hydro indicator SPI-12.

Order of work: (1) the fleets of the three variants (x10_fleets.csv); (2) V0 through the same code path as X7 and X3, and gate G1 (V0 must reproduce
x7_gw_trigger.csv and x3_thermal_sum.csv; stop otherwise); (3) V1 and V2. Refuses to run unless the digest of docs/extension/X10_PRERUN.txt matches.
Writes x10_fleets, x10_gw_trigger, x10_coincidence, x10_gates (tables). Reads, never writes, the X7 and X3 tables.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml

from craei.config import CONFIG_DIR, load_datasets, load_params, load_paths
from craei.hazards import x2, x3, x7
from craei.hazards import x10 as v10

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_populations as pops  # noqa: E402
import x2_common as common  # noqa: E402
import x3_conditional as X3  # noqa: E402
import x7_trigger as X7  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
INPUTS = ["x2_unit_class.csv", "x7_coast.csv", "x7_gw_trigger.csv", "x3_thermal_sum.csv"]
GATES = []


def log(msg):
    print(msg, flush=True)


def gate(g, item, value, threshold, ok):
    GATES.append({"gate": g, "item": item, "value": value, "threshold": threshold, "status": "PASS" if ok else "FAIL"})
    log(f"{g} {item}: {value} (threshold {threshold}) {'PASS' if ok else 'FAIL'}")
    if not ok:
        pd.DataFrame(GATES).to_csv(TAB / "x10_gates.csv", index=False, lineterminator="\n")
        raise SystemExit(f"gate {g} failed: {item}")


def check_prerun(cfg, tab, x_dir):
    txt = (REPO / "docs" / "extension" / "X10_PRERUN.txt").read_text(encoding="utf-8")
    rec = re.search(r"\n([0-9a-f]{64})\n", txt)
    ins = [tab / n for n in INPUTS]
    if rec is None or rec.group(1) != v10.prerun_digest(cfg, Path(__file__), ins):
        raise SystemExit("X10_PRERUN.txt digest differs from the x10 settings, the script or the inputs: stop")
    log(f"digest {rec.group(1)[:16]}... equals the recomputed one")


def variant_plants(units, coast, cfgv, base_ids):
    """Plants of the water fleet with the capacity weighted by the variant; one row per plant of the base, zero capacity allowed."""
    w = units[units["scope"] == "water"].copy()
    w["weight"] = v10.unit_weights(w["fuel_class"], w["technology"], cfgv["bioenergy_weight"], cfgv["combined_cycle_weight"])
    w["cap_v"] = w["capacity_gw"] * w["weight"]
    p = w.groupby("plant_uid", as_index=False).agg(capacity_gw=("cap_v", "sum"), cell_lat=("cell_lat", "first"), cell_lon=("cell_lon", "first"),
                                                    units=("weight", lambda s: int((s > 0).sum())))
    p = p.merge(coast[["plant_uid", "dist_km"]], on="plant_uid", how="left").sort_values("plant_uid").reset_index(drop=True)
    if list(p["plant_uid"]) != list(base_ids) or p["dist_km"].isna().any():
        raise SystemExit("plants of a variant differ from the plants of the base or lack a coast distance")
    return p


def fleets_table(plants_by_variant):
    rows = []
    for v, p in plants_by_variant.items():
        far = p[(p["dist_km"] >= 25) & (p["capacity_gw"] > 0)]
        rows.append({"variant": v, "water_fleet_gw": p["capacity_gw"].sum(), "units": int(p["units"].sum()), "plants": int((p["capacity_gw"] > 0).sum()),
                     "fleet_25km_gw": far["capacity_gw"].sum(), "plants_25km": len(far)})
    return pd.DataFrame(rows)


def x7_aggregate(series, fleet25, gcms):
    """series {(wm, gcm, scen): (months, gw at 25 km)} -> x7-style summary (mean GW, fraction, increments) over GCMs; same rules as x7_trigger.py."""
    rows = [{"scenario": X7.LABEL[sc], "water_model": wm, "gcm": g, "mean_gw": gw.mean(), "mean_fraction": gw.mean() / fleet25}
            for (wm, g, sc), (_, gw) in series.items()]
    mem = pd.DataFrame(rows)
    lvl = mem.groupby(["scenario", "gcm"], as_index=False)[["mean_gw", "mean_fraction"]].median()
    out = []
    for sc, g in lvl.groupby("scenario"):
        for col in ("mean_gw", "mean_fraction"):
            out.append({"scenario": sc, "metric": col, "median_over_gcms": g[col].median(), "gcm_min": g[col].min(), "gcm_max": g[col].max(), "k_gcm_delta_positive": np.nan})
    b = lvl[lvl["scenario"] == "baseline"].set_index("gcm")
    for sc in X7.SSPS:
        f = lvl[lvl["scenario"] == sc].set_index("gcm")
        for col, name in (("mean_gw", "increment_gw"), ("mean_fraction", "increment_fraction")):
            d = (f[col] - b[col]).reindex(gcms)
            out.append({"scenario": sc, "metric": name, "median_over_gcms": d.median(), "gcm_min": d.min(), "gcm_max": d.max(), "k_gcm_delta_positive": int((d > 0).sum())})
    return pd.DataFrame(out)


def coincidence(series, params, datasets, H, mon, ind="spi"):
    """X3 family x7 and sum (X2 total, a high, tasmax) at 25 km and delta 100% for one variant: per GCM (long) and median over the 5 GCMs."""
    models = datasets["models"]
    n_sim, block = int(params["x3_ci"]["value"]["n_sim"]), int(params["x3_ci"]["value"]["block_months"])
    prefix = params["x3_seed"]["value"]["prefix"]
    per_x2 = {"baseline": "historical", **{s: s for s in x3.SCEN}}
    ii = x3.INDICATORS.index(ind)
    wms = sorted({k[0] for k in series})
    recs = []
    for gi, g in enumerate(models):
        sub = mon[mon["gcm"] == g]
        x2row = {}
        for per in X3.PERIODS:
            p = sub[sub["scenario"] == per_x2[per]].pivot_table(index=X3.KEYS, columns="month", values="derate_gw")
            if not X3.same_index(p.columns, x3.window_index(per)) or p.isna().any().any():
                raise ValueError(f"X2 {g}/{per}: months differ from the window or NaN")
            x2row[per] = p.loc[[X3.X2_PRIMARY]].to_numpy(float)[0]
        seeds = {per: x3.seed(prefix, 0, ind, per, gi + 1) for per in X3.PERIODS}
        q = X3.hedge.p90_threshold(H[ii, gi, 0])
        h_members = {per: [{"event": X3.hedge.events(H[ii, gi, pi], q)}] for pi, per in enumerate(X3.PERIODS)}
        d_members = {}
        for per in X3.PERIODS:
            sc = "historical" if per == "baseline" else per
            ser = np.median(np.stack([_window(series[(wm, g, sc)], per) for wm in wms]), axis=0)
            x7r = ser[None, :] * 1.0
            d_members[per] = [np.vstack([x7r, x3.stack_with_sum(x2row[per], x7r)])]
        pt, dr, ex = X3.run_block(h_members, d_members, seeds, n_sim, block)
        metas = [{"family": "x7", "coast_km": 25, "delta_pct": 100}, {"family": "sum", "coast_km": 25, "delta_pct": 100}]
        for rec in X3.emit(metas, pt, dr, ex):
            recs.append({**rec, "indicator": ind, "gcm": g})
    long = pd.DataFrame(recs)
    return long


def _window(ms_gw, per):
    months, gw = ms_gw
    s = pd.DataFrame({"month": pd.to_datetime(months), "gw": gw})
    s = x3.truncate_to_window(s, per).sort_values("month")
    if not X3.same_index(s["month"], x3.window_index(per)) or s["gw"].isna().any():
        raise ValueError(f"X7 series of {per}: months differ from the window or NaN")
    return s["gw"].to_numpy(float)


def aggregate_median(long):
    """Median over the 5 GCMs of every statistic, per family and scenario (the rule of x3_conditional.aggregate)."""
    keys = ["family", "scenario", "coast_km", "delta_pct", "indicator"]
    num = [c for c in long.columns if c not in keys + ["gcm"]]
    g = long.groupby(keys, sort=False)
    a = g[num].median()
    a["n_gcm"] = g["gcm"].nunique()
    for c in ("diff", "d_diff"):
        a[f"{c}_min"], a[f"{c}_max"] = g[c].min(), g[c].max()
    return a.reset_index()


def main():
    global TAB
    paths, params, datasets = load_paths(), load_params(), load_datasets()
    cfg = yaml.safe_load(open(CONFIG_DIR / "x10.yaml", encoding="utf-8"))
    TAB = Path(paths["outputs_tables_dir"])
    x_dir, tmp, proc = Path(paths["x_dir"]), Path(paths["tmp_dir"]), Path(paths["processed_dir"])
    check_prerun(cfg, TAB, x_dir)
    variants = cfg["x10_variants"]["value"]
    sc_ = params["x7_scope"]["value"]
    X7.COASTS = [int(sc_["coastal_exit_km"])] + [int(k) for k in sc_["sensitivity_coastal_km"]]
    if X7.COASTS[0] != int(cfg["x10_scope"]["value"]["coast_km"]):
        raise SystemExit("coastal exit of the base differs from x10_scope")
    raw, root = Path(paths["raw_dir"]), Path(paths["isimip_sets_dir"])
    coast = pd.read_csv(TAB / "x7_coast.csv")
    units = common.load_units()
    base = variant_plants(units, coast, variants["V0"], sorted(units[units["scope"] == "water"]["plant_uid"].unique()))
    pv = {v: variant_plants(units, coast, c, base["plant_uid"]) for v, c in variants.items()}
    fl = fleets_table(pv)
    fl.to_csv(TAB / "x10_fleets.csv", index=False, lineterminator="\n", float_format="%.10g")
    log(fl.to_string())
    gate("G2", "V0 fleet after 25 km equals the X7 fleet (GW)", round(float(fl.loc[0, "fleet_25km_gw"]), 4), 24.0891, abs(fl.loc[0, "fleet_25km_gw"] - 24.0891) < 5e-4)

    gcms = datasets["models"]
    f0 = x7.dis_path(raw, root, "h08", gcms[0], "historical")
    with xr.open_dataset(f0) as ds:
        lat, lon = ds["lat"].values, ds["lon"].values
    nlat, nlon = len(lat), len(lon)
    ia = np.abs(lat[None, :] - base["cell_lat"].to_numpy()[:, None]).argmin(1)
    ib = np.abs(lon[None, :] - base["cell_lon"].to_numpy()[:, None]).argmin(1)
    own = sorted(set(zip(ia.tolist(), ib.tolist())))
    pcell = {"unique": own, "plant_to_unique": np.array([own.index(c) for c in zip(ia.tolist(), ib.tolist())])}
    uni = sorted({c for a, b in own for c in x7.neighbours(a, b, nlat, nlon, 3)})
    grid = (nlat, nlon, uni, {c: i for i, c in enumerate(uni)}, pcell)
    cache_dir = tmp / "x7_cache"
    series = {v: {} for v in variants}
    for wm in X7.WATER_MODELS:
        for g in gcms:
            data = X7.member_data("default", x7.SOC_DEFAULT, wm, g, params, raw, root, cache_dir, uni)
            for v in variants:
                r = X7.run_member("default", x7.SOC_DEFAULT, wm, g, pv[v], grid, params, raw, root, cache_dir, data=data)
                for sc in X7.SCENARIOS:
                    series[v][(wm, g, sc)] = (r["months"][sc], r["gw"][sc][:, 0])
        log(f"{wm}: 5 GCMs done for {len(variants)} variants")

    hydro = pops.load_populations(proc)["hydro"]
    thr = float(params["drought_spei_threshold"]["value"])
    H, _, _ = X3.h_arrays(proc, x_dir, tmp, hydro, thr, gcms)
    mon = pd.read_parquet(x_dir / "x2_derate_monthly.parquet")

    # ---- V0 and gate G1 before any other variant is computed ----------------------------------------------------------
    f25 = {v: float(fl.set_index("variant").loc[v, "fleet_25km_gw"]) for v in variants}
    out_gw, out_co = [], []
    agg0 = x7_aggregate(series["V0"], f25["V0"], gcms)
    long0 = coincidence(series["V0"], params, datasets, H, mon)
    med0 = aggregate_median(long0)
    tol = float(cfg["x10_gate_g1"]["value"]["tolerance_gw"])
    ref7 = pd.read_csv(TAB / "x7_gw_trigger.csv")
    ref7 = ref7[(ref7["variant"] == 0) & (ref7["coast_km"] == 25) & (ref7["level"] == "summary") & (ref7["metric"] == "mean_gw")].set_index("scenario")["median_over_gcms"]
    for sc in ("baseline", *X7.SSPS):
        got = float(agg0[(agg0["scenario"] == sc) & (agg0["metric"] == "mean_gw")]["median_over_gcms"].iloc[0])
        gate("G1", f"V0 mean GW under the trigger, {sc}", round(got, 6), f"{ref7[sc]:.4f} +- {tol}", abs(got - ref7[sc]) <= tol)
    ref3 = pd.read_csv(TAB / "x3_thermal_sum.csv")
    ref3 = ref3[(ref3["level"] == "median_of_5_gcms") & (ref3["indicator"] == "spi") & (ref3["coast_km"] == 25) & (ref3["delta_pct"] == 100)].set_index("scenario")["diff"]
    for sc in ("baseline", *X7.SSPS):
        got = float(med0[(med0["family"] == "sum") & (med0["scenario"] == sc)]["diff"].iloc[0])
        gate("G1", f"V0 E[G|H] - E[G] of the X3 sum, {sc}", round(got, 6), f"{ref3[sc]:.4f} +- {tol}", abs(got - ref3[sc]) <= tol)

    # ---- V1 and V2 -------------------------------------------------------------------------------------------------
    results = {"V0": (agg0, long0, med0)}
    for v in variants:
        if v == "V0":
            continue
        results[v] = (x7_aggregate(series[v], f25[v], gcms), None, None)
        long = coincidence(series[v], params, datasets, H, mon)
        results[v] = (results[v][0], long, aggregate_median(long))
        log(f"{v} done")
    for v, (a, lg, md) in results.items():
        out_gw.append(a.assign(variant=v, fleet_gw=f25[v], coast_km=25))
        out_co.append(pd.concat([lg.assign(level="gcm"), md.assign(level="median_of_5_gcms")], ignore_index=True).assign(variant=v))
    pd.concat(out_gw, ignore_index=True).to_csv(TAB / "x10_gw_trigger.csv", index=False, lineterminator="\n", float_format="%.10g")
    pd.concat(out_co, ignore_index=True).to_csv(TAB / "x10_coincidence.csv", index=False, lineterminator="\n", float_format="%.10g")
    inc = {v: {sc: float(a[(a["scenario"] == sc) & (a["metric"] == "increment_gw")]["median_over_gcms"].iloc[0]) for sc in X7.SSPS} for v, (a, _, _) in results.items()}
    rd = v10.reading(inc["V1"], inc["V2"])
    log(f"reading: {rd}")
    gate("G3", "reading rule applied (k, label)", f"k={rd['k']} {rd['label']}", "pre-registered in x10_reading", True)
    pd.DataFrame(GATES).to_csv(TAB / "x10_gates.csv", index=False, lineterminator="\n")


TAB = None

if __name__ == "__main__":
    main()
