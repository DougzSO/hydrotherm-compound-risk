"""X7: low-flow trigger for the water-cooled thermal fleet, GW under the trigger, derating by delta and CI (D181, D183, D189).

Per member (water model x GCM): the snapped cell of each plant (3 x 3, largest mean baseline dis, own 1985-2014 series), the P10 of
each calendar month at that cell (linear interpolation, type 7), the strict trigger in the baseline and in the three scenarios
(2041-2070, P10 of the baseline), GW under the trigger per month for the coastal scopes of 25 km (primary), 10 km and 50 km.
Variants: 0 primary (default soc_variant, 4 water models), 1 consistent forcing (3 models; historical 2015soc of CRAEI_isimip,
read only with COMPLETE.json and a verified sha256), 2 the primary restricted to the same 3 models.
Reads x7_coast.csv (x7_coast.py). Refuses to run unless the digest of docs/extension/X7_PRERUN.txt matches params.yaml (G8).
Writes tables x7_gw_trigger, x7_derate, x7_ci, x7_soc_contrast, x7_p10_zero, x7_snap and, in x_dir, x7_national_monthly.parquet.
Cache D174: tmp_dir/x7_cache, one .npz per variant source, water model, GCM and scenario. X8 sensitivities do not run here.
"""

import argparse
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from craei import storage
from craei.config import load_datasets, load_params, load_paths
from craei.hazards import x1, x7, x8

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x2_common as common  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
WATER_MODELS = ["cwatm", "h08", "miroc-integ-land", "watergap2-2e"]
SSPS = ["ssp126", "ssp370", "ssp585"]
SCENARIOS = ["historical"] + SSPS
LABEL = {"historical": "baseline", "ssp126": "ssp126", "ssp370": "ssp370", "ssp585": "ssp585"}
CACHE_VERSION = 1
FLOAT = "%.10g"


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def check_prerun(params):
    txt = (REPO / "docs" / "extension" / "X7_PRERUN.txt").read_text(encoding="utf-8")
    rec = re.search(r"\n([0-9a-f]{64})\n", txt)
    if rec is None or rec.group(1) != x7.prerun_digest(params):
        raise SystemExit("X7_PRERUN.txt digest differs from the x7_* settings in params.yaml: stop (G8)")
    log(f"G8 digest {rec.group(1)[:16]}... equals the recomputed one")


def load_plants(paths):
    units = common.load_units()
    w = units[units["scope"] == "water"]
    p = w.groupby("plant_uid", as_index=False).agg(capacity_gw=("capacity_gw", "sum"), cell_lat=("cell_lat", "first"), cell_lon=("cell_lon", "first"))
    co = pd.read_csv(Path(paths["outputs_tables_dir"]) / "x7_coast.csv")[["plant_uid", "dist_km"]]
    p = p.merge(co, on="plant_uid", how="left").sort_values("plant_uid").reset_index(drop=True)
    if p["dist_km"].isna().any():
        raise SystemExit("plants without a coast distance: run x7_coast.py")
    return p


def member_cache(cache_dir, tag, wm, gcm, scen, path, universe, years, sha=None):
    keys = [f"{a}|{b}" for a, b in universe]
    listing = [f"{path.name}|{path.stat().st_size}" + (f"|{sha}" if sha else "")]
    sig = x1.signature(keys, listing, {"years": list(years), "version": CACHE_VERSION, "window": 3}, n_rows=0)
    f = cache_dir / f"x7_{tag}_{wm}_{gcm}_{scen}.npz"
    if f.exists():
        z = np.load(f)
        if not x1.cache_mismatch(z, sig):
            return z["years"], z["months"], z["V"]
    with xr.open_dataset(path) as ds:
        yy, mm = ds["time"].dt.year.values, ds["time"].dt.month.values
        keep = np.where(x1.year_month_mask(yy, mm, years[0], years[1]))[0]
        ia = xr.DataArray([a for a, _ in universe], dims="c")
        ib = xr.DataArray([b for _, b in universe], dims="c")
        V = ds["dis"].isel(time=keep).load().isel(lat=ia, lon=ib).values.astype(float)
        yk, mk = yy[keep], mm[keep]
    storage.assert_heavy_path(f)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, years=yk, months=mk, V=V, **sig)
    return yk, mk, V


def member_data(variant_tag, soc, wm, gcm, params, raw, root, cache_dir, uni):
    """Windows of dis (cached, D174) of the 4 scenarios of a member at the cells of the universe."""
    P = params["x7_periods"]["value"]
    cons = params["x7_soc_consistent_models"]["value"]
    data = {}
    for sc in SCENARIOS:
        path = x7.dis_path(raw, root, wm, gcm, sc, soc, cons)
        sha = x7._VERIFIED.get(str(path)) if soc == x7.SOC_CONSISTENT and sc == "historical" else None
        win = P["baseline"] if sc == "historical" else P["future"]
        data[sc] = member_cache(cache_dir, variant_tag, wm, gcm, sc, path, uni, win, sha)
    return data


def run_member(variant_tag, soc, wm, gcm, plants, grid, params, raw, root, cache_dir, rule=None, data=None):
    """Series and snap of one member: dict with GW (time, 3 coast scopes) per scenario and the plant-level snap and P10 audit.

    `rule` (X8, D195) is None for the X7 primary (strict trigger, P10 of the whole baseline, 3 x 3 snap, quantile of params.yaml) or a dict
    {'q', 'le', 'snap', 'years'} of a sensitivity; `data` lets a caller that runs several rules read the member once.
    """
    q = float(params["x7_trigger_quantile"]["value"])
    method = params["x7_quantile_method"]["value"]
    nlat, nlon, uni, ucol, pcell = grid
    out = {"gw": {}, "months": {}}
    if data is None:
        data = member_data(variant_tag, soc, wm, gcm, params, raw, root, cache_dir, uni)
    yb, mb, Vb = data["historical"]
    if len(yb) != 360 or any(len(data[s][0]) != 360 for s in SSPS):
        raise SystemExit(f"{wm}/{gcm}: a window does not have 360 months")
    snap = True if rule is None else rule["snap"]
    mean_b = np.full((nlat, nlon), np.nan)
    with np.errstate(invalid="ignore"):
        mvals = np.nanmean(Vb, axis=0)
    for k, (a, b) in enumerate(uni):
        mean_b[a, b] = mvals[k]
    chosen = []
    for (a, b) in pcell["unique"]:
        c = x7.snap_choice(mean_b, x7.neighbours(a, b, nlat, nlon, 3)) if snap else (a, b)
        chosen.append(c)
    if any(c is None for c in chosen):
        raise SystemExit(f"{wm}/{gcm}: a plant cell has no valid snapped cell")
    cols = np.array([ucol[c] for c in chosen])
    base = Vb[:, cols]
    if rule is None and np.isnan(base).any():
        raise SystemExit(f"{wm}/{gcm}: NaN in the baseline of a snapped cell")
    valid = ~np.isnan(base).any(axis=0)
    if rule is not None:
        q, trig = rule["q"], (x8.trigger_le if rule["le"] else x8.trigger_strict)
        sel = np.ones(len(yb), dtype=bool) if rule["years"] is None else (yb >= rule["years"][0]) & (yb <= rule["years"][1])
    else:
        trig, sel = x7.trigger, np.ones(len(yb), dtype=bool)
    bw, mw = base[sel], mb[sel]
    if valid.all():
        p10 = x7.p10_by_month(bw, mw, q, method)
    else:
        p10 = np.full((12, base.shape[1]), np.nan)
        p10[:, valid] = x7.p10_by_month(bw[:, valid], mw, q, method)
    tb = trig(base, mb, p10)
    tw = trig(bw, mw, p10)
    n_below = np.stack([tw[mw == m].sum(0) for m in range(1, 13)])  # (12, cells): months under the trigger in the window of the quantile
    zero = p10 == 0
    nm = int((mw == 1).sum())
    kq = int(math.floor((nm - 1) * q + 1e-12))  # the two sorted values that bracket the quantile (2 and 3 for 30 values at P10)
    ties = np.array([[(np.sort(bw[mw == m, j])[kq] == np.sort(bw[mw == m, j])[kq + 1]) if valid[j] and nm > kq + 1 else False for j in range(bw.shape[1])] for m in range(1, 13)])
    out.update(chosen=chosen, n_below=n_below, zero=zero, tie=ties, p10=p10, valid=valid, always_zero=(np.nan_to_num(base, nan=1.0) == 0).all(axis=0), n_window=nm)
    caps = np.stack([plants["capacity_gw"].to_numpy() * (plants["dist_km"].to_numpy() >= km) for km in COASTS], axis=1)
    pidx = pcell["plant_to_unique"]
    for sc in SCENARIOS:
        if sc == "historical":
            t = tb
        else:
            ys, ms, Vf = data[sc]
            t = trig(Vf[:, cols], ms, p10)
        out["gw"][sc] = t[:, pidx].astype(float) @ caps
        out["months"][sc] = pd.to_datetime({"year": data[sc][0], "month": data[sc][1], "day": 1}).to_numpy()
    out["caps"] = caps
    out["cell_trig_baseline_any"] = tb
    return out


COASTS = []


def main(argv=None):
    ap = argparse.ArgumentParser(description="X7 trigger; the defaults write the published tables and parquet (gate G1 of the X8 runs it into a scratch directory)")
    ap.add_argument("--out-tables", default=None, help="directory of the result tables (default: outputs_tables_dir)")
    ap.add_argument("--out-x", default=None, help="directory of x7_national_monthly.parquet (default: x_dir)")
    args = ap.parse_args(argv)
    t0 = time.time()
    paths, params, datasets = load_paths(), load_params(), load_datasets()
    check_prerun(params)
    global COASTS
    sc_ = params["x7_scope"]["value"]
    COASTS = [int(sc_["coastal_exit_km"])] + [int(k) for k in sc_["sensitivity_coastal_km"]]
    raw, tab, x_dir, tmp = Path(paths["raw_dir"]), Path(args.out_tables or paths["outputs_tables_dir"]), Path(args.out_x or paths["x_dir"]), Path(paths["tmp_dir"])
    tab.mkdir(parents=True, exist_ok=True)
    root = Path(paths["isimip_sets_dir"])
    plants = load_plants(paths)
    log(f"plants {len(plants)}, {plants['capacity_gw'].sum():.3f} GW")
    gcms = datasets["models"]
    # grid, plant cells and the universe of the 3 x 3 neighbourhoods
    f0 = x7.dis_path(raw, root, "h08", gcms[0], "historical")
    with xr.open_dataset(f0) as ds:
        lat, lon = ds["lat"].values, ds["lon"].values
    nlat, nlon = len(lat), len(lon)
    ia = np.abs(lat[None, :] - plants["cell_lat"].to_numpy()[:, None]).argmin(1)
    ib = np.abs(lon[None, :] - plants["cell_lon"].to_numpy()[:, None]).argmin(1)
    own = sorted(set(zip(ia.tolist(), ib.tolist())))
    pcell = {"unique": own, "plant_to_unique": np.array([own.index(c) for c in zip(ia.tolist(), ib.tolist())])}
    uni = sorted({c for a, b in own for c in x7.neighbours(a, b, nlat, nlon, 3)})
    ucol = {c: i for i, c in enumerate(uni)}
    grid = (nlat, nlon, uni, ucol, pcell)
    log(f"grid {nlat} x {nlon}, {len(own)} plant cells, universe {len(uni)} cells")

    cache_dir = tmp / "x7_cache"
    res = {}
    for var, soc, models in ((0, x7.SOC_DEFAULT, WATER_MODELS), (1, x7.SOC_CONSISTENT, params["x7_soc_consistent_models"]["value"])):
        tag = "default" if var == 0 else "consistent"
        for wm in models:
            for gcm in gcms:
                res[(var, wm, gcm)] = run_member(tag, soc, wm, gcm, plants, grid, params, raw, root, cache_dir)
            log(f"variant {var} {wm}: 5 GCMs done")
    cons = list(params["x7_soc_consistent_models"]["value"])
    members = {0: [(w, g) for w in WATER_MODELS for g in gcms], 1: [(w, g) for w in cons for g in gcms], 2: [(w, g) for w in cons for g in gcms]}

    def R(v, wm, gcm):
        return res[(0 if v == 2 else v, wm, gcm)]

    P = params["x7_periods"]["value"]
    total_gw = float(plants["capacity_gw"].sum())
    fleet = {km: float(plants.loc[plants["dist_km"] >= km, "capacity_gw"].sum()) for km in COASTS}
    log("fleet GW after the coastal exit: " + ", ".join(f"{km} km {v:.3f}" for km, v in fleet.items()))

    # ---- member means and national monthly series ------------------------------------------------------------
    rows, nat = [], []
    for v in (0, 1, 2):
        for wm, gcm in members[v]:
            r = R(v, wm, gcm)
            for ci, km in enumerate(COASTS):
                for sc in SCENARIOS:
                    gw = r["gw"][sc][:, ci]
                    rows.append({"variant": v, "coast_km": km, "scenario": LABEL[sc], "water_model": wm, "gcm": gcm, "mean_gw": gw.mean(),
                                 "fleet_gw": fleet[km], "mean_fraction": gw.mean() / fleet[km], "mean_fraction_of_total": gw.mean() / total_gw})
                    nat.append(pd.DataFrame({"variant": v, "coast_km": km, "scenario": LABEL[sc], "water_model": wm, "gcm": gcm, "month": r["months"][sc],
                                             "gw_trigger": gw, "fleet_gw": fleet[km]}))
    mem = pd.DataFrame(rows)
    pd.concat(nat, ignore_index=True).to_parquet(storage.assert_heavy_path(x_dir / "x7_national_monthly.parquet"), index=False)

    # ---- aggregation H5 ----------------------------------------------------------------------------------------
    key = ["variant", "coast_km", "scenario"]
    gcm_lvl = mem.groupby(key + ["gcm"], as_index=False)[["mean_gw", "mean_fraction", "mean_fraction_of_total"]].median()
    gcm_lvl["fleet_gw"] = gcm_lvl["coast_km"].map(fleet)
    wm_lvl = mem.groupby(key + ["water_model"], as_index=False)[["mean_gw", "mean_fraction", "mean_fraction_of_total"]].median()
    summ = []
    for k, g in gcm_lvl.groupby(key):
        w = wm_lvl[(wm_lvl["variant"] == k[0]) & (wm_lvl["coast_km"] == k[1]) & (wm_lvl["scenario"] == k[2])]
        for col in ("mean_gw", "mean_fraction", "mean_fraction_of_total"):
            summ.append({"variant": k[0], "coast_km": k[1], "scenario": k[2], "metric": col, "median_over_gcms": g[col].median(),
                         "gcm_min": g[col].min(), "gcm_max": g[col].max(), "model_min": w[col].min(), "model_max": w[col].max(), "fleet_gw": fleet[k[1]]})
    summ = pd.DataFrame(summ)
    # increment (future minus baseline), per GCM first
    inc = []
    for (v, km), g in gcm_lvl.groupby(["variant", "coast_km"]):
        b = g[g["scenario"] == "baseline"].set_index("gcm")
        for sc in SSPS:
            f = g[g["scenario"] == sc].set_index("gcm")
            d = (f["mean_gw"] - b["mean_gw"]).reindex(gcms)
            df = (f["mean_fraction"] - b["mean_fraction"]).reindex(gcms)
            inc.append({"variant": v, "coast_km": km, "scenario": sc, "metric": "increment_gw", "median_over_gcms": d.median(), "gcm_min": d.min(), "gcm_max": d.max(),
                        "model_min": np.nan, "model_max": np.nan, "fleet_gw": fleet[km]})
            inc.append({"variant": v, "coast_km": km, "scenario": sc, "metric": "increment_fraction", "median_over_gcms": df.median(), "gcm_min": df.min(), "gcm_max": df.max(),
                        "model_min": np.nan, "model_max": np.nan, "fleet_gw": fleet[km]})
    summ = pd.concat([summ, pd.DataFrame(inc)], ignore_index=True)
    mem_out = mem.assign(level="member")
    gcm_out = gcm_lvl.assign(level="gcm_median_over_models", water_model="")
    summ_out = summ.assign(level="summary")
    pd.concat([mem_out, gcm_out, summ_out], ignore_index=True).to_csv(tab / "x7_gw_trigger.csv", index=False, lineterminator="\n", float_format=FLOAT)

    # ---- derating by delta (H4) ---------------------------------------------------------------------------------
    der = []
    for r in summ[summ["metric"].isin(["mean_gw", "increment_gw"])].itertuples():
        for d in params["x7_delta_pct"]["value"]:
            der.append({"variant": r.variant, "coast_km": r.coast_km, "scenario": r.scenario, "measure": r.metric, "delta_pct": d,
                        "gw_median": r.median_over_gcms, "gw_gcm_min": r.gcm_min, "gw_gcm_max": r.gcm_max,
                        "derate_gw_median": float(x7.derate_gw(r.median_over_gcms, d)), "derate_gw_gcm_min": float(x7.derate_gw(r.gcm_min, d)),
                        "derate_gw_gcm_max": float(x7.derate_gw(r.gcm_max, d)), "derate_pct_of_eligible_fleet_median": 100 * float(x7.derate_gw(r.median_over_gcms, d)) / r.fleet_gw})
    pd.DataFrame(der).to_csv(tab / "x7_derate.csv", index=False, lineterminator="\n", float_format=FLOAT)

    # ---- CI (H6): monthly national fraction, median over the water models of each GCM, 25 km scope --------------
    nb, blk, lvl = int(params["x7_n_boot"]["value"]), int(params["x7_block_months"]["value"]), float(params["x7_ci_level"]["value"])
    ci_rows = []
    km0 = COASTS[0]
    for v in (0, 1, 2):
        models = [w for w, _ in members[v] if _ == gcms[0]]
        for si, sc in enumerate(SSPS):
            per = []
            for gi, gcm in enumerate(gcms):
                fb = np.median([R(v, wm, gcm)["gw"]["historical"][:, 0] for wm in models], axis=0) / fleet[km0]
                ff = np.median([R(v, wm, gcm)["gw"][sc][:, 0] for wm in models], axis=0) / fleet[km0]
                seed = list(params["x7_seed_prefix"]["value"]) + [v, si + 1, gi + 1]
                b = x7.bootstrap_means(fb, ff, nb, blk, np.random.default_rng(seed), lvl)
                for st in ("baseline", "future", "diff"):
                    pt, lo, hi = b[st]
                    ci_rows.append({"variant": v, "scenario": sc, "gcm": gcm, "stat": st, "point_fraction": pt, "lo_fraction": lo, "hi_fraction": hi,
                                    "point_gw": pt * fleet[km0], "lo_gw": lo * fleet[km0], "hi_gw": hi * fleet[km0], "n_boot": nb, "block_months": blk, "seed": str(seed)})
                    per.append((st, pt, lo, hi))
            for st in ("baseline", "future", "diff"):
                a = np.array([x[1:] for x in per if x[0] == st])
                m = np.median(a, axis=0)
                ci_rows.append({"variant": v, "scenario": sc, "gcm": "median_of_5", "stat": st, "point_fraction": m[0], "lo_fraction": m[1], "hi_fraction": m[2],
                                "point_gw": m[0] * fleet[km0], "lo_gw": m[1] * fleet[km0], "hi_gw": m[2] * fleet[km0], "n_boot": nb, "block_months": blk, "seed": ""})
    pd.DataFrame(ci_rows).to_csv(tab / "x7_ci.csv", index=False, lineterminator="\n", float_format=FLOAT)

    # ---- forcing contrast (H7): primary restricted to the 3 models against the consistent variant -------------
    con = []
    for km in COASTS:
        for sc in ["baseline"] + SSPS:
            s = summ[(summ["coast_km"] == km) & (summ["scenario"] == sc) & (summ["metric"] == "mean_gw")].set_index("variant")
            con.append({"coast_km": km, "scenario": sc, "metric": "mean_gw", "primary_restricted_median": s.loc[2, "median_over_gcms"], "consistent_median": s.loc[1, "median_over_gcms"],
                        "difference_consistent_minus_restricted": s.loc[1, "median_over_gcms"] - s.loc[2, "median_over_gcms"], "fleet_gw": fleet[km]})
        for sc in SSPS:
            s = summ[(summ["coast_km"] == km) & (summ["scenario"] == sc) & (summ["metric"] == "increment_gw")].set_index("variant")
            d1, d2 = s.loc[1, "median_over_gcms"], s.loc[2, "median_over_gcms"]
            con.append({"coast_km": km, "scenario": sc, "metric": "increment_gw", "primary_restricted_median": d2, "consistent_median": d1,
                        "difference_consistent_minus_restricted": d1 - d2, "fleet_gw": fleet[km], "sign_of_increment_changes": bool(np.sign(d1) != np.sign(d2))})
    cdf = pd.DataFrame(con)
    for wm in cons:  # by water model, so the contrast is not hidden by the median
        for km in COASTS:
            b = {v: mem[(mem["variant"] == v) & (mem["coast_km"] == km) & (mem["water_model"] == wm)] for v in (1, 2)}
            for sc in SSPS:
                inc_ = {}
                for v in (1, 2):
                    g = b[v]
                    fb = g[g["scenario"] == "baseline"].set_index("gcm")["mean_gw"]
                    ff = g[g["scenario"] == sc].set_index("gcm")["mean_gw"]
                    inc_[v] = float((ff - fb).median())
                cdf = pd.concat([cdf, pd.DataFrame([{"coast_km": km, "scenario": sc, "metric": f"increment_gw_{wm}", "primary_restricted_median": inc_[2], "consistent_median": inc_[1],
                                                     "difference_consistent_minus_restricted": inc_[1] - inc_[2], "fleet_gw": fleet[km],
                                                     "sign_of_increment_changes": bool(np.sign(inc_[1]) != np.sign(inc_[2]))}])], ignore_index=True)
    cdf.to_csv(tab / "x7_soc_contrast.csv", index=False, lineterminator="\n", float_format=FLOAT)

    # ---- P10 equal to zero and ties (V7, G2) ---------------------------------------------------------------------
    p2c = pcell["plant_to_unique"]
    cap_all = plants["capacity_gw"].to_numpy()
    cap_25 = cap_all * (plants["dist_km"].to_numpy() >= km0)
    z_rows, exc = [], []
    for v in (0, 1):
        for wm in sorted({w for w, _ in members[v]}):
            n_pm = 0
            gws, gws25, plants_any, plants_all = [], [], set(), set()
            for gcm in gcms:
                r = res[(v, wm, gcm)]
                zc = r["zero"].any(0)  # cells with a zero P10 in some calendar month
                zp = zc[p2c]
                n_pm += int(zp.sum())
                gws.append(float(cap_all[zp].sum()))
                gws25.append(float(cap_25[zp].sum()))
                plants_any |= set(np.where(zp)[0].tolist())
                plants_all |= set(np.where(r["zero"].all(0)[p2c])[0].tolist())
                nb_ = r["n_below"]
                bad = (nb_ != 3)
                for mth, cj in zip(*np.where(bad)):
                    kind = "zero_p10" if r["zero"][mth, cj] else ("tie" if r["tie"][mth, cj] else "other")
                    exc.append({"variant": v, "water_model": wm, "gcm": gcm, "cell_lat": lat[r["chosen"][cj][0]], "cell_lon": lon[r["chosen"][cj][1]],
                                "calendar_month": int(mth) + 1, "n_below_p10": int(nb_[mth, cj]), "kind": kind})
            z_rows.append({"kind": "summary", "variant": v, "water_model": wm, "plants_with_zero_p10_any_month": len(plants_any), "plant_members_with_zero_p10": n_pm,
                           "plants_zero_p10_in_all_12_months": len(plants_all), "gw_whole_fleet_mean_over_gcms": float(np.mean(gws)),
                           "gw_eligible_25km_mean_over_gcms": float(np.mean(gws25))})
    ex = pd.DataFrame(exc)
    pd.concat([pd.DataFrame(z_rows), ex.assign(kind=lambda d: "exception_" + d["kind"])], ignore_index=True).to_csv(tab / "x7_p10_zero.csv", index=False, lineterminator="\n", float_format=FLOAT)

    # ---- snap (G4) -----------------------------------------------------------------------------------------------
    s_rows = []
    for v in (0, 1):
        pcl = {}
        for wm, gcm in members[v]:
            r = res[(v, wm, gcm)]
            la = np.array([lat[r["chosen"][c][0]] for c in p2c])
            lo_ = np.array([lon[r["chosen"][c][1]] for c in p2c])
            pcl[(wm, gcm)] = (la, lo_)
            changed = (np.array([r["chosen"][c][0] for c in p2c]) != ia) | (np.array([r["chosen"][c][1] for c in p2c]) != ib)
            s_rows.append({"kind": "member", "variant": v, "water_model": wm, "gcm": gcm, "plants": len(plants), "plants_without_valid_cell": 0,
                           "distinct_snapped_cells": len({c for c in r["chosen"]}), "plants_snapped_cell_differs_from_own_cell": int(changed.sum()),
                           "share_changed": float(changed.mean()), "gw": float(cap_all.sum())})
        stack = np.stack([np.stack(pcl[m]) for m in members[v]])  # (members, 2, plants)
        diff = (stack != stack[0:1]).any(axis=(0, 1))
        s_rows.append({"kind": "across_members", "variant": v, "water_model": "all", "gcm": "all", "plants": len(plants), "plants_snapped_cell_differs_from_own_cell": int(diff.sum()),
                       "gw": float(cap_all[diff].sum())})
        for wm in sorted({w for w, _ in members[v]}):
            ms = [m for m in members[v] if m[0] == wm]
            st = np.stack([np.stack(pcl[m]) for m in ms])
            dd = (st != st[0:1]).any(axis=(0, 1))
            s_rows.append({"kind": "across_gcms_within_model", "variant": v, "water_model": wm, "gcm": "all", "plants": len(plants), "plants_snapped_cell_differs_from_own_cell": int(dd.sum()),
                           "gw": float(cap_all[dd].sum())})
    pd.DataFrame(s_rows).to_csv(tab / "x7_snap.csv", index=False, lineterminator="\n", float_format=FLOAT)
    log(f"done in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
