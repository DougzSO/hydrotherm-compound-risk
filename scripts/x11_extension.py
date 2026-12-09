"""X11: E3 extended to SPEI-PM-12 and SRI-12 against the observed ONS ENA (D206, D212).

Same method as E3 (scripts/e3_ena_validation.py, e3_hit_rate.py): regional capacity-weighted index (E1 population, Itaipu b) against the ENA anomaly
standardized by calendar month, 2000-2019 (240 months), Spearman at lag 0 to 6 with a moving-block bootstrap (block 12, 2,000 resamples), and the hit rate
(signal <= -1.5, event = ENA anomaly <= P20) as a secondary diagnostic. New indicators: SPEI-PM-12 of W5E5 (FAO-56 Penman-Monteith with W5E5 rsds, sfcWind
and hurs, fit on 1985-2014) and SRI-12 of the ISIMIP3a obsclim runoff (4 water models; median of the models is the primary reading, each model beside it).

Order: (1) construction of SPEI-PM-12 and SRI-12 with the construction gates; (2) gate G1, SPEI-HS and SPI-12 reproduce the published E3 tables (same code, same
seeds); (3) the new indicators; (4) the pre-registered reading. Refuses to run unless the digest of docs/extension/X11_PRERUN.txt matches.
Writes x11_regional_series, x11_spearman, x11_hit_rate, x11_reading, x11_construction, x11_gates (tables) and x11_hydro_indices.parquet (x_dir).
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from craei import storage
from craei.config import CONFIG_DIR, load_datasets, load_params, load_paths
from craei.exposure import hedge
from craei.hazards import pet, spei, x1
from craei.hazards import x11 as v11

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_colocation as col  # noqa: E402,F401
import e3_ena_validation as e3  # noqa: E402
import e3_hit_rate as hr  # noqa: E402
import x1_sri as sri  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
GATES = []
MONTHS = e3.MONTHS
GROUPS = e3.GROUPS
LAGS = list(e3.LAGS)
BLOCK, N_SIM = e3.BLOCK, e3.N_SIM
WATER_MODELS = sri.WATER_MODELS
BOX_TOKEN = "lon-74.5to-34.0lat-34.5to6.0"
TAB = None


def log(msg):
    print(msg, flush=True)


def gate(g, item, value, threshold, ok):
    GATES.append({"gate": g, "item": item, "value": value, "threshold": threshold, "status": "PASS" if ok else "FAIL"})
    log(f"{g} {item}: {value} (threshold {threshold}) {'PASS' if ok else 'FAIL'}")
    if not ok:
        pd.DataFrame(GATES).to_csv(TAB / "x11_gates.csv", index=False, lineterminator="\n")
        raise SystemExit(f"gate {g} failed: {item}")


def check_prerun(cfg, tab):
    txt = (REPO / "docs" / "extension" / "X11_PRERUN.txt").read_text(encoding="utf-8")
    rec = re.search(r"\n([0-9a-f]{64})\n", txt)
    ins = [tab / n for n in ("e3_spearman.csv", "e3_hit_rate.csv", "e3_regional_series.csv")] + [REPO / "docs" / "extension" / "X11_W5E5_PM_SHA256.txt"]
    if rec is None or rec.group(1) != v11.prerun_digest(cfg, Path(__file__), Path(v11.__file__), ins):
        raise SystemExit("X11_PRERUN.txt digest differs from the x11 settings, the script, the helper or the inputs: stop")
    log(f"digest {rec.group(1)[:16]}... equals the recomputed one")


def hydro_cells(proc):
    plants = pd.read_parquet(proc / "plants.parquet", columns=["plant_uid", "country", "tech_class"])
    hydro = plants[(plants["country"] == "BRA") & (plants["tech_class"] == "hydro")]
    weights = pd.read_parquet(proc / "catchment_weights.parquet").merge(hydro[["plant_uid"]], on="plant_uid")
    cells = weights[["cell_lat", "cell_lon"]].drop_duplicates().reset_index(drop=True)
    return cells, weights, sorted(hydro["plant_uid"])


def files_of(raw, extra_root, var):
    if var in ("tasmax", "tasmin", "pr"):
        fs = sorted((raw / "climate" / "w5e5v2.0" / var).glob(f"{var}_W5E5v2.0_*_{BOX_TOKEN}.nc"))
    else:
        fs = sorted(p for p in extra_root.rglob(f"{var}_W5E5v2.0_*.nc") if "_status" not in p.parts)
    if not fs:
        raise FileNotFoundError(f"no W5E5 {var} files")
    return fs


def monthly_sum(index, arr):
    df = pd.DataFrame(arr, index=index).groupby([index.year, index.month]).sum()
    months = pd.DatetimeIndex([pd.Timestamp(year=int(y), month=int(m), day=1) for y, m in df.index])
    return months, df.to_numpy()


def build_spei_pm(proc, raw, extra_root, params, cells, weights):
    lat, lon = cells["cell_lat"].to_numpy(), cells["cell_lon"].to_numpy()
    pmp = {"altitude_m": float(params["pm_altitude_m"]["value"]), "wind_height_m": float(params["pm_wind_height_m"]["value"]),
           "albedo": float(params["pm_albedo"]["value"]), "soil_heat_flux_mj": float(params["pm_soil_heat_flux_mj_m2_d"]["value"])}
    data, index = {}, None
    for v in ("tasmax", "tasmin", "pr", "rsds", "sfcWind", "hurs"):
        idx, arr = x1.load_dense(files_of(raw, extra_root, v), v, lat, lon, 1984, 2019)
        if index is None:
            index = idx
        elif not index.equals(idx):
            raise ValueError(f"{v}: time axis differs from tasmax")
        if np.isnan(arr).any():
            raise ValueError(f"NaN in {v}")
        data[v] = arr
        log(f"  {v} loaded {arr.shape}")
    months, eto = x1.monthly_pm_pet(index, data["tasmax"], data["tasmin"], data["rsds"], data["sfcWind"], data["hurs"], lat, pmp)
    mp, pr_m = monthly_sum(index, data["pr"].astype(float) * 86400.0)
    if not months.equals(mp):
        raise ValueError("months of PET and precipitation differ")
    n = len(cells)
    long = pd.DataFrame({"cell_lat": np.tile(lat, len(months)), "cell_lon": np.tile(lon, len(months)), "month": np.repeat(months.values, n),
                         "P": pr_m.ravel(), "PET": eto.ravel()})
    long["model"], long["scenario"] = "w5e5", "w5e5"
    long["period"] = np.where(pd.DatetimeIndex(long["month"]).year.isin(range(spei.BASELINE_START_YEAR, spei.BASELINE_END_YEAR + 1)), "baseline", "observed")
    cb = long[["cell_lat", "cell_lon", "model", "scenario", "period", "month", "P", "PET"]]
    catch = pet.catchment_water_balance(cb, weights).rename(columns={"PET": "PET_PM", "D": "D_PM"})
    return catch, cells


def standardize_spei_pm(catch, clip):
    group = ["id", "model"]
    acc = spei.accumulate_calendar(catch[[*group, "scenario", "period", "month", "D_PM"]], window=12, value_col="D_PM")
    base = acc[(acc["period"] == "baseline") & (acc["month"] >= f"{spei.BASELINE_START_YEAR}-01-01")]
    fitted = spei.fit_baseline_single(base, "D_PM_acc12", group, spei.fit_spei_distribution)
    out = spei.standardize(acc, "D_PM_acc12", fitted, group, clip_bound=clip, out_col="SPEI_PM_12")
    return out[["id", "month", "SPEI_PM_12", "distribution"]], spei.fit_failure_summary(fitted, group)


def build_sri(raw, cells, weights, hydro_ids, clip):
    lat, lon = cells["cell_lat"].to_numpy(), cells["cell_lon"].to_numpy()
    pos = {(a, b): i for i, (a, b) in enumerate(zip(lat, lon))}
    wmat = np.zeros((len(hydro_ids), len(cells)))
    hid = {h: i for i, h in enumerate(hydro_ids)}
    for p, a, b, w in zip(weights["plant_uid"], weights["cell_lat"], weights["cell_lon"], weights["weight"]):
        wmat[hid[p], pos[(a, b)]] += w
    out, zero_rows = {}, []
    for wm in WATER_MODELS:
        fs = sorted((raw / "climate" / "isimip3a_water" / wm / "gswp3-w5e5" / "qtot").glob("*.nc"))
        if len(fs) != 1:
            raise SystemExit(f"{wm}: expected one obsclim qtot file, found {len(fs)}")
        years, months, cal, mm = sri.qtot_cells(fs[0], lat, lon, 1984, 2019)
        if len(years) != 432:
            raise SystemExit(f"{wm}: obsclim qtot does not cover 1984-2019 ({len(years)} months)")
        month = pd.to_datetime({"year": years, "month": months, "day": 1}).astype("datetime64[ms]")
        hy = x1.basin_mean(mm, wmat)
        df = pd.DataFrame({"id": np.tile(np.array(hydro_ids, dtype=object), len(month)), "model": "obsclim", "water_model": wm, "scenario": "obsclim",
                           "month": np.repeat(month.values, len(hydro_ids)), "qtot_mm": hy.ravel()})
        df["period"] = np.where(pd.DatetimeIndex(df["month"]).year.isin(range(spei.BASELINE_START_YEAR, spei.BASELINE_END_YEAR + 1)), "baseline", "observed")
        group = ["id", "model", "water_model"]
        acc = spei.accumulate_calendar(df[[*group, "scenario", "period", "month", "qtot_mm"]], 12, "qtot_mm")
        zc = x1.baseline_zero_counts(acc, "qtot_mm_acc12", group)
        zero_rows.append({"water_model": wm, "n_series": len(zc), "n_zero_acc12": int(zc["n_zero"].sum()), "n_nan_series": int(df.groupby("id")["qtot_mm"].apply(lambda s: s.isna().all()).sum())})
        if zero_rows[-1]["n_zero_acc12"] > 0:
            raise SystemExit(f"{wm}: zeros in the baseline 12-month accumulation of the observed runoff (stop, D176 e)")
        std, _ = x1.standardize_12m(df, "qtot_mm", group, spei.gamma_fit_fn, clip, "SRI_12", calendar=True)
        out[wm] = std[["id", "month", "SRI_12"]]
        log(f"  SRI-12 obsclim {wm}: {len(std)} rows")
    return out, pd.DataFrame(zero_rows)


def plant_matrix(df, col_, ids):
    d = df.copy()
    d["month"] = pd.to_datetime(d["month"]).astype("datetime64[ns]")
    m = d.pivot(index="id", columns="month", values=col_).reindex(index=ids).reindex(columns=MONTHS)
    return m.to_numpy()


def spearman_ci(x, y, rng):
    lo, hi = e3.boot_rho(x, y, rng)
    return e3.spearman(x, y), lo, hi


def main():
    global TAB
    paths, params, datasets = load_paths(), load_params(), load_datasets()
    cfg = yaml.safe_load(open(CONFIG_DIR / "x11.yaml", encoding="utf-8"))
    TAB = Path(paths["outputs_tables_dir"])
    proc, raw, x_dir = Path(paths["processed_dir"]), Path(paths["raw_dir"]), Path(paths["x_dir"])
    extra_root = Path(paths["isimip_sets_dir"])
    check_prerun(cfg, TAB)
    clip = float(params["spei_clip_bound"]["value"])
    thr = float(params["drought_spei_threshold"]["value"])

    # ---- (1) construction ------------------------------------------------------------------------------------------
    cells, weights, hydro_ids = hydro_cells(proc)
    log(f"hydro plants {len(hydro_ids)}, catchment cells {len(cells)}")
    catch, _ = build_spei_pm(proc, raw, extra_root, params, cells, weights)
    ref = pd.read_parquet(proc / "water_balance_catchment_w5e5.parquet", columns=["id", "month", "P"])
    ref["month"] = pd.to_datetime(ref["month"])
    chk = catch.assign(month=pd.to_datetime(catch["month"])).merge(ref, on=["id", "month"], suffixes=("", "_ref"), validate="one_to_one")
    dp = float((chk["P"] - chk["P_ref"]).abs().max())
    gate("construction", "catchment P recomputed from the pr files equals water_balance_catchment_w5e5.parquet (max abs mm)", dp, 1e-4, dp <= 1e-4 and len(chk) == len(ref))
    spm, fail = standardize_spei_pm(catch, clip)
    sri_by_wm, zeros = build_sri(raw, cells, weights, hydro_ids, clip)
    pd.concat([spm.assign(indicator="SPEI-PM-12", water_model="").rename(columns={"SPEI_PM_12": "value"}).drop(columns="distribution")] +
              [d.assign(indicator="SRI-12", water_model=wm).rename(columns={"SRI_12": "value"}) for wm, d in sri_by_wm.items()]).to_parquet(
        storage.assert_heavy_path(x_dir / "x11_hydro_indices.parquet"), index=False)

    p = e3.pops.load_populations(proc)
    hy = e3.col.region_of_plants(proc, p["hydro"])
    hy["grp"] = hy["macro_region"].map(e3.REGION_TO_ONS).replace({"SE": "SE/CO"})
    ids = list(hy["plant_uid"])
    wcap = hy["capacity_mw"].to_numpy()
    mats = {"SPEI-PM": plant_matrix(spm, "SPEI_PM_12", ids), **{f"SRI-{wm}": plant_matrix(d, "SRI_12", ids) for wm, d in sri_by_wm.items()}}
    nan_n = {k: int(np.isnan(v).sum()) for k, v in mats.items()}
    gate("construction", "NaN in SPEI-PM-12 and SRI-12 plant series, 2000-2019 (count)", sum(nan_n.values()), 0, sum(nan_n.values()) == 0)
    gate("construction", "zeros in the baseline accumulation of the observed runoff (count)", int(zeros["n_zero_acc12"].sum()), 0, int(zeros["n_zero_acc12"].sum()) == 0)
    cons = pd.DataFrame([{"item": "catchment P max abs diff (mm)", "value": dp}, {"item": "spei_pm_failed_series", "value": int((fail["n_months_failed"] > 0).sum())},
                         *[{"item": f"sri_zero_baseline_{r.water_model}", "value": r.n_zero_acc12} for r in zeros.itertuples()]])
    cons.to_csv(TAB / "x11_construction.csv", index=False, lineterminator="\n")

    # regional series of every indicator
    series, caps = e3.hydro_regional(proc)  # SPEI_12 (HS) and SPI_12, as E3
    reg = {}
    for g in GROUPS:
        sel = (hy["grp"] == g).to_numpy()
        for k, m in mats.items():
            reg[(k, g)] = v11.regional_series(m[sel], wcap[sel])
        reg[("SRI-12", g)] = np.median(np.stack([reg[(f"SRI-{wm}", g)] for wm in WATER_MODELS]), axis=0)
        reg[("SPEI-HS", g)] = series[("SPEI_12", g)]
        reg[("SPI-12", g)] = series[("SPI_12", g)]
    ena = pd.read_parquet(proc / "ena_monthly.parquet")
    ena_g = {"SE/CO": "SE", "S": "S", "NE": "NE", "N": "N"}
    ena_anom = {g: ena[ena["id_subsistema"] == ena_g[g]].set_index("month").loc[MONTHS, "ena_anom"].to_numpy() for g in GROUPS}
    ser_rows = [{"group": g, "index": k, "month": m, "index_value": v, "ena_anom": a}
                for (k, g), x in reg.items() for m, v, a in zip(MONTHS, x, ena_anom[g])]
    pd.DataFrame(ser_rows).to_csv(TAB / "x11_regional_series.csv", index=False, lineterminator="\n")

    # ---- (2) G1: SPEI-HS and SPI-12 through the E3 loops with the E3 seeds ------------------------------------------------
    ref_s = pd.read_csv(TAB / "e3_spearman.csv")
    rows, k = [], 0
    for g in GROUPS:
        for name, key in (("SPEI_12", "SPEI-HS"), ("SPI_12", "SPI-12")):
            x = reg[(key, g)]
            for L in LAGS:
                xs, ys = x[: len(x) - L], ena_anom[g][L:]
                ok = np.isfinite(xs) & np.isfinite(ys)
                xs, ys = xs[ok], ys[ok]
                r, lo, hi = spearman_ci(xs, ys, np.random.default_rng([23, 4, k]))
                k += 1
                rows.append({"group": g, "index": key, "lag": L, "n": int(len(xs)), "rho": r, "ci_lo": lo, "ci_hi": hi, "gw": float(caps.loc[g, "gw"]), "n_plants": int(caps.loc[g, "n_plants"])})
    mine = pd.DataFrame(rows)
    rf = ref_s.assign(index=ref_s["index"].map({"SPEI_12": "SPEI-HS", "SPI_12": "SPI-12"}))
    mg = mine.merge(rf, on=["group", "index", "lag"], suffixes=("", "_ref"), validate="one_to_one")
    d = float(max((mg["rho"] - mg["rho_ref"]).abs().max(), (mg["ci_lo"] - mg["ci_lo_ref"]).abs().max(), (mg["ci_hi"] - mg["ci_hi_ref"]).abs().max()))
    gate("G1", "SPEI-HS and SPI-12 rho and interval equal e3_spearman.csv, 56 rows (max abs)", d, 1e-9, d <= 1e-9 and len(mg) == len(ref_s))
    se = mine[(mine["group"] == "SE/CO") & (mine["lag"] == 0)].set_index("index")["rho"]
    gate("G1", "SE/CO lag 0 rho SPEI-HS and SPI-12 (published after D235: 0.372437 and 0.394577)", f"{se['SPEI-HS']:.6f} and {se['SPI-12']:.6f}", "0.372437 and 0.394577", abs(se["SPEI-HS"] - 0.372437) < 5e-7 and abs(se["SPI-12"] - 0.394577) < 5e-7)

    # ---- (3) new indicators ------------------------------------------------------------------------------------------
    codes = cfg["x11_seeds"]["value"]["indicator_code"]
    rcode = cfg["x11_seeds"]["value"]["region_code"]
    new = {"SPEI-PM": "SPEI-PM", "SRI-12": "SRI-12", **{f"SRI-{wm}": f"SRI-{wm}" for wm in WATER_MODELS}}
    code_of = {"SPEI-PM": codes["SPEI-PM"], "SRI-12": codes["SRI-12"], **{f"SRI-{wm}": codes[f"SRI-{wm}"] for wm in WATER_MODELS}}
    for name in new:
        for g in GROUPS:
            x = reg[(name, g)]
            for L in LAGS:
                xs, ys = x[: len(x) - L], ena_anom[g][L:]
                ok = np.isfinite(xs) & np.isfinite(ys)
                xs, ys = xs[ok], ys[ok]
                r, lo, hi = spearman_ci(xs, ys, np.random.default_rng([23, 411, 1, code_of[name], rcode[g], L]))
                rows.append({"group": g, "index": name, "lag": L, "n": int(len(xs)), "rho": r, "ci_lo": lo, "ci_hi": hi, "gw": float(caps.loc[g, "gw"]), "n_plants": int(caps.loc[g, "n_plants"])})
    sp = pd.DataFrame(rows)
    sp["ci_excludes_0"] = (sp["ci_lo"] > 0) | (sp["ci_hi"] < 0)
    sp.to_csv(TAB / "x11_spearman.csv", index=False, lineterminator="\n")

    # hit rate: SPEI-HS and SPI-12 with the E3 seeds and order of k; the new indicators with the X11 seeds
    hrows, kk = [], 0
    for g in GROUPS:
        ev_all = hr.event_flags(ena_anom[g])
        for key in ("SPEI-HS", "SPI-12"):
            idx = reg[(key, g)]
            for L in LAGS:
                hrows.append(_hit(idx, ev_all, L, thr, key, g, np.random.default_rng([23, 5, kk])))
                kk += 1
    ref_h = pd.read_csv(TAB / "e3_hit_rate.csv")
    ref_h = ref_h.assign(index=ref_h["index"].map({"SPEI_12": "SPEI-HS", "SPI_12": "SPI-12"}))
    mh = pd.DataFrame(hrows).merge(ref_h, on=["group", "index", "lag"], suffixes=("", "_ref"), validate="one_to_one")
    dh = float(np.nanmax([(mh[c] - mh[c + "_ref"]).abs().max() for c in ("hits", "false_alarms", "lift", "HSS", "HSS_lo", "HSS_hi")]))
    gate("G1", "SPEI-HS and SPI-12 hit-rate table equals e3_hit_rate.csv, 56 rows (max abs)", dh, 1e-9, dh <= 1e-9 and len(mh) == len(ref_h))
    for name in new:
        for g in GROUPS:
            ev_all = hr.event_flags(ena_anom[g])
            for L in LAGS:
                hrows.append(_hit(reg[(name, g)], ev_all, L, thr, name, g, np.random.default_rng([23, 411, 2, code_of[name], rcode[g], L])))
    hit = pd.DataFrame(hrows)
    hit.to_csv(TAB / "x11_hit_rate.csv", index=False, lineterminator="\n")

    # ---- (4) reading --------------------------------------------------------------------------------------------------
    s0 = sp[(sp["group"] == "SE/CO") & (sp["lag"] == 0)].set_index("index")
    ci = {k_: (float(s0.loc[k_, "ci_lo"]), float(s0.loc[k_, "ci_hi"])) for k_ in ("SPEI-HS", "SPEI-PM", "SPI-12", "SRI-12")}
    rd = v11.reading(ci)
    rrows = [{"item": "label", "value": rd["label"]}] + [{"item": f"pair {a}", "value": v} for a, v in rd["pairs"].items()]
    rrows += [{"item": f"rho SE/CO lag 0 {k_}", "value": f"{s0.loc[k_, 'rho']:.4f} ({ci[k_][0]:.4f} to {ci[k_][1]:.4f})"} for k_ in ci]
    pd.DataFrame(rrows).to_csv(TAB / "x11_reading.csv", index=False, lineterminator="\n")
    log(f"reading: {rd}")
    gate("G2", "reading rule applied to SE/CO lag 0", rd["label"], "pre-registered in x11_reading", True)
    gate("G3", "rho with interval and n by region and indicator, and hit rate with the number of signal months, written", len(sp) + len(hit), "rows", True)
    pd.DataFrame(GATES).to_csv(TAB / "x11_gates.csv", index=False, lineterminator="\n")


def _hit(idx, ev_all, L, thr, name, g, rng):
    sig = idx[: len(idx) - L] <= thr
    ev = ev_all[L:]
    st = hr.table_stats(sig, ev)
    n_sig = int(sig.sum())
    row = {"group": g, "index": name, "lag": L, "main": L == 0, "n": len(sig), "n_signal": n_sig, "n_event": int(ev.sum()), "reportable": n_sig >= hr.MIN_SIGNAL, **st}
    if n_sig >= hr.MIN_SIGNAL:
        bi = hedge.mbb_indices(len(sig), hr.BLOCK, hr.N_SIM, rng)
        boot = pd.DataFrame([hr.table_stats(sig[i], ev[i]) for i in bi])
        for m in ("P_event_given_signal", "lift", "POD", "HSS"):
            row[m + "_lo"], row[m + "_hi"] = hedge.percentile_ci(boot[m])
    else:
        for m in ("P_event_given_signal", "lift", "POD", "HSS"):
            row[m] = np.nan
            row[m + "_lo"] = row[m + "_hi"] = np.nan
    return row


if __name__ == "__main__":
    main()
