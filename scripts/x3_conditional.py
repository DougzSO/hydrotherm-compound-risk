"""X3: thermal capacity under the hydro drought, X2 and X7 side by side with a paired CI (D193, docs/extension/X3_PRERUN.txt).

For each GCM, H_t = 1 when the capacity share of the operating hydro fleet in drought (E1 population, Itaipu b) is above the P90 of the baseline
share of the same GCM (E1 variant A, X2 Y7) in the 349-month window of X2 (baseline 1985-12..2014-12, future 2041-12..2070-12). G is the X7 GW under
the trigger scaled by delta (the X7 series truncated to the window, its P10 unchanged) and the X2 derated GW. Statistic: E[G | H] - E[G] (GW) and the ratio,
in each period and future minus baseline, with P(H). One block index of 12 months is drawn per variant, indicator, scenario and GCM and applied to H, to the X2
series and to the X7 series (paired); baseline and future are drawn independently; 5,000 draws, 95% percentile interval. The SRI-12 is computed per member
(GCM x water model) and aggregated by the median of the 4 water models, in the point and in every draw. The simple sum X2 + X7 is a series (K5).
Refuses to run unless the digest of docs/extension/X3_PRERUN.txt matches params.yaml (G8). Cache D174: tmp_dir/x3_cache (H series).
Writes x3_conditional, x3_conditional_x2, x3_thermal_sum, x3_hydro_exposed, x3_side_by_side, x3_ci, x3_variants, x3_sanity.
"""

import hashlib
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from craei import storage
from craei.config import load_datasets, load_params, load_paths
from craei.exposure import hedge
from craei.hazards import x1, x2, x3

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_populations as pops  # noqa: E402
import x2_conditional as x2c  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
KEYS = ["scope", "cls", "bound", "variant"]
PERIODS = ["baseline", *x3.SCEN]
CACHE_VERSION = "1"
STATS = ["cond", "unc", "diff", "ratio"]
X2_PRIMARY = ("total", "all", "high", "tasmax")


def log(msg):
    print(msg, flush=True)


def check_prerun(params):
    txt = (REPO / "docs" / "extension" / "X3_PRERUN.txt").read_text(encoding="utf-8")
    rec = re.search(r"\n([0-9a-f]{64})\n", txt)
    if rec is None or rec.group(1) != x3.prerun_digest(params):
        raise SystemExit("X3_PRERUN.txt digest differs from the x3_* settings in params.yaml: stop (G8)")
    log(f"G8 digest {rec.group(1)[:16]}... equals the recomputed one")


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def member_sri(x_dir, ids, cap, thr, models):
    """(gcm, water model, period, 349) capacity share of the operating hydro fleet with SRI_12 <= thr, per water model (sorted)."""
    files = sorted(x_dir.glob("x1_sri_*.parquet"))
    out, wms = np.empty((len(models), len(files), 4, x3.N_MONTHS)), []
    for wi, f in enumerate(files):
        df = pd.read_parquet(f, columns=["id", "model", "water_model", "scenario", "month", "SRI_12"],
                             filters=[("scale", "==", "catchment"), ("id", "in", ids)])
        wms.append(str(df["water_model"].iloc[0]))
        for gi, g in enumerate(models):
            for pi, per in enumerate(x2c.PERIODS):
                months = x2c.BASE_MONTHS if per == "historical" else x2c.FUT_MONTHS
                out[gi, wi, pi] = x2c.share_series(df[(df["model"] == g) & (df["scenario"] == per)], ids, months, "SRI_12", thr, cap)
    return out, wms


def h_arrays(proc, x_dir, tmp_dir, hydro, thr, models):
    """H series (indicator, gcm, period, 349), member SRI (gcm, water model, period, 349) and the water-model names; cached (D174)."""
    ids, cap = list(hydro["plant_uid"]), hydro["capacity_mw"].to_numpy(float)
    srcs = [proc / "spei.parquet", x_dir / "x1_spei_pm.parquet", *sorted(x_dir.glob("x1_sri_*.parquet"))]
    sig = x1.signature(ids, [f"{p.name}:{sha_file(p)}" for p in srcs], {"thr": thr, "version": CACHE_VERSION, "models": ",".join(models)},
                       n_rows=len(ids))
    f = tmp_dir / "x3_cache" / "x3_h.npz"
    if f.exists():
        z = np.load(f, allow_pickle=False)
        if not x1.cache_mismatch(z, sig):
            log("cache D174: x3_h.npz is valid")
            return z["h"], z["sri"], [str(s) for s in z["wms"]]
        log(f"cache D174: x3_h.npz refused ({x1.cache_mismatch(z, sig)}), regenerated")
    hs = x2c.h_series(proc, x_dir, hydro, thr, models)
    h = np.stack([[[hs[(i, g, p)] for p in x2c.PERIODS] for g in models] for i in x3.INDICATORS])
    sri, wms = member_sri(x_dir, ids, cap, thr, models)
    storage.assert_heavy_path(f)
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, h=h, sri=sri, wms=np.array(wms), **sig)
    return h, sri, wms


def same_index(a, b):
    """Equality of two time indexes by timestamp, whatever the datetime unit (ms in the parquet files, ns in the window)."""
    return bool((pd.DatetimeIndex(a).astype("datetime64[ns]") == pd.DatetimeIndex(b).astype("datetime64[ns]")).all()) and len(a) == len(b)


def x7_series(nat, v, wm, gcm, coast, scen):
    """(349,) GW under the trigger of a member, truncated to the window of the period; raises if the months differ from the window."""
    s = nat[(nat["variant"] == v) & (nat["water_model"] == wm) & (nat["gcm"] == gcm) & (nat["coast_km"] == coast) & (nat["scenario"] == scen)]
    s = x3.truncate_to_window(s, scen).sort_values("month")
    if not same_index(s["month"], x3.window_index(scen)) or s["gw_trigger"].isna().any():
        raise ValueError(f"X7 {v}/{wm}/{gcm}/{coast}/{scen}: months differ from the window or NaN (G3)")
    return s["gw_trigger"].to_numpy(float)


def block_stats(h, d, w):
    """Point (series,) and draws (n_sim, series) of E[d|H], E[d], their difference and ratio, on one index."""
    pt = dict(zip(STATS, (a[0] for a in x2.conditional_difference(h, d))))
    dr = dict(zip(STATS, x2.conditional_difference(h, d, w)))
    return pt, dr


def ci(a):
    return np.nanpercentile(a, 2.5, axis=0), np.nanpercentile(a, 97.5, axis=0)


def emit(metas, per_pt, per_dr, extra):
    """Records of one block: per_pt/per_dr {period: (pt, dr)} -> list of dicts (periods x rows), with the change future - baseline."""
    recs = []
    pb, db = per_pt["baseline"], per_dr["baseline"]
    for per in PERIODS:
        pt, dr = per_pt[per], per_dr[per]
        cis = {k: ci(dr[k]) for k in STATS}
        if per != "baseline":
            dd = {k: dr[k] - db[k] for k in STATS}
            dcis = {k: ci(dd[k]) for k in STATS}
        for r, meta in enumerate(metas):
            rec = {**meta, **extra[per], "scenario": per}
            for k in STATS:
                rec[k], rec[f"{k}_lo"], rec[f"{k}_hi"] = pt[k][r], cis[k][0][r], cis[k][1][r]
                if per != "baseline":
                    rec[f"d_{k}"], rec[f"d_{k}_lo"], rec[f"d_{k}_hi"] = pt[k][r] - pb[k][r], dcis[k][0][r], dcis[k][1][r]
                else:
                    rec[f"d_{k}"] = rec[f"d_{k}_lo"] = rec[f"d_{k}_hi"] = np.nan
            recs.append(rec)
    return recs


def run_block(h_members, d_members, seeds, n_sim, block):
    """Per period: point and draws of the block, median over members (members=1 for every indicator but the SRI)."""
    per_pt, per_dr, extra = {}, {}, {}
    for per in PERIODS:
        w = x2.bootstrap_weights(x3.N_MONTHS, block, n_sim, np.random.default_rng(seeds[per]))
        pts, drs, phs, nhs = [], [], [], []
        for hm, dm in zip(h_members[per], d_members[per]):
            pt, dr = block_stats(hm["event"], dm, w)
            pts.append(pt)
            drs.append(dr)
            phs.append(hm["event"].mean())
            nhs.append(int(hm["event"].sum()))
        if len(pts) == 1:
            per_pt[per], per_dr[per] = pts[0], drs[0]
        else:
            per_pt[per] = {k: np.nanmedian(np.stack([p[k] for p in pts]), axis=0) for k in STATS}
            per_dr[per] = {k: np.nanmedian(np.stack([d[k] for d in drs]), axis=0) for k in STATS}
        extra[per] = {"p_h": float(np.median(phs)), "n_h": float(np.median(nhs))}
    return per_pt, per_dr, extra




def build_long(params, datasets, H, SRI, wms, mon, nat, sanity):
    """Records per GCM (long) of the three families: x7 (G of the trigger), sum (X2 total, a high, tasmax, plus the X7 series) and x2."""
    models = datasets["models"]
    n_sim, block = int(params["x3_ci"]["value"]["n_sim"]), int(params["x3_ci"]["value"]["block_months"])
    prefix = params["x3_seed"]["value"]["prefix"]
    deltas = [int(d) for d in params["x3_delta_pct"]["value"]]
    coast_p, coast_s = int(params["x3_scope"]["value"]["coast_km_primary"]), [int(c) for c in params["x3_scope"]["value"]["coast_km_sensitivity"]]
    coasts = [coast_p, *coast_s]
    per_x2 = {"baseline": "historical", **{s: s for s in x3.SCEN}}
    x2_piv = {}
    for g in models:
        sub = mon[mon["gcm"] == g]
        for per in PERIODS:
            p = sub[sub["scenario"] == per_x2[per]].pivot_table(index=KEYS, columns="month", values="derate_gw")
            if not same_index(p.columns, x3.window_index(per)) or p.isna().any().any():
                raise ValueError(f"X2 {g}/{per}: months differ from the window or NaN (G3)")
            x2_piv[(g, per)] = p
    keys_x2 = list(x2_piv[(models[0], "baseline")].index)
    if any(list(x2_piv[(g, per)].index) != keys_x2 for g in models for per in PERIODS):
        raise ValueError("X2 series keys differ among GCMs or periods")
    k_prim = keys_x2.index(X2_PRIMARY)
    recs = []
    for v in (0, 1, 2):
        wmv = sorted(nat[nat["variant"] == v]["water_model"].unique())
        inds = x3.INDICATORS if v == 0 else ["spi"]
        cv = coasts if v == 0 else [coast_p]
        metas = [{"family": "x7", "coast_km": c, "delta_pct": d} for c in cv for d in deltas]
        if v == 0:
            metas += [{"family": "sum", "coast_km": c, "delta_pct": d} for c in cv for d in deltas]
        for ind in inds:
            ii = x3.INDICATORS.index(ind)
            for gi, g in enumerate(models):
                g7 = {(c, per, wm): x7_series(nat, v, wm, g, c, per) for c in cv for per in PERIODS for wm in wmv}
                seeds = {per: x3.seed(prefix, v, ind, per, gi + 1) for per in PERIODS}

                def rows(series_of, per):
                    x7r = np.stack([series_of(c) * d / 100.0 for c in cv for d in deltas])
                    if v == 0:
                        x7r = np.vstack([x7r, x3.stack_with_sum(x2_piv[(g, per)].to_numpy(float)[k_prim], x7r)])
                    return x7r

                if ind == "sri":
                    h_members, d_members = {per: [] for per in PERIODS}, {per: [] for per in PERIODS}
                    for wm in wmv:
                        wi = wms.index(wm)
                        q = hedge.p90_threshold(SRI[gi, wi, 0])
                        for pi, per in enumerate(PERIODS):
                            h_members[per].append({"event": hedge.events(SRI[gi, wi, pi], q)})
                            d_members[per].append(rows(lambda c, per=per, wm=wm: g7[(c, per, wm)], per))
                else:
                    q = hedge.p90_threshold(H[ii, gi, 0])
                    h_members = {per: [{"event": hedge.events(H[ii, gi, pi], q)}] for pi, per in enumerate(PERIODS)}
                    d_members = {per: [rows(lambda c, per=per: np.median(np.stack([g7[(c, per, wm)] for wm in wmv]), axis=0), per)] for per in PERIODS}
                pt7, dr7, ex7 = run_block(h_members, d_members, seeds, n_sim, block)
                for rec in emit(metas, pt7, dr7, ex7):
                    recs.append({**rec, "variant": v, "indicator": ind, "gcm": g, "scope": None, "cls": None, "bound": None, "tvariant": None})
                if v != 0:
                    continue
                q2 = hedge.p90_threshold(H[ii, gi, 0])
                h2 = {per: [{"event": hedge.events(H[ii, gi, pi], q2)}] for pi, per in enumerate(PERIODS)}
                d2 = {per: [x2_piv[(g, per)].to_numpy(float)] for per in PERIODS}
                pt2, dr2, ex2 = run_block(h2, d2, seeds, n_sim, block)
                metas2 = [{"family": "x2", "coast_km": np.nan, "delta_pct": np.nan, "scope": k[0], "cls": k[1], "bound": k[2], "tvariant": k[3]} for k in keys_x2]
                for rec in emit(metas2, pt2, dr2, ex2):
                    recs.append({**rec, "variant": 0, "indicator": ind, "gcm": g})
                if ind != "sri":
                    i_sum = [i for i, m in enumerate(metas) if m["family"] == "sum"]
                    i_x7 = [i for i, m in enumerate(metas) if m["family"] == "x7"]
                    err = 0.0
                    for per in PERIODS:
                        for key in ("diff", "cond", "unc"):
                            a = dr7[per][key][:, i_sum]
                            b = dr7[per][key][:, i_x7] + dr2[per][key][:, [k_prim]]
                            m = ~(np.isnan(a) | np.isnan(b))
                            err = max(err, float(np.abs(a - b)[m].max()))
                    sanity.append({"item": f"pairing_sum_minus_components_{ind}_{g}", "value": err, "detail": "max abs over periods, rows, draws; cond, unc, diff"})
            log(f"variant {v} {ind}: {len(models)} GCMs done")
    return pd.DataFrame(recs)


KEYC = ["family", "variant", "indicator", "scenario", "coast_km", "delta_pct", "scope", "cls", "bound", "tvariant"]


def aggregate(long):
    """Median of the 5 GCMs of every statistic (point, lower and upper bound), range of the point, k GCMs whose CI excludes 0."""
    num = [c for c in long.columns if c not in KEYC + ["gcm", "level"]]
    t = long.copy()
    for c in ["coast_km", "delta_pct"]:
        t[c] = t[c].fillna(-1)
    for c in ["scope", "cls", "bound", "tvariant"]:
        t[c] = t[c].fillna("")
    t["_ex"] = ((t["diff_lo"] > 0) | (t["diff_hi"] < 0)).astype(int)
    t["_dex"] = ((t["d_diff_lo"] > 0) | (t["d_diff_hi"] < 0)).astype(int)
    g = t.groupby(KEYC, sort=False)
    a = g[num].median()
    a["n_gcm"] = g["gcm"].nunique()
    for c in ("diff", "d_diff", "unc", "d_unc", "p_h"):
        a[f"{c}_min"], a[f"{c}_max"] = g[c].min(), g[c].max()
    a["k_ci_excludes_zero_diff"], a["k_ci_excludes_zero_d_diff"] = g["_ex"].sum(), g["_dex"].sum()
    a = a.reset_index()
    a["coast_km"] = a["coast_km"].replace(-1, np.nan)
    a["delta_pct"] = a["delta_pct"].replace(-1, np.nan)
    for c in ["scope", "cls", "bound", "tvariant"]:
        a[c] = a[c].replace("", None)
    return a


def with_labels(df):
    df = df.copy()
    df["forcing_label"] = df["variant"].map(x3.LABEL)
    df.loc[df["family"] == "x2", "forcing_label"] = "temperatura (X2); o H do SRI carrega clima mais mudança de forçamento"
    df["sri_coupled_to_x7_trigger"] = df["indicator"] == "sri"
    return df


def main():
    paths, params, datasets = load_paths(), load_params(), load_datasets()
    check_prerun(params)
    proc, x_dir, tab, tmp = Path(paths["processed_dir"]), Path(paths["x_dir"]), Path(paths["outputs_tables_dir"]), Path(paths["tmp_dir"])
    thr = float(params["drought_spei_threshold"]["value"])
    models = datasets["models"]
    hydro = pops.load_populations(proc)["hydro"]
    hyd_cap = float(hydro["capacity_mw"].sum()) / 1000.0
    declared = float(params["x3_hydro_exposed"]["value"]["hydro_capacity_gw"])
    if abs(hyd_cap - declared) > 5e-4:
        raise SystemExit(f"operating hydro capacity {hyd_cap} GW differs from the declared {declared} GW")
    H, SRI, wms = h_arrays(proc, x_dir, tmp, hydro, thr, models)
    log(f"H series {H.shape}, member SRI {SRI.shape}, water models {wms}")
    sanity = [{"item": "hydro_capacity_gw", "value": hyd_cap, "detail": "sum of the E1 hydro population (Itaipu b)"}]
    hh = pd.read_csv(tab / "x2_h_series.csv")
    for ii, ind in enumerate(x3.INDICATORS):
        err = 0.0
        for gi, g in enumerate(models):
            for pi, per in enumerate(x2c.PERIODS):
                ref = hh[(hh["indicator"] == ind) & (hh["gcm"] == g) & (hh["period"] == per)].sort_values("month")["share"].to_numpy(float)
                err = max(err, float(np.abs(ref - H[ii, gi, pi]).max()))
        sanity.append({"item": f"h_series_max_abs_diff_{ind}", "value": err, "detail": "recomputed H share against x2_h_series.csv"})
    sanity.append({"item": "h_series_nan", "value": int(np.isnan(H).sum() + np.isnan(SRI).sum()), "detail": "NaN in the H and member SRI series"})
    sanity.append({"item": "months_per_period", "value": H.shape[-1], "detail": "349 in every H series"})
    mon = pd.read_parquet(x_dir / "x2_derate_monthly.parquet")
    nat = pd.read_parquet(x_dir / "x7_national_monthly.parquet")
    long = build_long(params, datasets, H, SRI, wms, mon, nat, sanity)
    long["level"] = "gcm"
    agg = aggregate(long)
    agg["level"] = "median_of_5_gcms"
    allr = with_labels(pd.concat([long, agg], ignore_index=True))
    write_tables(allr, long, agg, tab, params, hyd_cap)
    pd.DataFrame(sanity).to_csv(tab / "x3_sanity.csv", index=False, lineterminator="\n")
    log(f"rows: long {len(long)}, aggregated {len(agg)}")


def write_tables(allr, long, agg, tab, params, hyd_cap):
    def w(df, name):
        df.to_csv(tab / f"{name}.csv", index=False, lineterminator="\n")
        log(f"{name}: {len(df)} rows")

    cols_x7 = ["level", "variant", "indicator", "scenario", "coast_km", "delta_pct", "gcm", "p_h", "n_h", *[f"{k}{s}" for k in STATS for s in ("", "_lo", "_hi")],
               *[f"d_{k}{s}" for k in STATS for s in ("", "_lo", "_hi")], "diff_min", "diff_max", "d_diff_min", "d_diff_max", "n_gcm",
               "k_ci_excludes_zero_diff", "k_ci_excludes_zero_d_diff", "forcing_label", "sri_coupled_to_x7_trigger"]
    w(allr[(allr["family"] == "x7") & (allr["variant"] == 0)][cols_x7], "x3_conditional")
    cols_x2 = [c for c in cols_x7 if c not in ("variant", "coast_km", "delta_pct")]
    cols_x2[3:3] = ["scope", "cls", "bound", "tvariant"]
    w(allr[allr["family"] == "x2"][cols_x2], "x3_conditional_x2")

    sm = allr[allr["family"] == "sum"].copy()
    keym = ["level", "indicator", "scenario", "gcm"]
    comp7 = allr[(allr["family"] == "x7") & (allr["variant"] == 0)][[*keym, "coast_km", "delta_pct", "unc", "d_unc", "cond", "d_cond"]]
    comp7 = comp7.rename(columns={"unc": "x7_unc", "d_unc": "x7_d_unc", "cond": "x7_cond", "d_cond": "x7_d_cond"})
    comp2 = allr[(allr["family"] == "x2") & (allr["scope"] == X2_PRIMARY[0]) & (allr["cls"] == X2_PRIMARY[1]) & (allr["bound"] == X2_PRIMARY[2]) &
                 (allr["tvariant"] == X2_PRIMARY[3])][[*keym, "unc", "d_unc", "cond", "d_cond"]]
    comp2 = comp2.rename(columns={"unc": "x2_unc", "d_unc": "x2_d_unc", "cond": "x2_cond", "d_cond": "x2_d_cond"})
    sm = sm.merge(comp7, on=[*keym, "coast_km", "delta_pct"], how="left").merge(comp2, on=keym, how="left")
    sm["primary_sum"] = (sm["coast_km"] == float(params["x3_scope"]["value"]["coast_km_primary"])) & (sm["delta_pct"] == 100)
    sm = sm[[*cols_x7, "x2_unc", "x2_d_unc", "x2_cond", "x2_d_cond", "x7_unc", "x7_d_unc", "x7_cond", "x7_d_cond", "primary_sum"]]
    inc2 = pd.read_csv(tab / "x2_incremental.csv")
    inc2 = inc2[(inc2["scope"] == "total") & (inc2["cls"] == "all") & (inc2["bound"] == "high") & (inc2["variant"] == "tasmax")].set_index("scenario")["delta_gw_median"]
    g7 = pd.read_csv(tab / "x7_gw_trigger.csv")
    g7 = g7[(g7["variant"] == 0) & (g7["coast_km"] == 25) & (g7["metric"] == "increment_gw") & (g7["level"] == "summary")].groupby("scenario")["median_over_gcms"].first()
    v5 = pd.DataFrame([{"level": "published_v5_sum_of_medians", "variant": 0, "indicator": "n.a.", "scenario": s, "coast_km": 25, "delta_pct": 100,
                        "x2_d_unc": inc2[s], "x7_d_unc": g7[s], "d_unc": inc2[s] + g7[s], "primary_sum": True, "forcing_label": x3.LABEL[0]} for s in x3.SCEN])
    w(pd.concat([sm, v5], ignore_index=True), "x3_thermal_sum")

    ind = pd.read_csv(tab / "x1_fleet_null_indicators.csv")
    ind = ind[ind["fleet"] == "hydro"][["scenario", "indicator", "excess_pp"]].copy()
    ind["exposed_gw"] = x3.hydro_exposed_gw(ind["excess_pp"], hyd_cap)
    ind["hydro_capacity_gw"] = hyd_cap
    ind["role"] = np.where(ind["indicator"] == "SPI-12", "primary H of X3", np.where(ind["indicator"] == "SRI-12", "range; coupled mechanically to the X7 trigger", "range"))
    rng = ind.groupby("scenario").agg(min_gw=("exposed_gw", "min"), max_gw=("exposed_gw", "max"), min_excess_pp=("excess_pp", "min"), max_excess_pp=("excess_pp", "max")).reset_index()
    rng["min_indicator"] = [ind[ind["scenario"] == s].sort_values("exposed_gw").iloc[0]["indicator"] for s in rng["scenario"]]
    rng["max_indicator"] = [ind[ind["scenario"] == s].sort_values("exposed_gw").iloc[-1]["indicator"] for s in rng["scenario"]]
    ind["forcing_label"] = "X1 publicado, 4 modelos hídricos: clima mais mudança de forçamento (SRI-12)"
    w(pd.concat([ind.assign(level="indicator"), rng.assign(level="range_of_4_indicators", hydro_capacity_gw=hyd_cap)], ignore_index=True), "x3_hydro_exposed")

    rows = []
    for s in x3.SCEN:
        def pick(fam, **kw):
            m = agg[(agg["family"] == fam) & (agg["variant"] == 0) & (agg["indicator"] == "spi") & (agg["scenario"] == s)]
            for k, v in kw.items():
                m = m[m[k] == v]
            return m.iloc[0]

        x7r, sr = pick("x7", coast_km=25, delta_pct=100), pick("sum", coast_km=25, delta_pct=100)
        x2r = pick("x2", scope=X2_PRIMARY[0], cls=X2_PRIMARY[1], bound=X2_PRIMARY[2], tvariant=X2_PRIMARY[3])
        h = rng[rng["scenario"] == s].iloc[0]
        rows.append({"scenario": s, "thermal_x2_d_unc_gw": x2r["d_unc"], "thermal_x7_d_unc_gw_delta100_25km": x7r["d_unc"], "thermal_sum_d_unc_gw": sr["d_unc"],
                     "thermal_sum_d_unc_lo": sr["d_unc_lo"], "thermal_sum_d_unc_hi": sr["d_unc_hi"], "thermal_sum_cond_gw_spi": sr["cond"],
                     "thermal_sum_d_diff_gw_spi": sr["d_diff"], "thermal_sum_d_diff_lo": sr["d_diff_lo"], "thermal_sum_d_diff_hi": sr["d_diff_hi"],
                     "hydro_exposed_min_gw": h["min_gw"], "hydro_exposed_max_gw": h["max_gw"], "hydro_min_indicator": h["min_indicator"], "hydro_max_indicator": h["max_indicator"],
                     "hydro_exposed_spi_gw": ind[(ind["scenario"] == s) & (ind["indicator"] == "SPI-12")]["exposed_gw"].iloc[0],
                     "added": False, "note": "thermal in derated GW (delta 100%, ceiling), hydro in exposed capacity: different units, never added",
                     "forcing_label": x3.LABEL[0]})
    w(pd.DataFrame(rows), "x3_side_by_side")

    vv = allr[(allr["family"] == "x7") & (allr["indicator"] == "spi") & (allr["coast_km"] == 25)]
    ctr = []
    for s in PERIODS:
        for d in [int(x) for x in params["x3_delta_pct"]["value"]]:
            base = agg[(agg["family"] == "x7") & (agg["indicator"] == "spi") & (agg["coast_km"] == 25) & (agg["delta_pct"] == d) & (agg["scenario"] == s)]
            b0 = base[base["variant"] == 0].iloc[0]
            gb = long[(long["family"] == "x7") & (long["indicator"] == "spi") & (long["coast_km"] == 25) & (long["delta_pct"] == d) & (long["scenario"] == s)]
            for vn in (1, 2):
                bv = base[base["variant"] == vn].iloc[0]
                row = {"level": "contrast_vs_primary_median_of_5", "variant": vn, "indicator": "spi", "scenario": s, "coast_km": 25, "delta_pct": d}
                for c in ("p_h", "unc", "diff", "d_unc", "d_diff"):
                    row[f"{c}_variant_minus_primary"] = bv[c] - b0[c]
                    pg = gb[gb["variant"] == vn].set_index("gcm")[c] - gb[gb["variant"] == 0].set_index("gcm")[c]
                    row[f"{c}_gcm_diff_min"], row[f"{c}_gcm_diff_max"] = pg.min(), pg.max()
                row["forcing_label"] = x3.LABEL[vn]
                ctr.append(row)
    w(pd.concat([vv[[c for c in cols_x7 if c != "sri_coupled_to_x7_trigger"]], pd.DataFrame(ctr)], ignore_index=True), "x3_variants")

    keep = ["family", "variant", "indicator", "scenario", "coast_km", "delta_pct", "scope", "cls", "bound", "tvariant"]
    parts = []
    for k in STATS:
        for kind, pre in (("level", ""), ("change_future_minus_baseline", "d_")):
            d = agg if kind == "level" else agg[agg["scenario"] != "baseline"]
            t = d[keep].copy()
            t["measure"], t["kind"] = k, kind
            t["point_median"], t["ci_lo_median"], t["ci_hi_median"] = d[f"{pre}{k}"], d[f"{pre}{k}_lo"], d[f"{pre}{k}_hi"]
            if k in ("diff", "unc"):
                t["point_min"], t["point_max"] = d[f"{pre}{k}_min"], d[f"{pre}{k}_max"]
            t["n_gcm"] = d["n_gcm"]
            parts.append(t)
    cdf = pd.concat(parts, ignore_index=True)
    cdf["forcing_label"] = cdf["variant"].map(x3.LABEL)
    w(cdf, "x3_ci")


if __name__ == "__main__":
    main()
