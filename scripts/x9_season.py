"""X9 S1: seasonality (D198, docs/extension/X9_PRERUN.txt).

(1) Calendar-month profiles (12) of the increase (future minus baseline) of the fraction of the fleet under the X7 trigger (25 km, primary), of the
X7 GW at delta 100%, of the X2 derating (total, a high, tasmax) and of their sum (X3 K5, with its overlap limitation). The X7 profiles use the
published 360-month windows; the X2 and the sum the 349-month window of the X3. Members (water model x GCM) are aggregated as calendar means per
member, median over the 4 water models, then median over the 5 GCMs (J5).
(2) Joint H and T events of the E1 (series of e1_hedge_series.csv reused, variant A, operating fleet) by calendar month, baseline and future.
(3) E[G | H, season], E[G | season], difference, ratio and P(H | season) of the X7 (H by the SPI-12, delta 100%, 25 km, 349 months) by season
(DJF, MAM, JJA, SON), with the K8 method of the X3.
CI: moving blocks of 12 months, one index for the series of the period, 5,000 draws, baseline and future independent, seeds
[23, 49, 1, component, scenario, GCM]. Refuses to run unless the digest of X9_PRERUN.txt matches params.yaml (G6). Cache D174: tmp_dir/x9_cache.
Writes x9_season_profiles, x9_season_events, x9_season_conditional and x9_season_sanity (G2 and G3).
"""

import re
import sys
import time
from math import isfinite
from pathlib import Path

import numpy as np
import pandas as pd

from craei.config import load_datasets, load_params, load_paths
from craei.exposure import hedge
from craei.hazards import x2, x3, x9

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_populations as pops  # noqa: E402
import x3_conditional as x3c  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
PERIODS = ["baseline", *x9.SCEN]
PER_X2 = {"baseline": "historical", **{s: s for s in x9.SCEN}}
X2_SEL = ("total", "all", "high", "tasmax")


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def check_prerun(params):
    txt = (REPO / "docs" / "extension" / "X9_PRERUN.txt").read_text(encoding="utf-8")
    rec = re.search(r"\n([0-9a-f]{64})\n", txt)
    if rec is None or rec.group(1) != x9.prerun_digest(params):
        raise SystemExit("X9_PRERUN.txt digest differs from the x9_* settings in params.yaml: stop (G6)")
    log(f"G6 digest {rec.group(1)[:16]}... equals the recomputed one")


def ci(a, axis=0):
    return np.nanpercentile(a, 2.5, axis=axis), np.nanpercentile(a, 97.5, axis=axis)


def x7_member_series(nat, v, wm, gcm, coast, per):
    s = nat[(nat["variant"] == v) & (nat["water_model"] == wm) & (nat["gcm"] == gcm) & (nat["coast_km"] == coast) & (nat["scenario"] == per)].sort_values("month")
    if s["gw_trigger"].isna().any() or len(s) != 360:
        raise ValueError(f"X7 {wm}/{gcm}/{per}: expected 360 months without NaN")
    return pd.DatetimeIndex(s["month"]), s["gw_trigger"].to_numpy(float), float(s["fleet_gw"].iloc[0])


def profile_block(series, months_by_per, seeds, n_sim, block):
    """series {period: (members, n)}; returns per period the calendar profile point (12,) and draws (n_sim, 12), median over the members."""
    out = {}
    for per in PERIODS:
        x = series[per]
        w = x2.bootstrap_weights(x.shape[1], block, n_sim, np.random.default_rng(seeds[per]))
        m = months_by_per[per]
        pt = np.nanmedian(x9.calendar_means(x, m), axis=0)
        dr = np.nanmedian(x9.weighted_calendar_means(x, m, w), axis=1)
        out[per] = (pt, dr)
    return out


def emit_profile(blk, meta, scale=1.0):
    """Records (one per calendar month and period) with level, point, CI and the change future - baseline."""
    recs = []
    pb, db = blk["baseline"]
    for per in PERIODS:
        pt, dr = blk[per]
        lo, hi = ci(dr * scale)
        for k in range(12):
            r = {**meta, "scenario": per, "month": k + 1, "value": pt[k] * scale, "lo": lo[k], "hi": hi[k]}
            if per != "baseline":
                d = (dr - db) * scale
                dlo, dhi = ci(d)
                r.update(increase=(pt[k] - pb[k]) * scale, increase_lo=dlo[k], increase_hi=dhi[k])
            else:
                r.update(increase=np.nan, increase_lo=np.nan, increase_hi=np.nan)
            recs.append(r)
    return recs


def aggregate(long, keys):
    num = [c for c in long.columns if c not in keys + ["gcm", "level"]]
    g = long.groupby(keys, sort=False)
    a = g[num].median().reset_index()
    a["n_gcm"] = g["gcm"].nunique().to_numpy()
    return a


def main():
    paths, params, datasets = load_paths(), load_params(), load_datasets()
    check_prerun(params)
    proc, x_dir, tab, tmp = Path(paths["processed_dir"]), Path(paths["x_dir"]), Path(paths["outputs_tables_dir"]), Path(paths["tmp_dir"])
    cfg = params["x9_season"]["value"]
    n_sim, block = int(cfg["ci"]["n_sim"]), int(cfg["ci"]["block_months"])
    prefix = params["x9_seed"]["value"]["prefix"]
    models = datasets["models"]
    nat = pd.read_parquet(x_dir / "x7_national_monthly.parquet")
    mon = pd.read_parquet(x_dir / "x2_derate_monthly.parquet")
    v, coast, delta = int(cfg["x7"]["variant"]), int(cfg["x7"]["coast_km"]), float(cfg["x7"]["delta_pct"]) / 100.0
    wms = sorted(nat[nat["variant"] == v]["water_model"].unique())
    sanity = []

    # ---- (1) profiles
    x2_piv = {}
    for g in models:
        for per in PERIODS:
            p = mon[(mon["gcm"] == g) & (mon["scenario"] == PER_X2[per]) & (mon["scope"] == X2_SEL[0]) & (mon["cls"] == X2_SEL[1])
                    & (mon["bound"] == X2_SEL[2]) & (mon["variant"] == X2_SEL[3])].sort_values("month")
            if not x3c.same_index(p["month"], x3.window_index(per)) or p["derate_gw"].isna().any():
                raise ValueError(f"X2 {g}/{per}: months differ from the 349-month window or NaN")
            x2_piv[(g, per)] = p["derate_gw"].to_numpy(float)
    recs = []
    for gi, g in enumerate(models):
        s7, s7_w, s7_sum, m360, m349 = {}, {}, {}, {}, {}
        fleet = None
        for per in PERIODS:
            members = []
            for wm in wms:
                idx, x, fleet = x7_member_series(nat, v, wm, g, coast, per)
                members.append(x)
            m360[per] = idx.month.to_numpy()
            s7_w[per] = np.stack(members)
            s7[per] = s7_w[per] / fleet * 100.0
            m349[per] = pd.DatetimeIndex(x3.window_index(per)).month.to_numpy()
            members349 = np.stack([x3c.x7_series(nat, v, wm, g, coast, per) for wm in wms]) * delta
            s7_sum[per] = members349 + x2_piv[(g, per)][None, :]
        seeds1 = {per: x9.seed(prefix, "x7_fraction_profile", per, gi + 1) for per in PERIODS}
        seeds2 = {per: x9.seed(prefix, "x2_derate_profile", per, gi + 1) for per in PERIODS}
        seeds3 = {per: x9.seed(prefix, "sum_profile", per, gi + 1) for per in PERIODS}
        b1 = profile_block(s7, m360, seeds1, n_sim, block)
        b1w = profile_block(s7_w, m360, seeds1, n_sim, block)  # same seeds: the same index as the fraction
        b2 = profile_block({per: x2_piv[(g, per)][None, :] for per in PERIODS}, m349, seeds2, n_sim, block)
        b3 = profile_block(s7_sum, m349, seeds3, n_sim, block)
        for name, blk, comp in (("x7_fraction_pp", b1, 1), ("x7_gw", b1w, 1), ("x2_derate_gw", b2, 2), ("sum_gw", b3, 3)):
            recs += emit_profile(blk, {"level": "gcm", "component": name, "seed_component": comp, "gcm": g})
        # G2: calendar means weighted by the month counts reproduce the annual means of the X7 (members, 360 months) and of the X2 (349 months)
        for wm_i, wm in enumerate(wms):
            for per in PERIODS:
                sanity.append({"item": f"g2_x7_member|{wm}|{g}|{per}", "value": x9.annual_from_calendar(x9.calendar_means(s7_w[per][wm_i], m360[per]), m360[per]),
                               "detail": "weighted calendar means of the member (GW, 25 km, variant 0)"})
        for per in PERIODS:
            sanity.append({"item": f"g2_x2|{g}|{per}", "value": x9.annual_from_calendar(x9.calendar_means(x2_piv[(g, per)], m349[per]), m349[per]),
                           "detail": "weighted calendar means of the X2 derating (total, a high, tasmax; GW)"})
        log(f"profiles {g} done")
    long = pd.DataFrame(recs)
    agg = aggregate(long, ["component", "scenario", "month", "seed_component"])
    agg["level"] = "median_of_5_gcms"
    prof = pd.concat([long, agg], ignore_index=True)
    prof["label"] = "clima mais mudança de forçamento (histsoc baseline, 2015soc future) on the X7 side; the X2 is temperature only"
    prof["x7_window_months"] = np.where(prof["component"].str.startswith("x7"), "360 (published)", "349 (X3 window)")
    prof.to_csv(tab / "x9_season_profiles.csv", index=False, lineterminator="\n", float_format="%.10g")

    # ---- (2) joint events of the E1
    ev = params["x9_events"]["value"]
    s = pd.read_csv(tab / "e1_hedge_series.csv", parse_dates=["month"])
    met = pd.read_csv(tab / "e1_hedge_metrics.csv")
    met = met[(met["variant"] == "A") & (met["block"] == 12) & (met["fleet"] == ev["fleet"])]
    wn = {"baseline": 360, "future": 348}
    erecs = []
    for gi, g in enumerate(models):
        for per in x9.SCEN:
            wfut = x2.bootstrap_weights(wn["future"], block, n_sim, np.random.default_rng(x9.seed(prefix, "e1_joint_events", per, gi + 1)))
            wbase = x2.bootstrap_weights(wn["baseline"], block, n_sim, np.random.default_rng(x9.seed(prefix, "e1_joint_events", "baseline", gi + 1)))
            for h_ch, t_ch in ev["pairs"]:
                hs = s[(s["series"] == "H") & (s["channel"] == h_ch) & (s["model"] == g)]
                ts = s[(s["series"] == "T") & (s["fleet"] == ev["fleet"]) & (s["channel"] == t_ch) & (s["model"] == g)]
                hb, hf = hs[hs["period"] == "baseline"].sort_values("month"), hs[hs["period"] == per].sort_values("month")
                tb, tf = ts[ts["period"] == "baseline"].sort_values("month"), ts[ts["period"] == per].sort_values("month")
                qh, qt = hedge.p90_threshold(hb["value"].to_numpy(float)), hedge.p90_threshold(tb["value"].to_numpy(float))
                jb = x9.joint_events(hb["value"], tb["value"], qh, qt)
                jf = x9.joint_events(hf["value"], tf["value"], qh, qt)
                if not (len(jb) == wn["baseline"] and len(jf) == wn["future"] and (hb["month"].to_numpy() == tb["month"].to_numpy()).all()
                        and (hf["month"].to_numpy() == tf["month"].to_numpy()).all()):
                    raise ValueError(f"E1 series {g}/{per}/{h_ch}/{t_ch}: windows differ from 360 and 348 months or the series are not aligned")
                mb, mf = pd.DatetimeIndex(hb["month"]).month.to_numpy(), pd.DatetimeIndex(hf["month"]).month.to_numpy()
                cb, cf = x9.joint_counts_by_calendar(jb, mb), x9.joint_counts_by_calendar(jf, mf)
                nb, nf = x9.calendar_counts(mb), x9.calendar_counts(mf)
                fb = x9.weighted_calendar_means(jb.astype(float), mb, wbase)[:, 0, :]
                ff = x9.weighted_calendar_means(jf.astype(float), mf, wfut)[:, 0, :]
                for k in range(12):
                    lob, hib = ci(fb[:, k])
                    lof, hif = ci(ff[:, k])
                    dlo, dhi = ci(ff[:, k] - fb[:, k])
                    erecs.append({"level": "gcm", "h_channel": h_ch, "t_channel": t_ch, "scenario": per, "gcm": g, "month": k + 1, "count_baseline": int(cb[k]),
                                  "n_baseline": int(nb[k]), "freq_baseline": cb[k] / nb[k], "freq_baseline_lo": lob, "freq_baseline_hi": hib,
                                  "count_future": int(cf[k]), "n_future": int(nf[k]), "freq_future": cf[k] / nf[k], "freq_future_lo": lof, "freq_future_hi": hif,
                                  "change": cf[k] / nf[k] - cb[k] / nb[k], "change_lo": dlo, "change_hi": dhi})
                # G3: the monthly counts add up to the E1 total (P_HT x months of variant A, block 12)
                for per_i, (cnt, n) in (("baseline", (cb.sum(), wn["baseline"])), (per, (cf.sum(), wn["future"]))):
                    r = met[(met["h_channel"] == h_ch) & (met["t_channel"] == t_ch) & (met["model"] == g) & (met["period"] == per_i)]
                    if len(r) != 1:
                        raise ValueError(f"E1 metrics row not unique for {g}/{per_i}/{h_ch}/{t_ch}")
                    sanity.append({"item": f"g3_events|{h_ch}|{t_ch}|{g}|{per_i}", "value": float(cnt) - float(r["P_HT"].iloc[0]) * n,
                                   "detail": "joint events of the calendar months minus P_HT x months of e1_hedge_metrics.csv"})
        log(f"events {g} done")
    elong = pd.DataFrame(erecs).drop_duplicates(["h_channel", "t_channel", "scenario", "gcm", "month"])
    eagg = aggregate(elong, ["h_channel", "t_channel", "scenario", "month"])
    eagg["level"] = "median_of_5_gcms"
    ev_t = pd.concat([elong, eagg], ignore_index=True)
    ev_t["primary_pair"] = [(a, b) == tuple(ev["primary_pair"]) for a, b in zip(ev_t["h_channel"], ev_t["t_channel"])]
    ev_t.to_csv(tab / "x9_season_events.csv", index=False, lineterminator="\n", float_format="%.10g")

    # ---- (3) E[G | H] by season
    thr = float(params["drought_spei_threshold"]["value"])
    hydro = pops.load_populations(proc)["hydro"]
    H, SRI, wnames = x3c.h_arrays(proc, x_dir, tmp / "x9_cache", hydro, thr, models)
    ii = x3.INDICATORS.index("spi")
    crecs = []
    for gi, g in enumerate(models):
        q = hedge.p90_threshold(H[ii, gi, 0])
        pt_, dr_ = {}, {}
        for pi, per in enumerate(PERIODS):
            h = hedge.events(H[ii, gi, pi], q)
            d = np.median(np.stack([x3c.x7_series(nat, v, wm, g, coast, per) for wm in wms]), axis=0) * delta
            w = x2.bootstrap_weights(x3.N_MONTHS, block, n_sim, np.random.default_rng(x9.seed(prefix, "x7_conditional_by_season", per, gi + 1)))
            months = pd.DatetimeIndex(x3.window_index(per)).month.to_numpy()
            pt_[per] = (x9.seasonal_conditional(h, d, months), int(h.sum()))
            dr_[per] = x9.seasonal_conditional(h, d, months, w)
        for per in PERIODS:
            pt, nh = pt_[per]
            dr = dr_[per]
            for si, sname in enumerate(x9.SEASONS):
                rec = {"level": "gcm", "scenario": per, "gcm": g, "season": sname, "n_h_total": nh}
                for stat in ("cond", "unc", "diff", "ratio", "p_h"):
                    lo, hi = ci(dr[stat][:, 0, si])
                    rec[stat], rec[f"{stat}_lo"], rec[f"{stat}_hi"] = float(pt[stat][0, 0, si]), lo, hi
                    if per != "baseline":
                        pb = pt_["baseline"][0][stat][0, 0, si]
                        dd = dr[stat][:, 0, si] - dr_["baseline"][stat][:, 0, si]
                        dlo, dhi = ci(dd)
                        rec[f"d_{stat}"], rec[f"d_{stat}_lo"], rec[f"d_{stat}_hi"] = float(pt[stat][0, 0, si] - pb), dlo, dhi
                    else:
                        rec[f"d_{stat}"] = rec[f"d_{stat}_lo"] = rec[f"d_{stat}_hi"] = np.nan
                crecs.append(rec)
        log(f"conditional {g} done")
    clong = pd.DataFrame(crecs)
    cagg = aggregate(clong, ["scenario", "season"])
    cagg["level"] = "median_of_5_gcms"
    ct = pd.concat([clong, cagg], ignore_index=True)
    ct["label"] = "clima mais mudança de forçamento (histsoc baseline, 2015soc future, 4 water models); H by the SPI-12; delta 100%, 25 km"
    ct.to_csv(tab / "x9_season_conditional.csv", index=False, lineterminator="\n", float_format="%.10g")
    pd.DataFrame(sanity).to_csv(tab / "x9_season_sanity.csv", index=False, lineterminator="\n", float_format="%.12g")
    ok = all(isfinite(float(x)) for x in pd.DataFrame(sanity)["value"])
    log(f"rows: profiles {len(prof)}, events {len(ev_t)}, conditional {len(ct)}, sanity {len(sanity)} (finite: {ok})")


if __name__ == "__main__":
    main()
