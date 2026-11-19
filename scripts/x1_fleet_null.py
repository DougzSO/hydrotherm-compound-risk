"""X1: fleet null for SPEI-PM-12 and SRI-12 and the range of the four indicators (D177; X1_BUILD_REPORT, X_PROTOCOL).

The protocol is the one of `w4_fleet_null.py` (B19, D167 to D170), fixed before the run and not changed here: threshold
<= -1.5, R_D >= 2, operating hydro (Itaipu b, one site per plant) and water-dependent thermal (one site per cell), windows 360
(Jan/1985 to Dec/2014) and 349 (Dec/2041 to Dec/2070), capacity-weighted share, 12-month block bootstrap of each series with
one block time index for all sites, N_SIM = params.yaml fleet_null_n_sim (5,000), each GCM simulated independently and the
median of the 5 GCMs taken per simulation, a cell (GCM x SSP) distinguishable when the observed share exceeds the 97.5th
percentile of the null. The functions of `w4_fleet_null.py` are imported, never changed, and its tables are only read.

New indicators: SPEI-PM-12 (`x1_spei_pm.parquet`, 5 members = the GCMs) and SRI-12 (`x1_sri_*.parquet`, 20 members = 5 GCMs x
4 water models, D176 f). For the SRI each member is simulated independently; the GCM indicator is the median over the 4 water
models, taken on the observed shares and, per simulation, on the null shares; from there the median of the 5 GCMs is as for the
other indicators. The excess computed per member and its median over the water models are reported next to it, and the spread
between water models is reported separately (x1_fleet_null_wmodel.csv). SPEI-HS (SPEI-12) and SPI-12 are the rows of
w4_fleet_null_median.csv / _cells.csv / _k.csv, read unchanged. Seeds: default_rng([null_seed, 41, 1, fleet, indicator, gcm, water model, 0]).

Usage: python scripts/x1_fleet_null.py [--time-only] [--time-limit-s 7200]. Before the full grid one batch of draws is timed and
the total estimated; above the limit the script stops and reports (author decision). Outputs (tables): x1_fleet_null_cells.csv,
x1_fleet_null_median.csv, x1_fleet_null_k.csv, x1_fleet_null_members.csv, x1_fleet_null_wmodel.csv, x1_fleet_null_indicators.csv,
x1_range.csv, x1_fleet_null_sanity.csv. Nothing is written if a sanity check fails.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from craei.config import load_params, load_paths

sys.path.insert(0, str(Path(__file__).parent))
import w4_fleet_null as fn  # noqa: E402

GCMS, SCEN, FLEETS, TH, RD = fn.GCMS, fn.SCEN, fn.FLEETS, fn.TH, fn.RD
WMODELS = ["cwatm", "h08", "miroc-integ-land", "watergap2-2e"]
IND_ID = {"spei_pm": 2, "sri": 3}
LABEL = {"spei": "SPEI-HS", "spi": "SPI-12", "spei_pm": "SPEI-PM", "sri": "SRI-12"}
ORDER = ["SPEI-HS", "SPEI-PM", "SPI-12", "SRI-12"]
BATCH = 400
LOG = []


def log(msg=""):
    print(msg, flush=True)
    LOG.append(str(msg))


# ---- series of one member ---------------------------------------------------------------------------------
def member_arrays(df, col, slots, gcm, wmodel=None):
    """(own (nslots, 360), cb, cf {ssp: counts}, nf {ssp}) of one member from a long frame of one scale.

    Baseline window Jan/1985 to Dec/2014; the future window is the valid months of each SSP (Dec/2041 to Dec/2070).
    """
    sub = df[df["model"] == gcm]
    if wmodel is not None:
        sub = sub[sub["water_model"] == wmodel]
    sub = sub[sub["id"].isin(set(slots))]
    base = sub[(sub["period"] == "baseline") & (sub["month"] >= fn.BASE_START)]
    piv = base.pivot(index="id", columns="month", values=col).reindex(slots)
    if piv.shape != (len(slots), fn.N_BASE) or piv.isna().any().any():
        raise ValueError(f"{gcm}/{wmodel}: baseline window {piv.shape}, NaN {int(piv.isna().sum().sum())}")
    own = piv.to_numpy(float)
    cf, nf = {}, {}
    for s in SCEN:
        f = sub[(sub["scenario"] == s)].dropna(subset=[col])
        g = f.assign(le=(f[col] <= TH)).groupby("id")["le"].agg(["sum", "size"]).reindex(slots)
        if g.isna().any().any() or not (g["size"] == fn.N_FUT).all():
            raise ValueError(f"{gcm}/{wmodel}/{s}: future window is not {fn.N_FUT} valid months for every site")
        cf[s], nf[s] = g["sum"].to_numpy(float), g["size"].to_numpy(float)
    cb = (own <= TH).sum(1).astype(float)
    return own, cb, cf, nf


def observed_share(cb, cf, nf, cap):
    """Capacity-weighted share (%) with R_D >= 2 among defined sites (the convention of `observed_from_counts`)."""
    defined = cb > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        ge = defined & ((cf / nf) / (cb / fn.N_BASE) >= RD)
    return 100.0 * cap[ge].sum() / cap[defined].sum()


def simulate(own, cap, n_sim, seed_root, fid, ind, gi, wi):
    rng = np.random.default_rng([seed_root, 41, 1, fid, ind, gi, wi, 0])
    return fn.sim_block(fn.to_cs(own), None, cap, fn.BLOCK, n_sim, rng, False)


# ---- statistics ---------------------------------------------------------------------------------------------
def rows_for(label_meta, sims, obs):
    """Cell rows (GCM x SSP) and median rows (all 5, keep 3) for sims (5, n) and obs {ssp: (5,)}."""
    cells = fn.cell_rows(sims, obs, label_meta)
    med = (fn.median_rows(sims, obs, label_meta, range(5), "all5")
           + fn.median_rows(sims, obs, label_meta, [GCMS.index(g) for g in fn.KEEP3], "keep3"))
    return cells, med


def time_batch(fl, frames, seed_root, limit_s, n_sim):
    """Time one batch of BATCH draws per fleet (one member) and estimate the whole grid."""
    t_est = 0.0
    for fleet in FLEETS:
        _, slots, _, cap = fn.slot_arrays(Path(load_paths()["processed_dir"]), fleet, "spei", fl)
        own, *_ = member_arrays(frames[fleet]["spei_pm"], "SPEI_PM_12", slots, GCMS[0])
        t0 = time.perf_counter()
        simulate(own, cap, BATCH, seed_root, fn.FID[fleet], 2, 0, 0)
        dt = time.perf_counter() - t0
        members = len(GCMS) * (1 + len(WMODELS))
        est = dt * (n_sim / BATCH) * members
        log(f"timing {fleet}: {BATCH} draws {dt:.2f} s -> {n_sim} draws {dt * n_sim / BATCH:.1f} s per member, "
            f"{members} members {est:.0f} s")
        t_est += est
    log(f"estimated simulation time, both fleets: {t_est:.0f} s ({t_est / 3600:.2f} h), limit {limit_s} s")
    return t_est


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-only", action="store_true")
    ap.add_argument("--time-limit-s", type=float, default=7200.0)
    a = ap.parse_args()
    t_all = time.time()
    prm = load_params()
    n_sim, seed_root = int(prm["fleet_null_n_sim"]["value"]), int(prm["null_seed"]["value"])
    paths = load_paths()
    proc, tab, x_dir = Path(paths["processed_dir"]), Path(paths["outputs_tables_dir"]), Path(paths["x_dir"])
    fl = fn.load_fleets(proc)

    pm_all = pd.read_parquet(x_dir / "x1_spei_pm.parquet", columns=["id", "model", "scenario", "period", "month", "SPEI_PM_12", "scale"])
    sri_all = pd.concat([pd.read_parquet(f, columns=["id", "model", "water_model", "scenario", "period", "month", "SRI_12", "scale"])
                         for f in sorted(x_dir.glob("x1_sri_*.parquet"))], ignore_index=True)
    scale_of = {"hydro": "catchment", "thermal_water_dependent": "cell"}
    frames = {f: {"spei_pm": pm_all[pm_all["scale"] == scale_of[f]], "sri": sri_all[sri_all["scale"] == scale_of[f]]} for f in FLEETS}
    del pm_all, sri_all
    est = time_batch(fl, frames, seed_root, a.time_limit_s, n_sim)
    if a.time_only:
        return
    if est > a.time_limit_s:
        log(f"STOP: the estimate {est:.0f} s exceeds the limit {a.time_limit_s:.0f} s; decision of the author")
        sys.exit(2)

    old_med = pd.read_csv(tab / "w4_fleet_null_median.csv")
    old_cells = pd.read_csv(tab / "w4_fleet_null_cells.csv")
    old_k = pd.read_csv(tab / "w4_fleet_null_k.csv")
    cells, med, members, wmodel_rows, sanity = [], [], [], [], []
    for fleet in FLEETS:
        _, slots, own12, cap = fn.slot_arrays(proc, fleet, "spei", fl)
        fid = fn.FID[fleet]
        # sanity: the loader below applied to the stored SPEI-12 reproduces the observed shares of the existing fleet null.
        sp = pd.read_parquet(proc / "spei.parquet", columns=["id", "model", "scenario", "period", "month", "SPEI_12"],
                             filters=[("scale", "==", scale_of[fleet])])
        obs_hs = {s: np.empty(5) for s in SCEN}
        for gi, g in enumerate(GCMS):
            _, cb, cf, nf = member_arrays(sp, "SPEI_12", slots, g)
            for s in SCEN:
                obs_hs[s][gi] = observed_share(cb, cf[s], nf[s], cap)
        ref = old_med[(old_med.fleet == fleet) & (old_med.hazard == "spei") & (old_med.gcm_set == "all5")].set_index("scenario")
        for s in SCEN:
            sanity.append({"check": "loader reproduces the observed median share of the existing fleet null (SPEI-12)", "fleet": fleet,
                           "indicator": "SPEI-HS", "scenario": s, "value": float(np.median(obs_hs[s])),
                           "reference": float(ref.loc[s, "obs_pct"]),
                           "ok": bool(abs(np.median(obs_hs[s]) - ref.loc[s, "obs_pct"]) < 1e-9)})
        del sp

        # ---- SPEI-PM: 5 members
        t0 = time.time()
        sims, obs = np.empty((5, n_sim)), {s: np.empty(5) for s in SCEN}
        for gi, g in enumerate(GCMS):
            own, cb, cf, nf = member_arrays(frames[fleet]["spei_pm"], "SPEI_PM_12", slots, g)
            sims[gi] = simulate(own, cap, n_sim, seed_root, fid, IND_ID["spei_pm"], gi, 0)
            for s in SCEN:
                obs[s][gi] = observed_share(cb, cf[s], nf[s], cap)
        c, m = rows_for({"fleet": fleet, "hazard": "spei_pm", "variant": "own", "block": fn.BLOCK}, sims, obs)
        cells += c
        med += m
        log(f"{fleet} SPEI-PM: k {sum(x['distinguishable'] for x in c)}/15, {time.time() - t0:.0f} s")

        # ---- SRI-12: 20 members
        t0 = time.time()
        msims = np.empty((5, len(WMODELS), n_sim))
        mobs = {s: np.empty((5, len(WMODELS))) for s in SCEN}
        for gi, g in enumerate(GCMS):
            for wi, w in enumerate(WMODELS):
                own, cb, cf, nf = member_arrays(frames[fleet]["sri"], "SRI_12", slots, g, w)
                msims[gi, wi] = simulate(own, cap, n_sim, seed_root, fid, IND_ID["sri"], gi, wi)
                for s in SCEN:
                    mobs[s][gi, wi] = observed_share(cb, cf[s], nf[s], cap)
        gsims = np.median(msims, axis=1)  # GCM indicator in each simulation: median over the 4 water models
        gobs = {s: np.median(mobs[s], axis=1) for s in SCEN}
        meta = {"fleet": fleet, "hazard": "sri", "variant": "own", "block": fn.BLOCK}
        c, m = rows_for(meta, gsims, gobs)
        # literal per-member excess: obs - mean of its own null, median over the 4 water models, then over the 5 GCMs
        mex = {s: mobs[s] - msims.mean(axis=2) for s in SCEN}
        for r in c:
            r["excess_member_median_pp"] = float(np.median(mex[r["scenario"]][GCMS.index(r["gcm"])]))
        for r in m:
            idx = range(5) if r["gcm_set"] == "all5" else [GCMS.index(g) for g in fn.KEEP3]
            r["excess_member_median_pp"] = float(np.median([np.median(mex[r["scenario"]][i]) for i in idx]))
        cells += c
        med += m
        for gi, g in enumerate(GCMS):
            for wi, w in enumerate(WMODELS):
                for s in SCEN:
                    members.append({"fleet": fleet, "gcm": g, "water_model": w, "scenario": s, **fn.stats(msims[gi, wi], mobs[s][gi, wi])})
        for wi, w in enumerate(WMODELS):  # one water model, median of the 5 GCMs (the spread between water models)
            wsim = np.median(msims[:, wi, :], axis=0)
            for s in SCEN:
                wmodel_rows.append({"fleet": fleet, "water_model": w, "scenario": s, **fn.stats(wsim, float(np.median(mobs[s][:, wi])))})
        log(f"{fleet} SRI-12: k {sum(x['distinguishable'] for x in c)}/15, {time.time() - t0:.0f} s")
        del msims, gsims

    cdf, mdf = pd.DataFrame(cells), pd.DataFrame(med)
    san = pd.DataFrame(sanity)
    for (fleet, hz), g in cdf.groupby(["fleet", "hazard"]):
        san = pd.concat([san, pd.DataFrame([{"check": "cells per set (5 GCMs x 3 SSPs) and n_sim", "fleet": fleet, "indicator": LABEL[hz],
                                             "scenario": "all", "value": f"{len(g)}/{int(g['n_sim'].min())}", "reference": f"15/{n_sim}",
                                             "ok": bool(len(g) == 15 and (g['n_sim'] == n_sim).all())}])], ignore_index=True)
    bad = san[~san["ok"]]
    log(f"sanity: {len(san) - len(bad)}/{len(san)} ok")
    if len(bad):
        log(bad.to_string())
        log("CHECK FAILED: nothing written")
        sys.exit(1)

    # ---- k, indicator table (4 indicators, existing ones read unchanged) and the range
    kc = cdf.groupby(["fleet", "hazard"])["distinguishable"].agg(k_cells="sum", n_cells="size").reset_index()
    km = mdf[mdf.gcm_set == "all5"].groupby(["fleet", "hazard"])["distinguishable"].agg(k_median_ssp="sum", n_ssp="size").reset_index()
    kk = mdf[mdf.gcm_set == "keep3"].groupby(["fleet", "hazard"])["distinguishable"].sum().rename("k_keep3_median_ssp").reset_index()
    knew = kc.merge(km, on=["fleet", "hazard"]).merge(kk, on=["fleet", "hazard"])
    kall = pd.concat([old_k[["fleet", "hazard", "k_cells", "n_cells", "k_median_ssp", "n_ssp", "k_keep3_median_ssp"]], knew], ignore_index=True)
    kall = kall.assign(indicator=kall["hazard"].map(LABEL)).set_index(["fleet", "indicator"])
    ind_rows = []
    for source, frame in (("w4_fleet_null_median.csv", old_med), ("x1_fleet_null_median.csv", mdf)):
        d = frame[(frame.scope == "median") & (frame.gcm_set == "all5")]
        for r in d.to_dict("records"):
            lab = LABEL[r["hazard"]]
            ind_rows.append({"fleet": r["fleet"], "scenario": r["scenario"], "indicator": lab, "source": source, "obs_pct": r["obs_pct"],
                             "null_mean": r["null_mean"], "null_p2.5": r["null_p2.5"], "null_p97.5": r["null_p97.5"],
                             "excess_pp": r["excess_pp"], "variability_lo_pp": r["variability_lo_pp"],
                             "variability_hi_pp": r["variability_hi_pp"], "distinguishable": bool(r["distinguishable"]),
                             "k_cells": int(kall.loc[(r["fleet"], lab), "k_cells"]),
                             "k_median_ssp": int(kall.loc[(r["fleet"], lab), "k_median_ssp"]), "n_sim": r["n_sim"]})
    ind = pd.DataFrame(ind_rows)
    ind["indicator"] = pd.Categorical(ind["indicator"], ORDER)
    ind = ind.sort_values(["fleet", "scenario", "indicator"]).reset_index(drop=True)
    rng_rows = []
    for (fleet, s), g in ind.groupby(["fleet", "scenario"], observed=True):
        lo, hi = g.loc[g["excess_pp"].idxmin()], g.loc[g["excess_pp"].idxmax()]
        wide = {f"excess_{r.indicator}_pp": r.excess_pp for r in g.itertuples()}
        rng_rows.append({"fleet": fleet, "scenario": s, "min_excess_pp": lo["excess_pp"], "min_indicator": str(lo["indicator"]),
                         "max_excess_pp": hi["excess_pp"], "max_indicator": str(hi["indicator"]),
                         "min_obs_pct": g["obs_pct"].min(), "max_obs_pct": g["obs_pct"].max(),
                         "n_indicators_distinguishable": int(g["distinguishable"].sum()), "n_indicators": len(g), **wide})
    tab.mkdir(parents=True, exist_ok=True)
    cdf.to_csv(tab / "x1_fleet_null_cells.csv", index=False)
    mdf.to_csv(tab / "x1_fleet_null_median.csv", index=False)
    knew.to_csv(tab / "x1_fleet_null_k.csv", index=False)
    pd.DataFrame(members).to_csv(tab / "x1_fleet_null_members.csv", index=False)
    wm = pd.DataFrame(wmodel_rows)
    wm.to_csv(tab / "x1_fleet_null_wmodel.csv", index=False)
    ind.to_csv(tab / "x1_fleet_null_indicators.csv", index=False)
    pd.DataFrame(rng_rows).to_csv(tab / "x1_range.csv", index=False)
    san.to_csv(tab / "x1_fleet_null_sanity.csv", index=False)
    log(f"written to {tab}; total {time.time() - t_all:.0f} s")


if __name__ == "__main__":
    main()
