"""X1B: fleet null and excess of the SRI-12 under the restricted primary and the consistent forcing (D189 H7, D191).

For each variant (restricted: the published SRI-12 of the 3 water models; consistent: x1b_sri_consistent_<water model>.parquet,
produced by `x1_sri.py --soc-variant consistent`) the fleet null of `x1_fleet_null.py` is recomputed with the same protocol
(`w4_fleet_null.py` functions imported, never changed): 5,000 draws, 12-month blocks, windows 360 and 349 of D173, GCM
indicator = median over the 3 water models, median of the 5 GCMs. Seeds [null_seed, 41, marker, fleet, 3, gcm, water model, 0]
with marker 1 (restricted, the x1null one) and 2 (consistent). Refuses to run unless the digest of docs/extension/X1B_PRERUN.txt
matches params.yaml (G5). Writes tables x1b_excess, x1b_by_model, x1b_contrast and x1b_sanity; no published X1 table is read for
writing, only for reference. Cache D174: tmp_dir/x1b_cache, one .npz per variant, fleet, GCM and water model.
"""

import hashlib
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from craei import storage
from craei.config import load_params, load_paths
from craei.hazards import x1, x1b

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x1_fleet_null as xn  # noqa: E402

fn = xn.fn
REPO = Path(__file__).resolve().parents[1]
GCMS, SCEN, FLEETS = fn.GCMS, fn.SCEN, fn.FLEETS
WM4 = x1b.WATER_MODELS
IND_SRI = 3
CACHE_VERSION = 1
FLOAT = "%.10g"


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def check_prerun(params):
    txt = (REPO / "docs" / "extension" / "X1B_PRERUN.txt").read_text(encoding="utf-8")
    rec = re.search(r"\n([0-9a-f]{64})\n", txt)
    if rec is None or rec.group(1) != x1b.prerun_digest(params):
        raise SystemExit("X1B_PRERUN.txt digest differs from the x1b_* settings in params.yaml: stop (G5)")
    log(f"G5 digest {rec.group(1)[:16]}... equals the recomputed one")


def simulate_cached(cache_dir, variant, fleet, gcm, wm, own, cap, slots, n_sim, seed):
    inputs = [hashlib.sha256(np.ascontiguousarray(own).tobytes()).hexdigest(), hashlib.sha256(np.ascontiguousarray(cap).tobytes()).hexdigest()]
    sig = x1.signature([str(s) for s in slots], inputs, {"n_sim": n_sim, "seed": seed, "version": CACHE_VERSION, "block": fn.BLOCK}, n_rows=len(slots))
    f = cache_dir / f"x1b_{variant}_{fleet}_{gcm}_{wm}.npz"
    if f.exists():
        z = np.load(f)
        if not x1.cache_mismatch(z, sig):
            return z["sims"]
    rng = np.random.default_rng(seed)
    sims = fn.sim_block(fn.to_cs(own), None, cap, fn.BLOCK, n_sim, rng, False)
    storage.assert_heavy_path(f)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, sims=sims, **sig)
    return sims


def run_variant(variant, frames, models, fl, proc, n_sim, seed_root, cache_dir):
    """cells (GCM x SSP), medians, members and water-model rows of one variant, per fleet."""
    cells, med, members, wrows = [], [], [], []
    for fleet in FLEETS:
        _, slots, _, cap = fn.slot_arrays(proc, fleet, "spei", fl)
        fid = fn.FID[fleet]
        msims = np.empty((5, len(models), n_sim))
        mobs = {s: np.empty((5, len(models))) for s in SCEN}
        t0 = time.time()
        for gi, g in enumerate(GCMS):
            for wi, w in enumerate(models):
                own, cb, cf, nf = xn.member_arrays(frames[fleet], "SRI_12", slots, g, w)
                seed = x1b.null_seed(seed_root, variant, fid, IND_SRI, gi, WM4.index(w))
                msims[gi, wi] = simulate_cached(cache_dir, variant, fleet, g, w, own, cap, slots, n_sim, seed)
                for s in SCEN:
                    mobs[s][gi, wi] = xn.observed_share(cb, cf[s], nf[s], cap)
        gsims = np.median(msims, axis=1)
        gobs = {s: np.median(mobs[s], axis=1) for s in SCEN}
        meta = {"fleet": fleet, "hazard": "sri", "variant": variant, "block": fn.BLOCK}
        c, m = xn.rows_for(meta, gsims, gobs)
        mex = {s: mobs[s] - msims.mean(axis=2) for s in SCEN}
        for r in c:
            r["excess_member_median_pp"] = float(np.median(mex[r["scenario"]][GCMS.index(r["gcm"])]))
        for r in m:
            idx = range(5) if r["gcm_set"] == "all5" else [GCMS.index(g) for g in fn.KEEP3]
            r["excess_member_median_pp"] = float(np.median([np.median(mex[r["scenario"]][i]) for i in idx]))
        cells += c
        med += m
        for gi, g in enumerate(GCMS):
            for wi, w in enumerate(models):
                for s in SCEN:
                    members.append({"variant": variant, "fleet": fleet, "gcm": g, "water_model": w, "scenario": s, **fn.stats(msims[gi, wi], mobs[s][gi, wi])})
        for wi, w in enumerate(models):
            wsim = np.median(msims[:, wi, :], axis=0)
            for s in SCEN:
                wrows.append({"variant": variant, "fleet": fleet, "water_model": w, "scenario": s, **fn.stats(wsim, float(np.median(mobs[s][:, wi])))})
        log(f"{variant} {fleet}: {sum(x['distinguishable'] for x in c)}/15 cells, {time.time() - t0:.0f} s")
    return pd.DataFrame(cells), pd.DataFrame(med), pd.DataFrame(members), pd.DataFrame(wrows)


def long_frames(x_dir, prefix, models, scale_of):
    sri = pd.concat([pd.read_parquet(x_dir / f"{prefix}_{w}.parquet", columns=["id", "model", "water_model", "scenario", "period", "month", "SRI_12", "scale"])
                     for w in models], ignore_index=True)
    return {f: sri[sri["scale"] == scale_of[f]] for f in FLEETS}


def main():
    t_all = time.time()
    paths, params = load_paths(), load_params()
    check_prerun(params)
    n_sim, seed_root = int(params["fleet_null_n_sim"]["value"]), int(params["null_seed"]["value"])
    if int(params["x1b_null"]["value"]["n_sim"]) != n_sim:
        raise SystemExit("x1b n_sim differs from fleet_null_n_sim")
    proc, tab, x_dir, tmp = Path(paths["processed_dir"]), Path(paths["outputs_tables_dir"]), Path(paths["x_dir"]), Path(paths["tmp_dir"])
    models = list(params["x1b_models"]["value"])
    fl = fn.load_fleets(proc)
    scale_of = {"hydro": "catchment", "thermal_water_dependent": "cell"}
    cache_dir = tmp / "x1b_cache"
    out = {}
    for variant, prefix in (("restricted", "x1_sri"), ("consistent", "x1b_sri_consistent")):
        frames = long_frames(x_dir, prefix, models, scale_of)
        out[variant] = run_variant(variant, frames, models, fl, proc, n_sim, seed_root, cache_dir)
        del frames

    def w(df, name):
        df.to_csv(tab / name, index=False, lineterminator="\n", float_format=FLOAT)

    pub = pd.read_csv(tab / "x1_fleet_null_indicators.csv")
    pub_members = pd.read_csv(tab / "x1_fleet_null_members.csv")
    # ---- x1b_excess ---------------------------------------------------------------------------------------------
    ex_rows = []
    for variant, (cdf, mdf, _, _) in out.items():
        m = mdf[(mdf["scope"] == "median") & (mdf["gcm_set"] == "all5")]
        for r in m.itertuples():
            ps = pub[(pub["fleet"] == r.fleet) & (pub["scenario"] == r.scenario) & (pub["indicator"] == "SRI-12")].iloc[0]
            ex_rows.append({"variant": variant, "level": "median_of_5_gcms", "fleet": r.fleet, "scenario": r.scenario, "gcm": "median", "obs_pct": r.obs_pct,
                            "null_mean": r.null_mean, "null_p2.5": np.nan, "null_p97.5": np.nan,
                            "excess_pp": r.excess_pp, "excess_member_median_pp": r.excess_member_median_pp, "distinguishable": bool(r.distinguishable),
                            "published_4_models_excess_pp": float(ps["excess_pp"]), "n_sim": int(r.n_sim)})
        for r in cdf.itertuples():
            ex_rows.append({"variant": variant, "level": "gcm", "fleet": r.fleet, "scenario": r.scenario, "gcm": r.gcm, "obs_pct": r.obs_pct, "null_mean": r.null_mean,
                            "null_p2.5": np.nan, "null_p97.5": np.nan, "excess_pp": r.excess_pp, "excess_member_median_pp": r.excess_member_median_pp,
                            "distinguishable": bool(r.distinguishable), "published_4_models_excess_pp": np.nan, "n_sim": int(r.n_sim)})
    ex = pd.DataFrame(ex_rows)
    # the percentile columns come straight from the frames (itertuples renames a dotted column)
    for variant, (cdf, mdf, _, _) in out.items():
        m = mdf[(mdf["scope"] == "median") & (mdf["gcm_set"] == "all5")].set_index(["fleet", "scenario"])
        c = cdf.set_index(["fleet", "scenario", "gcm"])
        for i in ex.index[ex["variant"] == variant]:
            row = ex.loc[i]
            src = m.loc[(row["fleet"], row["scenario"])] if row["level"] == "median_of_5_gcms" else c.loc[(row["fleet"], row["scenario"], row["gcm"])]
            ex.loc[i, "null_p2.5"], ex.loc[i, "null_p97.5"] = src["null_p2.5"], src["null_p97.5"]
    # range across GCMs of the per-GCM excess
    rg = ex[ex["level"] == "gcm"].groupby(["variant", "fleet", "scenario"])["excess_pp"].agg(gcm_min_pp="min", gcm_max_pp="max").reset_index()
    ex = ex.merge(rg, on=["variant", "fleet", "scenario"], how="left")
    ex.loc[ex["level"] == "gcm", ["gcm_min_pp", "gcm_max_pp"]] = np.nan
    w(ex, "x1b_excess.csv")

    # ---- x1b_by_model ---------------------------------------------------------------------------------------------
    bm = pd.concat([pd.concat([out[v][3].assign(level="water_model_median_of_5_gcms"), out[v][2].assign(level="member")], ignore_index=True) for v in out], ignore_index=True)
    w(bm, "x1b_by_model.csv")

    # ---- x1b_contrast -----------------------------------------------------------------------------------------------
    con = []
    ind = pub[pub["indicator"].isin(["SPEI-HS", "SPEI-PM", "SPI-12", "SRI-12"])]
    for fleet in FLEETS:
        for s in SCEN:
            er = ex[(ex["variant"] == "restricted") & (ex["level"] == "median_of_5_gcms") & (ex["fleet"] == fleet) & (ex["scenario"] == s)].iloc[0]
            ec = ex[(ex["variant"] == "consistent") & (ex["level"] == "median_of_5_gcms") & (ex["fleet"] == fleet) & (ex["scenario"] == s)].iloc[0]
            gr = ex[(ex["variant"] == "restricted") & (ex["level"] == "gcm") & (ex["fleet"] == fleet) & (ex["scenario"] == s)].set_index("gcm")["excess_pp"]
            gc = ex[(ex["variant"] == "consistent") & (ex["level"] == "gcm") & (ex["fleet"] == fleet) & (ex["scenario"] == s)].set_index("gcm")["excess_pp"]
            dg = (gc - gr)
            row = {"fleet": fleet, "scenario": s, "excess_restricted_pp": er["excess_pp"], "excess_consistent_pp": ec["excess_pp"], "difference_consistent_minus_restricted_pp": ec["excess_pp"] - er["excess_pp"],
                   "difference_gcm_min_pp": float(dg.min()), "difference_gcm_max_pp": float(dg.max()), "published_4_models_excess_pp": er["published_4_models_excess_pp"]}
            for wm in models:
                a = bm[(bm["level"] == "water_model_median_of_5_gcms") & (bm["fleet"] == fleet) & (bm["scenario"] == s) & (bm["water_model"] == wm)].set_index("variant")["excess_pp"]
                row[f"excess_restricted_{wm}_pp"], row[f"excess_consistent_{wm}_pp"] = float(a["restricted"]), float(a["consistent"])
                row[f"difference_{wm}_pp"] = float(a["consistent"] - a["restricted"])
            others = ind[(ind["fleet"] == fleet) & (ind["scenario"] == s) & (ind["indicator"] != "SRI-12")].set_index("indicator")["excess_pp"]
            for lab, val in (("published", row["published_4_models_excess_pp"]), ("restricted", er["excess_pp"]), ("consistent", ec["excess_pp"])):
                allv = pd.concat([others, pd.Series({"SRI-12": val})]).sort_values()
                row[f"sri_is_lowest_{lab}"] = bool(allv.index[0] == "SRI-12")
                row[f"order_{lab}"] = " < ".join(allv.index)
            row["excess_other_indicators_min_pp"], row["excess_other_indicators_min_name"] = float(others.min()), str(others.idxmin())
            con.append(row)
    w(pd.DataFrame(con), "x1b_contrast.csv")

    # ---- sanity: the restricted members reproduce the published members (same series, same seed) ----------------
    mr = out["restricted"][2].merge(pub_members, on=["fleet", "gcm", "water_model", "scenario"], suffixes=("", "_pub"))
    san = [{"check": "restricted members equal the published x1null members (rows)", "value": len(mr), "reference": len(out["restricted"][2]), "ok": bool(len(mr) == len(out["restricted"][2]))},
           {"check": "restricted members: max abs difference of null_mean and obs_pct against the published members", "value": float(max((mr["null_mean"] - mr["null_mean_pub"]).abs().max(), (mr["obs_pct"] - mr["obs_pct_pub"]).abs().max())),
            "reference": 1e-9, "ok": bool(max((mr["null_mean"] - mr["null_mean_pub"]).abs().max(), (mr["obs_pct"] - mr["obs_pct_pub"]).abs().max()) <= 1e-9)}]
    for v, (cdf, mdf, mem, wr) in out.items():
        san.append({"check": f"{v}: 15 cells per fleet and 5,000 draws", "value": f"{len(cdf)}/{int(cdf['n_sim'].min())}", "reference": f"30/{n_sim}", "ok": bool(len(cdf) == 30 and (cdf['n_sim'] == n_sim).all())})
    sd = pd.DataFrame(san)
    w(sd, "x1b_sanity.csv")
    bad = sd[~sd["ok"]]
    if len(bad):
        log("SANITY FAILED:\n" + bad.to_string())
        return 1
    log(f"done in {time.time() - t_all:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
