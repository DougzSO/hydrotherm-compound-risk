"""Fleet null for the stationary-variability test with the dependence between assets kept (D1, D4, D5; D167 to D170).

Question: is the observed capacity share with R_D >= 2 distinguishable from what stationary climate variability
produces in the SAME fleet? Each asset of the fleet gets a series simulated by a 12-month block bootstrap of its own
GCM series, and all assets use the same block time index, so the cross-asset dependence of the real fleet is kept
(the older nulls of w4_null.py, w4c_*.py and w4i draw each asset independently and stay as they are).

Protocol (fixed before the run, COMANDO B19): a GCM x SSP cell is distinguishable from the null when the observed
share exceeds the 97.5th percentile of the null. k of 15 cells (5 GCMs x 3 SSPs) is reported per set and, for the
median of the 5 GCMs, the result per SSP. "Exceeds stationary variability" holds only at the level where the test passes.

Design:
 - Fleets: operating hydro (Itaipu b, one site per plant) and water-dependent thermal (one site per 0.5-degree cell),
   SPEI-12 and SPI-12, R_D = F_D(future) / F_D(baseline) >= 2 with F_D = share of months <= -1.5.
 - Windows (D4): baseline 360 months (Jan/1985 to Dec/2014), future 349 months (Dec/2041 to Dec/2070); the null is
   simulated at 360 and 349 (the future series is the first 349 months of 30 resampled blocks).
 - Weights (D5): the observed share and the null share are both capacity weighted; sites without a defined R_D leave the
   denominator.
 - Median of 5 GCMs: each GCM is simulated independently (own seed) and the median is taken per simulation. Any GCM
   subset takes the median of its own members' simulations (D170), in both fleets.
 - N_SIM = params.yaml fleet_null_n_sim; seeds default_rng([null_seed, 300, role, fleet, hazard, block, variant, gcm, rep]).
Outputs (tables): w4_fleet_null_cells.csv, w4_fleet_null_median.csv, w4_fleet_null_k.csv (main);
w4_fleet_null_sensitivity.csv, w4_fleet_null_sens_k.csv, w4_fleet_null_assets_ci.csv (sensitivities, labelled);
w4_fleet_null_sanity.csv. Wall-clock times go to outputs/diagnostics/w4_fleet_null_runtime.csv (not a pipeline output).
Nothing is written if a sanity check fails (use --force to override).
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from craei.config import load_params, load_paths
from craei.exposure.heat_levels import with_itaipu_versions
from craei.hazards import drought_levels as dl

sys.path.insert(0, str(Path(__file__).parent))
from craei.nulls import fleet_null_core as nc  # noqa: E402

TH, RD = -1.5, 2.0
SCEN = ("ssp126", "ssp370", "ssp585")
GCMS = ["gfdl-esm4", "ipsl-cm6a-lr", "mpi-esm1-2-hr", "mri-esm2-0", "ukesm1-0-ll"]
KEEP3 = ["gfdl-esm4", "mpi-esm1-2-hr", "mri-esm2-0"]  # w6 3-GCM subset (drops ukesm1-0-ll and ipsl-cm6a-lr)
VAL = {"spei": "SPEI_12", "spi": "SPI_12"}
FLEETS = ("hydro", "thermal_water_dependent")
HAZ = ("spei", "spi")
N_BASE, N_FUT, BLOCK = 360, 349, 12
BASE_START = "1985-01-01"
BS = 400
FID = {"hydro": 0, "thermal_water_dependent": 1}
HID = {"spei": 0, "spi": 1}
ROLE = {"main": 1, "pooled_own": 2, "ar1": 3, "nsim": 5, "seeds": 6}
# k of 15 of the B2 audit (docs/audits/AUDIT_NULL_FINDINGS.md 1.1; 20,000 draws, windows 360/360, fleet before B18).
B2_K = {
    ("own", 12): {("hydro", "spei"): 8, ("hydro", "spi"): 3, ("thermal_water_dependent", "spei"): 7, ("thermal_water_dependent", "spi"): 2},
    ("own", 24): {("hydro", "spei"): 7, ("hydro", "spi"): 3, ("thermal_water_dependent", "spei"): 7, ("thermal_water_dependent", "spi"): 2},
    ("own", 36): {("hydro", "spei"): 8, ("hydro", "spi"): 3, ("thermal_water_dependent", "spei"): 7, ("thermal_water_dependent", "spi"): 2},
    ("pooled", 12): {("hydro", "spei"): 12, ("hydro", "spi"): 6, ("thermal_water_dependent", "spei"): 10, ("thermal_water_dependent", "spi"): 4},
    ("pooled", 24): {("hydro", "spei"): 12, ("hydro", "spi"): 6, ("thermal_water_dependent", "spei"): 9, ("thermal_water_dependent", "spi"): 4},
    ("pooled", 36): {("hydro", "spei"): 11, ("hydro", "spi"): 6, ("thermal_water_dependent", "spei"): 9, ("thermal_water_dependent", "spi"): 3},
    ("ar1", 0): {("hydro", "spei"): 6, ("hydro", "spi"): 1, ("thermal_water_dependent", "spei"): 5, ("thermal_water_dependent", "spi"): 0},
}
LOG: list[str] = []


def log(msg=""):
    print(msg, flush=True)
    LOG.append(str(msg))


# ----------------------------------------------------------------------------- fleets and observed shares
def load_fleets(proc):
    """{fleet: dict(subset, oper, ids, site)}: same selection as w4i_null_mw_ci.py (Itaipu b; thermal plants with a valid bucket)."""
    units = pd.read_parquet(proc / "plant_units.parquet")
    units = units[(units["country"] == nc.COUNTRY)
                  & units["tech_class"].isin(["hydro", "thermal_water_dependent"])].reset_index(drop=True)
    units["uid"] = units.index
    plants = pd.read_parquet(proc / "plants.parquet", columns=["plant_uid", "plant_name", "country", "capacity_mw"])
    uv = with_itaipu_versions(units, dl.find_plant(plants, nc.COUNTRY, "itaipu", 14000.0))
    valid_tw = set(pd.read_parquet(proc / "plant_hazards.parquet", columns=["plant_uid", "bucket"])
                   .loc[lambda x: x["bucket"] == "thermal_water_dependent", "plant_uid"])
    pc = pd.read_parquet(proc / "plant_cell.parquet", columns=["plant_uid", "cell_lat", "cell_lon"])
    pc["cell_id"] = pc["cell_lat"].astype(str) + "_" + pc["cell_lon"].astype(str)
    out = {}
    for fleet, spec in nc.GROUPS.items():
        subset = uv[uv["tech_class"] == spec["tech_class"]]
        subset = subset[subset["itaipu"] == ("b" if fleet == "hydro" else "na")]
        if fleet == "thermal_water_dependent":
            subset = subset[subset["plant_uid"].isin(valid_tw)]
        oper = subset[subset["fleet"] == "operating"]
        site = oper.groupby("plant_uid")["capacity_mw"].sum()
        if fleet == "thermal_water_dependent":
            cc = site.rename("cap").reset_index().merge(pc, on="plant_uid")
            assert cc.groupby("plant_uid").size().max() == 1, "plant in several cells"
            ids = set(pc[pc["plant_uid"].isin(subset["plant_uid"])]["cell_id"])
            site = cc.groupby("cell_id")["cap"].sum()
        else:
            ids = set(subset["plant_uid"])
        out[fleet] = dict(spec=spec, subset=subset, oper=oper, ids=ids, site=site)
    return out


def slot_arrays(proc, fleet, hz, fl):
    """pool (npool, 360), keys, sorted slot ids, own series (5, nslots, 360), capacity (nslots,)."""
    pool_arr, keys = nc.pool_arrays(proc, fleet, VAL[hz], fl[fleet]["ids"])
    slots = sorted({k[0] for k in keys})
    ix = {k: i for i, k in enumerate(keys)}
    own = np.empty((len(GCMS), len(slots), N_BASE))
    for gi, g in enumerate(GCMS):
        for si, s in enumerate(slots):
            own[gi, si] = pool_arr[ix[(s, g)]]
    cap = np.array([fl[fleet]["site"].get(s, 0.0) for s in slots], float)
    return pool_arr, slots, own, cap


def observed_disk(proc, fleet, hz, fl):
    """{scenario: per-GCM share (5,)} from plant_hazards (convention of w4b/w4c/w4i: 361-month baseline)."""
    fd = nc.load_fd(proc, fl[fleet]["subset"]["plant_uid"], nc.HAZARDS[hz], fl[fleet]["spec"]["buckets"])
    d = dl.unit_drought_frame(fl[fleet]["oper"], fd)
    res = {}
    for s in SCEN:
        cap, defined, ge = nc.plant_model_arrays(d, s)
        res[s] = nc.share_pct(np.ones(len(cap)), cap, defined, ge)
    return res


def window_counts(proc, fleet, hz, slots):
    """{(slot, gcm, key): (months <= TH, valid months)} with key 'b361' (disk), 'b360' (Jan/1985 on) and each SSP."""
    scale = "catchment" if fleet == "hydro" else "cell"
    sp = pd.read_parquet(proc / "spei.parquet", columns=["id", "model", "scenario", "period", "month", VAL[hz]],
                         filters=[("scale", "==", scale)])
    sp = sp[sp["id"].isin(set(slots))]
    cnt = {}
    for (i, m, sc, per), d in sp.groupby(["id", "model", "scenario", "period"], sort=False):
        v = d.sort_values("month")
        x = v[VAL[hz]].to_numpy(float)
        ok = ~np.isnan(x)
        if per == "baseline":
            cnt[(i, m, "b361")] = (int(((x <= TH) & ok).sum()), int(ok.sum()))
            k = ok & (v["month"] >= BASE_START).to_numpy()
            cnt[(i, m, "b360")] = (int(((x <= TH) & k).sum()), int(k.sum()))
        else:
            cnt[(i, m, sc)] = (int(((x <= TH) & ok).sum()), int(ok.sum()))
    return cnt


def observed_from_counts(cnt, slots, cap, base_key):
    """{scenario: per-GCM capacity-weighted share (5,)}; R_D defined when the baseline has at least one month <= TH."""
    res = {}
    for s in SCEN:
        sh = []
        for g in GCMS:
            num = den = 0.0
            for si, sid in enumerate(slots):
                cb, nb = cnt[(sid, g, base_key)]
                cf, nf = cnt[(sid, g, s)]
                if cb == 0:
                    continue
                den += cap[si]
                if (cf / nf) / (cb / nb) >= RD:
                    num += cap[si]
            sh.append(100.0 * num / den)
        res[s] = np.array(sh)
    return res


# ----------------------------------------------------------------------------- simulations
def to_cs(arr):
    """Cumulative count of months <= TH, shape (..., n+1) int16."""
    ind = (arr <= TH).astype(np.int16)
    z = np.zeros(ind.shape[:-1] + (1,), np.int16)
    return np.concatenate([z, np.cumsum(ind, axis=-1, dtype=np.int16)], axis=-1)


def lengths(n_months, block):
    full, rem = divmod(n_months, block)
    return np.array([block] * full + ([rem] if rem else []))


def share_pct(cb, cf, cap):
    """Capacity-weighted share (%) with R_D >= 2 among defined sites, per simulation (cb, cf: (nslots, n))."""
    dfn = cb > 0
    ge = dfn & (cf * N_BASE >= RD * cb * N_FUT)
    return 100.0 * (cap @ ge) / np.maximum(cap @ dfn, 1e-12)


def sim_block(cs_own, cs_pool, cap, block, n_sim, rng, pooled):
    lb, lf = lengths(N_BASE, block), lengths(N_FUT, block)
    out = np.empty(n_sim)
    ns = len(cap)
    for i0 in range(0, n_sim, BS):
        n = min(BS, n_sim - i0)
        sb = rng.integers(0, N_BASE - block + 1, size=(n, len(lb)))
        sf = rng.integers(0, N_BASE - block + 1, size=(n, len(lb)))
        if pooled:
            mb = rng.integers(0, cs_pool.shape[0], size=(ns, n))
            mf = rng.integers(0, cs_pool.shape[0], size=(ns, n))
            cb = (cs_pool[mb[:, :, None], sb[None] + lb] - cs_pool[mb[:, :, None], sb[None]]).sum(-1, dtype=np.int32)
            sfu = sf[:, :len(lf)]
            cf = (cs_pool[mf[:, :, None], sfu[None] + lf] - cs_pool[mf[:, :, None], sfu[None]]).sum(-1, dtype=np.int32)
        else:
            cb = (cs_own[:, sb + lb] - cs_own[:, sb]).sum(-1, dtype=np.int32)
            sfu = sf[:, :len(lf)]
            cf = (cs_own[:, sfu + lf] - cs_own[:, sfu]).sum(-1, dtype=np.int32)
        out[i0:i0 + n] = share_pct(cb, cf, cap)
    return out


def sim_ar1(x, cap, n_sim, rng):
    """AR(1) fleet null: phi and residuals from each own series, residual time index common to all sites."""
    mu = x.mean(1, keepdims=True)
    z = x - mu
    phi = (z[:, 1:] * z[:, :-1]).sum(1) / (z[:, :-1] ** 2).sum(1)
    e = z[:, 1:] - phi[:, None] * z[:, :-1]
    out = np.empty(n_sim)
    step = 500
    for i0 in range(0, n_sim, step):
        n = min(step, n_sim - i0)
        cnt = []
        for length in (N_BASE, N_FUT):
            tau0 = rng.integers(0, N_BASE, size=n)
            y = x[:, tau0] - mu
            c = (y + mu <= TH).astype(np.int16)
            taus = rng.integers(0, N_BASE - 1, size=(length - 1, n))
            for t in range(length - 1):
                y = phi[:, None] * y + e[:, taus[t]]
                c += (y + mu <= TH)
            cnt.append(c.astype(np.int32))
        out[i0:i0 + n] = share_pct(cnt[0], cnt[1], cap)
    return out, phi


# ----------------------------------------------------------------------------- statistics
def stats(null, obs):
    p25, p975 = np.percentile(null, [2.5, 97.5])
    return {"obs_pct": float(obs), "null_mean": float(null.mean()), "null_sd": float(null.std()),
            "null_p2.5": float(p25), "null_p97.5": float(p975), "p_one_sided": float((null >= obs).mean()),
            "distinguishable": bool(obs > p975), "excess_pp": float(obs - null.mean()),
            "variability_lo_pp": float(obs - p975), "variability_hi_pp": float(obs - p25)}


def cell_rows(sims, obs, meta):
    """Per GCM x SSP rows. sims: (5, n)."""
    rows = []
    for s in SCEN:
        for gi, g in enumerate(GCMS):
            rows.append({**meta, "scope": "cell", "gcm_set": "all5", "scenario": s, "gcm": g, **stats(sims[gi], obs[s][gi]), "n_sim": sims.shape[1]})
    return rows


def median_rows(sims, obs, meta, gcm_idx, label):
    """Median over the GCMs of gcm_idx, each simulated independently (D170): null = median per simulation."""
    med = np.median(sims[list(gcm_idx)], axis=0)
    return [{**meta, "scope": "median", "gcm_set": label, "scenario": s, "gcm": "median",
             **stats(med, float(np.median(obs[s][list(gcm_idx)]))), "n_sim": sims.shape[1]} for s in SCEN]


def run_variant(fleet, hz, arrays, obs, variant, block, n_sim, role, rep, seed_root):
    """Simulate the 5 GCMs independently; return sims (5, n_sim)."""
    pool_arr, slots, own, cap = arrays
    sims = np.empty((len(GCMS), n_sim))
    cs_own = np.stack([to_cs(own[g]) for g in range(len(GCMS))])
    cs_pool = to_cs(pool_arr)
    for g in range(len(GCMS)):
        rng = np.random.default_rng([seed_root, 300, role, FID[fleet], HID[hz], block, {"own": 0, "pooled": 1, "ar1": 2}[variant], g, rep])
        if variant == "ar1":
            sims[g], _ = sim_ar1(own[g], cap, n_sim, rng)
        else:
            sims[g] = sim_block(cs_own[g], cs_pool, cap, block, n_sim, rng, variant == "pooled")
    return sims


def k_summary(rows_cell, rows_med, keys):
    """k of 15 and the distinguishable count over the three SSP medians, per group of `keys`."""
    c = pd.DataFrame(rows_cell)
    m = pd.DataFrame(rows_med)
    kc = c.groupby(keys)["distinguishable"].agg(k_cells="sum", n_cells="size").reset_index()
    km = m[m["gcm_set"] == "all5"].groupby(keys)["distinguishable"].agg(k_median_ssp="sum", n_ssp="size").reset_index()
    return kc.merge(km, on=keys)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--quick", action="store_true", help="skip the slow sensitivities (development only)")
    a = ap.parse_args()
    t_all = time.time()
    prm = load_params()
    n_sim = int(prm["fleet_null_n_sim"]["value"])
    seed_root = int(prm["null_seed"]["value"])
    paths = load_paths()
    proc, tab = Path(paths["processed_dir"]), Path(paths["outputs_tables_dir"])
    diag = Path(paths["outputs_dir"]) / "diagnostics"
    fl = load_fleets(proc)
    disk = pd.read_csv(tab / "w4i_null_mw_ci.csv")
    log(f"fleet null: n_sim {n_sim}, seed root {seed_root}, windows {N_BASE}/{N_FUT}, block {BLOCK}; "
        + ", ".join(f"{f} {len(fl[f]['ids'])} sites {fl[f]['site'].sum() / 1000:.3f} GW" for f in FLEETS))

    cells, med, sens_c, sens_m, sanity, runtime, ci_rows = [], [], [], [], [], [], []
    for fleet in FLEETS:
        for hz in HAZ:
            t_set = time.time()
            arrays = slot_arrays(proc, fleet, hz, fl)
            _, slots, _, cap = arrays
            obs_disk = observed_disk(proc, fleet, hz, fl)
            cnt = window_counts(proc, fleet, hz, slots)
            obs361 = observed_from_counts(cnt, slots, cap, "b361")
            obs = observed_from_counts(cnt, slots, cap, "b360")
            row = disk[(disk.group == fleet) & (disk.hazard == hz)].set_index("scenario")
            for s in SCEN:
                sanity.append({"check": "observed (disk convention) reproduces w4i_null_mw_ci.csv obs_median_pct", "fleet": fleet, "hazard": hz,
                               "scenario": s, "value": float(np.median(obs_disk[s])), "reference": float(row.loc[s, "obs_median_pct"]),
                               "ok": bool(abs(np.median(obs_disk[s]) - row.loc[s, "obs_median_pct"]) < 1e-6)})
                sanity.append({"check": "loader from spei.parquet (361-month baseline) reproduces plant_hazards shares", "fleet": fleet, "hazard": hz,
                               "scenario": s, "value": float(np.abs(obs361[s] - obs_disk[s]).max()), "reference": 0.0,
                               "ok": bool(np.abs(obs361[s] - obs_disk[s]).max() < 1e-6)})
                sanity.append({"check": "unified windows (360/349) change of the observed median share, pp (information)", "fleet": fleet, "hazard": hz,
                               "scenario": s, "value": float(np.median(obs[s]) - np.median(obs_disk[s])), "reference": 0.0, "ok": True})
                r = row.loc[s]
                ci_rows.append({"fleet": fleet, "hazard": hz, "scenario": s, "label": "sensitivity: sampling of assets (w4i, independent assets, plant bootstrap)",
                                "obs_median_pct": float(r.obs_median_pct), "null_mw_pct": float(r.null_mw_pct), "excess_mw_median_pp": float(r.excess_mw_median_pp),
                                "ci95_lo_pp": float(r.ci95_lo_pp), "ci95_hi_pp": float(r.ci95_hi_pp)})

            def add(sims, variant, block, nn, rep, main=False):
                meta = {"fleet": fleet, "hazard": hz, "variant": variant, "block": block}
                c = cell_rows(sims, obs, meta)
                m = median_rows(sims, obs, meta, range(5), "all5") + median_rows(sims, obs, meta, [GCMS.index(g) for g in KEEP3], "keep3")
                if main:
                    cells.extend(c)
                    med.extend(m)
                else:
                    meta2 = {"n_sim_label": nn, "rep": rep}
                    sens_c.extend({**x, **meta2} for x in c)
                    sens_m.extend({**x, **meta2} for x in m)
                return c, m

            sims_main = run_variant(fleet, hz, arrays, obs, "own", BLOCK, n_sim, ROLE["main"], 0, seed_root)
            add(sims_main, "own", BLOCK, n_sim, 0, main=True)
            # leave-one-GCM-out: median of the remaining 4 GCMs, each simulated independently (same sims as the main run).
            for gi, g in enumerate(GCMS):
                keep = [i for i in range(5) if i != gi]
                meta = {"fleet": fleet, "hazard": hz, "variant": "own", "block": BLOCK, "n_sim_label": n_sim, "rep": 0}
                sens_m.extend(median_rows(sims_main, obs, meta, keep, f"loo_drop_{g}"))
            if not a.quick:
                for var, block in (("own", 24), ("own", 36), ("pooled", 12), ("pooled", 24), ("pooled", 36)):
                    sims = run_variant(fleet, hz, arrays, obs, var, block, n_sim, ROLE["pooled_own"], 0, seed_root)
                    add(sims, var, block, n_sim, 0)
                sims = run_variant(fleet, hz, arrays, obs, "ar1", 0, n_sim, ROLE["ar1"], 0, seed_root)
                add(sims, "ar1", 0, n_sim, 0)
                for nn in (2000, 10000):
                    sims = run_variant(fleet, hz, arrays, obs, "own", BLOCK, nn, ROLE["nsim"], 0, seed_root)
                    add(sims, "own", BLOCK, nn, 0)
                for rep in range(1, 21):
                    sims = run_variant(fleet, hz, arrays, obs, "own", BLOCK, n_sim, ROLE["seeds"], rep, seed_root)
                    add(sims, "own", BLOCK, n_sim, rep)
            runtime.append({"fleet": fleet, "hazard": hz, "seconds": round(time.time() - t_set, 1)})
            k_main = sum(x["distinguishable"] for x in cells[-15:])
            log(f"{fleet} {hz}: k {k_main}/15 (own, block 12), {runtime[-1]['seconds']:.0f} s")

    # ---- sanity: k against the B2 audit (at most 1 apart; Monte Carlo and the changed fleet and windows)
    sc = pd.DataFrame(sens_c)
    kmain = k_summary(cells, med, ["fleet", "hazard"])
    if not a.quick:
        ksens = k_summary(sens_c, [m for m in sens_m if str(m["gcm_set"]).startswith("all5")], ["fleet", "hazard", "variant", "block", "n_sim_label", "rep"])
        for (var, blk), ref in B2_K.items():
            for (fleet, hz), kb2 in ref.items():
                if var == "own" and blk == 12:
                    got = int(kmain[(kmain.fleet == fleet) & (kmain.hazard == hz)].k_cells.iloc[0])
                else:
                    q = ksens[(ksens.fleet == fleet) & (ksens.hazard == hz) & (ksens.variant == var) & (ksens.block == blk)
                              & (ksens.n_sim_label == n_sim) & (ksens.rep == 0)]
                    got = int(q.k_cells.iloc[0])
                sanity.append({"check": f"k of 15 vs B2 ({var}, block {blk}), |diff| <= 1", "fleet": fleet, "hazard": hz, "scenario": "all",
                               "value": got, "reference": kb2, "ok": bool(abs(got - kb2) <= 1)})
    san = pd.DataFrame(sanity)
    bad = san[~san["ok"]]
    log(f"sanity: {len(san) - len(bad)}/{len(san)} ok")
    for _, r in bad.iterrows():
        log(f"  FAIL {r['check']} {r['fleet']} {r['hazard']} {r['scenario']}: got {r['value']} ref {r['reference']}")
    tab.mkdir(parents=True, exist_ok=True)
    san.to_csv(tab / "w4_fleet_null_sanity.csv", index=False) if (len(bad) == 0 or a.force) else None
    if len(bad) and not a.force:
        log("CHECK FAILED: nothing written (the sanity table is printed above); use --force to write anyway")
        sys.exit(1)

    cdf, mdf = pd.DataFrame(cells), pd.DataFrame(med)
    cdf.to_csv(tab / "w4_fleet_null_cells.csv", index=False)
    mdf.to_csv(tab / "w4_fleet_null_median.csv", index=False)
    kmain.merge(mdf[mdf.gcm_set == "keep3"].groupby(["fleet", "hazard"])["distinguishable"].sum().rename("k_keep3_median_ssp").reset_index(),
                on=["fleet", "hazard"]).to_csv(tab / "w4_fleet_null_k.csv", index=False)
    if not a.quick:
        sdf = pd.concat([pd.DataFrame(sens_c), pd.DataFrame(sens_m)], ignore_index=True)
        sdf.insert(0, "label", "sensitivity")
        sdf.to_csv(tab / "w4_fleet_null_sensitivity.csv", index=False)
        ksens.to_csv(tab / "w4_fleet_null_sens_k.csv", index=False)
        pd.DataFrame(ci_rows).to_csv(tab / "w4_fleet_null_assets_ci.csv", index=False)
    diag.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(runtime + [{"fleet": "total", "hazard": "all", "seconds": round(time.time() - t_all, 1)}]).to_csv(
        diag / "w4_fleet_null_runtime.csv", index=False)
    log(f"written to {tab}; total {time.time() - t_all:.0f} s")


if __name__ == "__main__":
    main()
