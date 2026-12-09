"""Review blocks D1 to D3 (command 72, D228): the fleet null for R_D with thresholds 1.5/2/3, absolute change in pp, blocks 12/24/36, a
season-preserving bootstrap and the sites without a baseline drought month.

Protocol of scripts/w4_fleet_null.py (fleets, windows 360/349, capacity weights, GCMs simulated independently, a cell distinguishable when the
observed value exceeds the 97.5th percentile of the null, median of the 5 GCMs per simulation); its functions are imported, never changed.
New metrics per draw (craei.review.nullgrid): share of capacity with R_D >= 1.5, 2, 3; the same at 2 counting 'emergence' (no baseline drought
month, some future month) as exceeding; mean change of the drought frequency in pp and the share of capacity with F_f > F_b. Variants: own
(block 12/24/36, the w4 sampling) and own_seasonal (every resampled block starts in the calendar month of its target). Gates: the own block-12
threshold-2 draws equal the main run of w4_fleet_null.py draw by draw, and the observed shares equal w4_fleet_null_cells.csv.
Writes d1_d2_null.csv (draws summarised) and d3_f0_sites.csv.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w4_fleet_null as fn  # noqa: E402

from craei.config import load_params, load_paths  # noqa: E402
from craei.review import nullgrid as ng  # noqa: E402
from craei.review.tables import write_review_table  # noqa: E402

ROLE = 7
VCODE = {"own": 0, "own_seasonal": 3}


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def site_counts(cnt, slots, gcm, key):
    cb = np.array([cnt[(s, gcm, "b360")][0] for s in slots])
    cf = np.array([cnt[(s, gcm, key)][0] for s in slots])
    nb = np.array([cnt[(s, gcm, "b360")][1] for s in slots])
    nf = np.array([cnt[(s, gcm, key)][1] for s in slots])
    return cb, cf, nb, nf


def simulate(cs_own, cap, block, n_sim, rng, seasonal, cfg):
    """Draws (dict metric -> (n_sim,)) of one GCM; same sampling and RNG order as fn.sim_block (own) when not seasonal."""
    lb, lf = fn.lengths(fn.N_BASE, block), fn.lengths(fn.N_FUT, block)
    acc = {m: np.empty(n_sim) for m in ng.METRICS}
    for i0 in range(0, n_sim, fn.BS):
        n = min(fn.BS, n_sim - i0)
        if seasonal:
            sb = ng.season_starts(rng, n, len(lb), block, fn.N_BASE, cfg["baseline_start_calendar_month_index"])
            sf = ng.season_starts(rng, n, len(lb), block, fn.N_BASE, cfg["future_start_calendar_month_index"])
        else:
            sb = rng.integers(0, fn.N_BASE - block + 1, size=(n, len(lb)))
            sf = rng.integers(0, fn.N_BASE - block + 1, size=(n, len(lb)))
        cb = (cs_own[:, sb + lb] - cs_own[:, sb]).sum(-1, dtype=np.int32)
        sfu = sf[:, :len(lf)]
        cf = (cs_own[:, sfu + lf] - cs_own[:, sfu]).sum(-1, dtype=np.int32)
        m = ng.metrics_of_counts(cb, cf, cap, fn.N_BASE, fn.N_FUT, tuple(cfg["thresholds_rd"]))
        for k in ng.METRICS:
            acc[k][i0:i0 + n] = m[k]
    return acc


def main():
    t0 = time.time()
    paths, prm = load_paths(), load_params()
    cfg = prm["review_d1_d3_null"]["value"]
    n_sim, seed_root = int(prm["fleet_null_n_sim"]["value"]), int(prm["null_seed"]["value"])
    proc, tab = Path(paths["processed_dir"]), Path(paths["outputs_tables_dir"])
    fl = fn.load_fleets(proc)
    ref_cells = pd.read_csv(tab / "w4_fleet_null_cells.csv")
    rows, f0rows = [], []
    gate_obs = gate_draw = 0.0
    for fleet in fn.FLEETS:
        for hz in fn.HAZ:
            t_set = time.time()
            pool_arr, slots, own, cap = fn.slot_arrays(proc, fleet, hz, fl)
            cnt = fn.window_counts(proc, fleet, hz, slots)
            obs = {m: {s: np.array([ng.metrics_of_counts(*(lambda c: (c[0][:, None], c[1][:, None]))(site_counts(cnt, slots, g, s)), cap, fn.N_BASE, fn.N_FUT,
                                                         tuple(cfg["thresholds_rd"]))[m][0] for g in fn.GCMS]) for s in fn.SCEN} for m in ng.METRICS}
            # gate: observed R_D >= 2 equals the published cells
            r = ref_cells[(ref_cells["fleet"] == fleet) & (ref_cells["hazard"] == hz) & (ref_cells["variant"] == "own") & (ref_cells["block"] == 12)
                          & (ref_cells["scope"] == "cell") & (ref_cells["gcm_set"] == "all5")]
            for s in fn.SCEN:
                for gi, g in enumerate(fn.GCMS):
                    ref = float(r[(r["scenario"] == s) & (r["gcm"] == g)]["obs_pct"].iloc[0])
                    gate_obs = max(gate_obs, abs(obs["rd_ge_2"][s][gi] - ref))
            # D3: sites with F_b = 0
            for s in fn.SCEN:
                for gi, g in enumerate(fn.GCMS):
                    cb, cf, _, _ = site_counts(cnt, slots, g, s)
                    n0, gw0, ne, gwe = ng.emergence_counts(cb, cf, cap)
                    f0rows.append({"fleet": fleet, "hazard": hz, "scenario": s, "gcm": g, "n_sites": len(slots), "gw_sites": float(cap.sum() / 1000),
                                   "n_sites_Fb0": n0, "gw_Fb0": gw0, "share_gw_Fb0_pct": 100 * gw0 / float(cap.sum() / 1000),
                                   "n_emergence": ne, "gw_emergence": gwe, "share_gw_emergence_pct": 100 * gwe / float(cap.sum() / 1000)})
            cs_own = np.stack([fn.to_cs(own[g]) for g in range(len(fn.GCMS))])
            for variant in cfg["variants"]:
                for block in cfg["blocks"]:
                    sims = {m: np.empty((len(fn.GCMS), n_sim)) for m in ng.METRICS}
                    for gi in range(len(fn.GCMS)):
                        rng = np.random.default_rng([seed_root, 300, ROLE, fn.FID[fleet], fn.HID[hz], block, VCODE[variant], gi, 0])
                        d = simulate(cs_own[gi], cap, block, n_sim, rng, variant == "own_seasonal", cfg)
                        for m in ng.METRICS:
                            sims[m][gi] = d[m]
                    for m in ng.METRICS:
                        meta = {"fleet": fleet, "hazard": hz, "variant": variant, "block": block, "metric": m}
                        for s in fn.SCEN:
                            for gi, g in enumerate(fn.GCMS):
                                rows.append({**meta, "scope": "cell", "scenario": s, "gcm": g, **fn.stats(sims[m][gi], obs[m][s][gi]), "n_sim": n_sim})
                        med = np.median(sims[m], axis=0)
                        for s in fn.SCEN:
                            rows.append({**meta, "scope": "median", "scenario": s, "gcm": "median", **fn.stats(med, float(np.median(obs[m][s]))), "n_sim": n_sim})
                    if variant == "own" and block == 12:  # replay of the main run of w4_fleet_null.py (role 1) for the gate
                        ref_sims = fn.run_variant(fleet, hz, (pool_arr, slots, own, cap), None, "own", 12, n_sim, fn.ROLE["main"], 0, seed_root)
                        # same seed layout only when ROLE equals the main role: re-simulate threshold 2 with the main seeds
                        chk = np.empty_like(ref_sims)
                        for gi in range(len(fn.GCMS)):
                            rng = np.random.default_rng([seed_root, 300, fn.ROLE["main"], fn.FID[fleet], fn.HID[hz], 12, 0, gi, 0])
                            chk[gi] = simulate(cs_own[gi], cap, 12, n_sim, rng, False, cfg)["rd_ge_2"]
                        gate_draw = max(gate_draw, float(np.abs(chk - ref_sims).max()))
            log(f"{fleet} {hz}: {time.time() - t_set:.0f} s")
    assert gate_obs < 1e-9, gate_obs
    assert gate_draw < 1e-9, gate_draw
    log(f"gates OK: observed R_D >= 2 equals w4_fleet_null_cells.csv (max diff {gate_obs:.1e}); replay of the main draws (max diff {gate_draw:.1e})")
    out = pd.DataFrame(rows)
    f0 = pd.DataFrame(f0rows)
    med = f0.groupby(["fleet", "hazard", "scenario"], as_index=False).median(numeric_only=True)
    med.insert(3, "gcm", "median_of_5")
    f0 = pd.concat([f0, med], ignore_index=True)
    write_review_table(out, "d1_d2_null", paths)
    write_review_table(f0, "d3_f0_sites", paths)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    m = out[(out["scope"] == "median") & (out["variant"] == "own") & (out["block"] == 12)]
    print(m[["fleet", "hazard", "metric", "scenario", "obs_pct", "null_mean", "null_p97.5", "distinguishable"]].round(2).head(60).to_string(index=False))
    log(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
