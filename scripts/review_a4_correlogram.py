"""Review block A4 (command 70, D225): correlogram of SPI-12 between hydro basins and thermal cells, and dependence by distance band.

W5E5 SPI-12, 1986-2014 (the stored series of the V0 control). Rows: operating hydro plants (their catchment SPI-12) against the cells
of the operating water-dependent thermal fleet. Distance: great circle from the capacity-weighted centroid of the catchment cells (the
plant location when it has none) to the thermal cell centre. Per band: number of pairs, Pearson r (mean, median, 10th/90th percentiles,
capacity-weighted mean) and the pooled co-occurrence lift of drought months (SPI-12 <= threshold), with a moving-block bootstrap
interval. The all-pairs thermal and hydro national series must reproduce the V0 control D (gate). Writes a4_correlogram.csv.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_hedge as eh  # noqa: E402
import e1_populations as pops  # noqa: E402

from craei.config import load_params, load_paths  # noqa: E402
from craei.exposure import hedge  # noqa: E402
from craei.review import correlogram as cg  # noqa: E402
from craei.review.tables import write_review_table  # noqa: E402


def basin_centroids(proc, hy):
    cw = pd.read_parquet(proc / "catchment_weights.parquet")
    cw = cw[cw["plant_uid"].isin(set(hy["plant_uid"]))]
    g = cw.assign(wl=cw["cell_lat"] * cw["weight"], wo=cw["cell_lon"] * cw["weight"]).groupby("plant_uid")[["wl", "wo", "weight"]].sum()
    cen = pd.DataFrame({"lat": g["wl"] / g["weight"], "lon": g["wo"] / g["weight"]})
    pl = pd.read_parquet(proc / "plants.parquet", columns=["plant_uid", "lat", "lon"]).set_index("plant_uid")
    out = pl.loc[hy["plant_uid"]].copy()
    has = out.index.isin(cen.index)
    out.loc[has, ["lat", "lon"]] = cen.loc[out.index[has], ["lat", "lon"]].to_numpy()
    return out, int(has.sum())


def main():
    paths = load_paths()
    proc, tab = Path(paths["processed_dir"]), Path(paths["outputs_tables_dir"])
    prm = load_params()
    thr = float(prm["drought_spei_threshold"]["value"])
    cfg = prm["review_a4_correlogram"]["value"]
    p = pops.load_populations(proc)
    hy, th = p["hydro"], p["operating"]
    cells = pd.DataFrame({"cell_id": sorted(set(th["cell_id"]))})
    ll = cells["cell_id"].str.split("_", expand=True).astype(float)
    cells["lat"], cells["lon"] = ll[0], ll[1]
    wc = th.groupby("cell_id")["capacity_mw"].sum().loc[cells["cell_id"]].to_numpy()

    hs = pd.read_parquet(proc / "w5e5_hydro_spi12.parquet")
    hs = hs[hs["month"].isin(eh.OBS_MONTHS)]
    ts = pd.read_parquet(proc / "w5e5_thermal_cells_monthly.parquet", columns=["id", "month", "SPI_12"])
    ts = ts[ts["month"].isin(eh.OBS_MONTHS)]
    sh = eh.pivot(hs, hy["plant_uid"], eh.OBS_MONTHS, "SPI_12")
    sc = eh.pivot(ts, list(cells["cell_id"]), eh.OBS_MONTHS, "SPI_12")
    wh = hy["capacity_mw"].to_numpy()
    fh, fc = sh <= thr, sc <= thr

    # gate: national series of the V0 control
    row = np.array([list(cells["cell_id"]).index(c) for c in th["cell_id"]])
    hser, tser = hedge.weighted_share(fh, wh), hedge.weighted_share(fc[row], th["capacity_mw"])
    d = float(hedge.joint_metrics(hedge.events(hser, hedge.p90_threshold(hser)), hedge.events(tser, hedge.p90_threshold(tser)))["D"])
    ref = float(pd.read_csv(tab / "e1_hedge_observed.csv").query(
        "h_channel == 'spi' and t_channel == 'spi' and fleet == 'operating'")["D"].iloc[0])
    assert abs(d - ref) < 1e-9, (d, ref)
    print(f"gate OK: national D = {d:.4f} (V0 {ref:.4f}); {len(hy)} hydro plants, {len(cells)} thermal cells")

    cen, n_basin = basin_centroids(proc, hy)
    dist = cg.haversine_km(cen["lat"].to_numpy()[:, None], cen["lon"].to_numpy()[:, None],
                           cells["lat"].to_numpy()[None, :], cells["lon"].to_numpy()[None, :])
    r = cg.pair_correlation(sh, sc)
    edges = list(cfg["bands_km"])
    band = cg.band_index(dist, edges)
    w_pair = wh[:, None] * wc[None, :]
    rng = np.random.default_rng([*cfg["seed_prefix"], 0])
    idxs = hedge.mbb_indices(fh.shape[1], int(cfg["block"]), int(cfg["n_boot"]), rng)
    rows = []
    for k in [*range(len(edges)), None]:
        mask = np.ones_like(dist, dtype=bool) if k is None else band == k
        lo = edges[0] if k is None else edges[k]
        hi = np.inf if k is None or k == len(edges) - 1 else edges[k + 1]
        if k is None:
            lo, hi = 0.0, np.inf
        ok = mask & ~np.isnan(r)
        if not mask.any():
            continue
        boot = np.array([cg.band_lift(fh, fc, wh, wc, mask, i) for i in idxs])
        b_lo, b_hi = hedge.percentile_ci(boot)
        rows.append({"band": "all" if k is None else f"{lo:g}-{'inf' if np.isinf(hi) else format(hi, 'g')}", "band_lo_km": lo, "band_hi_km": hi,
                     "n_pairs": int(mask.sum()), "n_pairs_r_defined": int(ok.sum()),
                     "mean_distance_km": float(dist[mask].mean()), "r_mean": float(r[ok].mean()), "r_median": float(np.median(r[ok])),
                     "r_q10": float(np.quantile(r[ok], 0.1)), "r_q90": float(np.quantile(r[ok], 0.9)),
                     "r_weighted_mean": float((r[ok] * w_pair[ok]).sum() / w_pair[ok].sum()),
                     "share_pairs_r_gt_0_3": float((r[ok] > 0.3).mean()),
                     "lift": cg.band_lift(fh, fc, wh, wc, mask), "lift_lo": b_lo, "lift_hi": b_hi,
                     "n_basin_centroids": n_basin})
        print(rows[-1]["band"], rows[-1]["n_pairs"], round(rows[-1]["r_mean"], 3), round(rows[-1]["lift"], 3), flush=True)
    write_review_table(pd.DataFrame(rows), "a4_correlogram", paths)


if __name__ == "__main__":
    main()
