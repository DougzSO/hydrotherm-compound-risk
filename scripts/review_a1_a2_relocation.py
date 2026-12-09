"""Review blocks A1 and A2 (command 69, D224): configuration counterfactual by random relocation of the thermal fleet.

Observed: W5E5 SPI-12 x SPI-12, 1986-2014, own P90 (variant B), operating water-dependent thermal fleet (617 plants) and
operating hydro (Itaipu b): D = 4.8294 (the V0 control, a gate). Each of N = 1000 draws (config/params.yaml review_a1_relocation)
moves every thermal plant, with all its units, to a random 0.5-degree Brazilian land cell more than 25 km from the coast (cell centre,
NE coastline, craei.inventory.add_coastal_distance). Variants: global (A1, plants independent), cluster (A1, each occupied observed
cell moves as a block) and stratified (A2, each plant stays in its macro-region). Hydro does not move.
W5E5 SPI-12 of every candidate cell comes from the raw pr files with the production SPI functions, in chunks of cells; SPI-12 of the
observed cells must equal the stored one (gate). Reports the position of the observed D in the distribution of the draws.
Writes a1_a2_relocation.csv, a1_a2_draws.csv and a1_a2_eligible_cells.csv to outputs_review_dir.
"""

import gc
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_colocation as ec  # noqa: E402
import e1_hedge as eh  # noqa: E402
import e1_populations as pops  # noqa: E402
import review_b1_grid as b1  # noqa: E402

from craei.config import geo_gpkg, load_datasets, load_params, load_paths  # noqa: E402
from craei.countries import iso as country_iso  # noqa: E402
from craei.exposure import hedge  # noqa: E402
from craei.geo.state_assignment import add_macro_region, assign_state  # noqa: E402
from craei.inventory import plants as inv  # noqa: E402
from craei.review import relocation as rl  # noqa: E402
from craei.review.spi import spi_from_precip  # noqa: E402
from craei.review.tables import write_review_table  # noqa: E402
from craei.spatial import grid  # noqa: E402

w5i, w5 = b1.w5i, b1.w5
CHUNK = 300


def eligible_cells(paths, bbox, min_km):
    raw = Path(paths["raw_dir"])
    iso = country_iso()
    nc = raw / "climate" / "isimip3b" / "gfdl-esm4" / "historical" / "tasmax" / f"gfdl-esm4_historical_tasmax_{iso}.nc"
    cells = grid.land_cells(nc, raw / "gadm" / f"gadm41_{iso}.gpkg")
    df = cells.rename(columns={"cell_lat": "lat", "cell_lon": "lon"}).assign(country=iso)
    df = inv.add_coastal_distance(df, raw / "boundaries" / "ne_10m_coastline.shp", {iso: bbox})
    df["cell_id"] = df["lat"].astype(str) + "_" + df["lon"].astype(str)
    df["dist_coast_km"] = df["dist_coast_km"].astype(float)
    df["eligible"] = df["dist_coast_km"] > min_km
    return df


def drought_flags(paths, cells_df, thr, clip):
    """{cell_id: boolean flags over OBS_MONTHS} from the W5E5 SPI-12 of each cell (undefined = not in drought) and the stored-SPI gate."""
    ds = load_datasets()
    bbox = ds["bboxes"][country_iso()]
    files = w5.find_files(Path(paths["raw_dir"]), "pr", bbox)
    out, spi_all = {}, []
    for i in range(0, len(cells_df), CHUNK):
        ch = cells_df.iloc[i:i + CHUNK][["cell_lat", "cell_lon"]].reset_index(drop=True)
        pr = w5.load_cell_series_multi(files, ch, "pr_mm", int(ds["w5e5"]["years"]["start"]), int(ds["w5e5"]["years"]["end"]))
        pr["P"] = pr["pr_mm"] * w5i.PR_TO_MM
        pr["month"] = pr["date"].values.astype("datetime64[M]")
        bal = pr.groupby(["cell_lat", "cell_lon", "month"], as_index=False)["P"].sum()
        bal["id"] = bal["cell_lat"].astype(str) + "_" + bal["cell_lon"].astype(str)
        bal["model"], bal["scenario"] = "w5e5", "w5e5"
        bal = w5i.label_period(bal)[["id", "model", "scenario", "period", "month", "P"]]
        spi = spi_from_precip(bal, 12, clip, "single")
        spi = spi[spi["month"].isin(eh.OBS_MONTHS)]
        m = spi.pivot(index="id", columns="month", values="SPI_12").reindex(columns=list(eh.OBS_MONTHS))
        spi_all.append(spi[["id", "month", "SPI_12"]])
        for cid, row in m.iterrows():
            out[cid] = row.to_numpy(dtype=float)
        del pr, bal, spi
        gc.collect()
        print(f"cells {min(i + CHUNK, len(cells_df))}/{len(cells_df)}", flush=True)
    return out, pd.concat(spi_all, ignore_index=True)


def main():
    paths = load_paths()
    proc = Path(paths["processed_dir"])
    prm = load_params()
    cfg = prm["review_a1_relocation"]["value"]
    thr, clip = float(prm["drought_spei_threshold"]["value"]), float(prm["spei_clip_bound"]["value"])
    p = pops.load_populations(proc)
    hy, th = p["hydro"], p["operating"]
    th = ec.region_of_plants(proc, th)
    bbox = load_datasets()["bboxes"][country_iso()]

    cells = eligible_cells(paths, bbox, cfg["min_coast_km"])
    obs_ids = set(th["cell_id"])
    admin1 = gpd.read_file(geo_gpkg(), layer="brazil_admin1")
    cells = add_macro_region(assign_state(cells.assign(plant_uid=cells["cell_id"]), admin1, lat_col="lat", lon_col="lon"),
                             ec.load_macro_map(), postal_col="state_postal")
    elig = cells[cells["eligible"]].reset_index(drop=True)
    union = pd.concat([elig[["cell_id", "lat", "lon"]], cells[cells["cell_id"].isin(obs_ids)][["cell_id", "lat", "lon"]]]).drop_duplicates("cell_id")
    union = union.rename(columns={"lat": "cell_lat", "lon": "cell_lon"}).reset_index(drop=True)
    print(f"land cells {len(cells)}, eligible (>{cfg['min_coast_km']} km) {len(elig)}, observed cells {len(obs_ids)}, union {len(union)}")

    flags, spi_all = drought_flags(paths, union, thr, clip)
    # gate: SPI-12 of the observed cells equals the stored W5E5 one
    stored = pd.read_parquet(proc / "w5e5_thermal_cells_monthly.parquet", columns=["id", "month", "SPI_12"])
    mg = spi_all.merge(stored, on=["id", "month"], suffixes=("", "_old")).dropna()
    gate = float((mg["SPI_12"] - mg["SPI_12_old"]).abs().max())
    assert gate < 1e-6 and obs_ids <= set(mg["id"]), (gate, len(mg))
    undefined = float(np.mean([np.isnan(v).mean() for v in flags.values()]))

    # hydro, as E1: national capacity share of operating hydro with W5E5 SPI-12 <= thr
    hsp = pd.read_parquet(proc / "w5e5_hydro_spi12.parquet")
    hsp = hsp[hsp["month"].isin(eh.OBS_MONTHS)]
    h_share = hedge.weighted_share(eh.pivot(hsp, hy["plant_uid"], eh.OBS_MONTHS, "SPI_12") <= thr, hy["capacity_mw"])

    el_ids = list(elig["cell_id"])
    F_el = np.vstack([flags[c] <= thr for c in el_ids])  # NaN <= thr is False: undefined is never drought
    obs_ix = {c: i for i, c in enumerate(sorted(obs_ids))}
    F_obs = np.vstack([flags[c] <= thr for c in sorted(obs_ids)])
    w_obs = np.zeros((1, len(obs_ix)))
    np.add.at(w_obs[0], [obs_ix[c] for c in th["cell_id"]], th["capacity_mw"].to_numpy())
    obs = rl.metrics_of_weights(w_obs, F_obs, h_share)
    obs = {k: float(np.atleast_1d(v)[0]) for k, v in obs.items()}
    ctrl = float(pd.read_csv(Path(paths["outputs_tables_dir"]) / "e1_hedge_observed.csv").query(
        "h_channel == 'spi' and t_channel == 'spi' and fleet == 'operating'")["D"].iloc[0])
    assert abs(obs["D"] - ctrl) < 1e-9, (obs["D"], ctrl)
    print(f"gate OK: observed D = {obs['D']:.4f} (V0 {ctrl:.4f}), SPI-12 max diff {gate:.1e}, undefined cell-months {undefined:.4f}")

    cap = th["capacity_mw"].to_numpy()
    n = int(cfg["n_draws"])
    sims = {}
    for name, code in cfg["variants"].items():
        rng = np.random.default_rng([*cfg["seed_prefix"], code])
        if name == "global":
            w = rl.draw_global(rng, cap, len(el_ids), n)
        elif name == "stratified":
            w = rl.draw_stratified(rng, cap, th["macro_region"].to_numpy(), elig["macro_region"].to_numpy(), n)
        else:
            site = th.groupby("cell_id")["capacity_mw"].sum().to_numpy()
            w = rl.draw_cluster(rng, site, len(el_ids), n)
        sims[name] = rl.metrics_of_weights(w, F_el, h_share)
        del w
        gc.collect()

    rows, draws = [], []
    for name, m in sims.items():
        for metric in ("D", "P_T", "P_T_given_H", "P_HT"):
            v = np.asarray(m[metric], dtype=float)
            pct, p_ge, n_ok = rl.position_of_observed(obs[metric], v)
            q = np.nanpercentile(v, [5, 25, 50, 75, 95])
            rows.append({"variant": name, "metric": metric, "observed": obs[metric], "n_draws": n, "n_defined": n_ok,
                         "mean": float(np.nanmean(v)), "sd": float(np.nanstd(v, ddof=1)), "q05": q[0], "q25": q[1], "q50": q[2], "q75": q[3],
                         "q95": q[4], "observed_percentile": pct, "p_ge_observed": p_ge})
        draws.append(pd.DataFrame({"variant": name, "draw": np.arange(n), **{k: np.asarray(v) for k, v in m.items()}}))
    write_review_table(pd.DataFrame(rows), "a1_a2_relocation", paths)
    write_review_table(pd.concat(draws, ignore_index=True), "a1_a2_draws", paths)
    near = th["dist_coast_km"].to_numpy() if "dist_coast_km" in th else None
    cells_out = cells.groupby(["macro_region", "eligible"]).size().rename("n_cells").reset_index()
    obs_coast = cells[cells["cell_id"].isin(obs_ids)].set_index("cell_id")["dist_coast_km"]
    th_cap_near = th.assign(d=th["cell_id"].map(obs_coast))
    cells_out["observed_capacity_within_limit_share"] = float(th_cap_near.loc[th_cap_near["d"] <= cfg["min_coast_km"], "capacity_mw"].sum() / th_cap_near["capacity_mw"].sum())
    write_review_table(cells_out, "a1_a2_eligible_cells", paths)
    del near
    pd.set_option("display.width", 220)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
