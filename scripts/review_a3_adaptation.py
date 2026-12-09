"""Review block A3 (command 70, D225): adaptation configurations of the thermal fleet, GCM baseline 1985-2014 vs SSP 2042-2070.

Configurations (operating water-dependent fleet, 617 plants, unless stated):
  base                         the V0 fleet (gate: reproduces e1_hedge_delta.csv)
  dry_cooling_se               Southeast plants leave the drought series (dry cooling) but stay in the heat series
  relocate_nearest_<mw>        Southeast plants inside the basins of the large (>= mw) Southeast/Center-West UHEs go to the nearest
                               cell outside them (drought and heat series both follow the move)
  relocate_random_se_<mw>      the same plants go to a random Southeast cell outside the basins (N draws, median over draws)
  stage_*                      operating + planned (advanced / early / both), no other change
Destination cells are the 967 cells with a heat index in the production data (no new climate data). Channels: drought = hydro SPI-12
x thermal SPI-12; heat = hydro SPI-12 x thermal heat (n35 above the cell's own baseline P90). Writes a3_adaptation.csv (median over
the GCMs) and a3_adaptation_by_gcm.csv to outputs_review_dir.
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

from craei.config import geo_gpkg, load_params, load_paths  # noqa: E402
from craei.exposure import hedge  # noqa: E402
from craei.geo.state_assignment import add_macro_region, assign_state  # noqa: E402
from craei.review import adaptation as ad  # noqa: E402
from craei.review.tables import write_review_table  # noqa: E402

PERIODS = {"baseline": ("historical", eh.BASE_MONTHS), **{s: (s, eh.FUT_MONTHS) for s in eh.SCEN}}


def pool_cells(proc, model):
    d = pd.read_parquet(proc / "indices_daily.parquet", columns=["cell_lat", "cell_lon"],
                        filters=[("index", "==", "n35"), ("model", "==", model)]).drop_duplicates()
    d["cell_id"] = d["cell_lat"].astype(str) + "_" + d["cell_lon"].astype(str)
    return d.sort_values("cell_id").reset_index(drop=True)


def fleet_table(proc, p):
    """One row per plant of operating+planned: cell, macro-region and capacity by stage (operating / planned_adv / planned_early)."""
    opp = ec.region_of_plants(proc, p["operating_plus_planned"])
    units = pd.read_parquet(proc / "plant_units.parquet", columns=["plant_uid", "fleet", "tech_class", "capacity_mw"])
    u = units[units["plant_uid"].isin(set(opp["plant_uid"])) & (units["tech_class"] == "thermal_water_dependent")]
    st = u.pivot_table(index="plant_uid", columns="fleet", values="capacity_mw", aggfunc="sum", fill_value=0.0)
    out = opp[["plant_uid", "cell_id", "macro_region", "capacity_mw"]].copy()
    for col in ("operating", *pops.PLANNED):
        out["cap_" + col] = out["plant_uid"].map(st[col]).fillna(0.0) if col in st else 0.0
    tot = out[["cap_operating", *["cap_" + c for c in pops.PLANNED]]].sum(axis=1)
    assert np.allclose(tot, out["capacity_mw"]), "stage capacities do not add up to the operating+planned capacity"
    op = p["operating"].set_index("plant_uid")["capacity_mw"]
    assert np.allclose(out["plant_uid"].map(op).fillna(0.0), out["cap_operating"]), "operating capacity differs from the E1 population"
    return out


def cell_regions(cells, proc):
    admin1 = gpd.read_file(geo_gpkg(), layer="brazil_admin1")
    a = assign_state(cells.assign(plant_uid=cells["cell_id"]), admin1, lat_col="cell_lat", lon_col="cell_lon")
    a = add_macro_region(a, ec.load_macro_map(), postal_col="state_postal")
    return a.set_index("cell_id").loc[cells["cell_id"], "macro_region"].to_numpy()


def basin_cells(proc, hy, mw, regions):
    cw = pd.read_parquet(proc / "catchment_weights.parquet")
    big = hy[(hy["capacity_mw"] >= mw) & hy["macro_region"].isin(regions) & hy["plant_uid"].isin(set(cw["plant_uid"]))]
    c = cw[cw["plant_uid"].isin(set(big["plant_uid"]))]
    return set(c["cell_lat"].astype(str) + "_" + c["cell_lon"].astype(str)), len(big), float(big["capacity_mw"].sum())


def configurations(fleet, cells, regions, basins_by_mw, cfg, rng):
    """List of dicts {name, wd, wh, info} with weight vectors over `cells` (pool). Random placements give a list of draws."""
    ix = {c: i for i, c in enumerate(cells["cell_id"])}
    n = len(cells)

    def vec(cap, cell_ids):
        w = np.zeros(n)
        np.add.at(w, [ix[c] for c in cell_ids], cap)
        return w

    cfgs = []
    cap_op = fleet["cap_operating"].to_numpy()
    op = fleet[cap_op > 0]
    w_op = vec(op["cap_operating"].to_numpy(), op["cell_id"])
    cfgs.append({"name": "base", "wd": w_op, "wh": w_op, "info": {}})
    se = (op["macro_region"] == cfg["dry_cooling_region"]).to_numpy()
    w_nose = vec(op["cap_operating"].to_numpy()[~se], op["cell_id"].to_numpy()[~se])
    cfgs.append({"name": "dry_cooling_se", "wd": w_nose, "wh": w_op,
                 "info": {"n_plants_changed": int(se.sum()), "gw_changed": float(op["cap_operating"][se].sum() / 1000)}})
    for mw in [cfg["large_uhe_mw"], *cfg["sensitivity_uhe_mw"]]:
        bas, n_big, gw_big = basins_by_mw[mw]
        inb = np.array([c in bas for c in op["cell_id"]]) & se
        out_pool = np.flatnonzero(np.array([c not in bas for c in cells["cell_id"]]))
        se_out = out_pool[regions[out_pool] == cfg["dry_cooling_region"]]
        mv = op[inb]
        near, dist = ad.nearest_outside(cells.set_index("cell_id").loc[mv["cell_id"], "cell_lat"].to_numpy(),
                                        cells.set_index("cell_id").loc[mv["cell_id"], "cell_lon"].to_numpy(),
                                        cells["cell_lat"].to_numpy()[out_pool], cells["cell_lon"].to_numpy()[out_pool])
        cap_stay, ids_stay = op["cap_operating"].to_numpy()[~inb], op["cell_id"].to_numpy()[~inb]
        w = vec(cap_stay, ids_stay)
        np.add.at(w, out_pool[near], mv["cap_operating"].to_numpy())
        info = {"uhe_mw_cut": mw, "n_large_uhe": n_big, "gw_large_uhe": gw_big, "n_basin_cells": len(bas),
                "n_plants_changed": int(inb.sum()), "gw_changed": float(mv["cap_operating"].sum() / 1000),
                "mean_move_km": float(dist.mean()) if len(dist) else 0.0, "n_se_cells_outside": int(len(se_out))}
        cfgs.append({"name": f"relocate_nearest_{mw}", "wd": w, "wh": w, "info": info})
        draws = []
        for _ in range(cfg["n_random_draws"]):
            wr = vec(cap_stay, ids_stay)
            np.add.at(wr, se_out[rng.integers(0, len(se_out), size=len(mv))], mv["cap_operating"].to_numpy())
            draws.append(wr)
        cfgs.append({"name": f"relocate_random_se_{mw}", "draws": draws, "info": info})
    cells_ix = {c: i for i, c in enumerate(cells["cell_id"])}
    for name, cols in [("stage_operating_plus_planned_adv", ["cap_operating", "cap_planned_adv"]),
                       ("stage_operating_plus_planned_early", ["cap_operating", "cap_planned_early"]),
                       ("stage_operating_plus_planned", ["cap_operating", "cap_planned_adv", "cap_planned_early"])]:
        cap = fleet[cols].sum(axis=1).to_numpy()
        w = np.zeros(n)
        np.add.at(w, [cells_ix[c] for c in fleet["cell_id"]], cap)
        cfgs.append({"name": name, "wd": w, "wh": w, "info": {"n_plants_changed": int((cap > cap_op).sum()),
                                                                "gw_changed": float((cap - cap_op).sum() / 1000)}})
    return cfgs


def model_inputs(proc, m, hy, cells, thr):
    hs = eh.read_spei(proc, "catchment", hy["plant_uid"], [m], ["SPI_12"])
    ts = eh.read_spei(proc, "cell", list(cells["cell_id"]), [m], ["SPI_12"])
    n35 = eh.read_n35(proc, list(cells["cell_id"]), m)
    ids = list(cells["cell_id"])
    mats = {}
    for label, (scen, months) in PERIODS.items():
        mats[label] = {"h": eh.pivot(hs[hs["scenario"] == scen], hy["plant_uid"], months, "SPI_12") <= thr,
                       "spi": eh.pivot(ts[ts["scenario"] == scen], ids, months, "SPI_12"),
                       "n35": eh.pivot(n35[n35["scenario"] == scen], ids, months, "value")}
    base_n35 = mats["baseline"]["n35"]
    row = np.arange(len(ids))
    flags = {}
    for label, mm in mats.items():
        fl = eh.thermal_flags(base_n35, mm["n35"], mm["spi"], mm["spi"], row, thr)
        flags[label] = {"h": mm["h"], "drought": fl["spi"], "heat": fl["heat"]}
    del hs, ts, n35, mats
    return flags


def rows_of(name, info, m, flags, hy, wd, wh, fleet_mw):
    """Rows of one configuration. Shares are over the whole operating fleet (`fleet_mw`, 38.97 GW): capacity taken out of a series
    (dry cooling) counts as not exposed (D235, author's verdict O83). The events are unchanged by this constant factor."""
    out = []
    hsh = {k: hedge.weighted_share(v["h"], hy["capacity_mw"]) for k, v in flags.items()}
    for ch, w in (("drought", wd), ("heat", wh)):
        denom_mw = max(float(w.sum()), fleet_mw)
        ser = {k: ad.share(v[ch], w) * (w.sum() / denom_mw) for k, v in flags.items()}
        for s in eh.SCEN:
            r = ad.compare(hsh["baseline"], ser["baseline"], hsh[s], ser[s])
            hq = hedge.p90_threshold(hsh["baseline"])
            h_ev_b, h_ev_f = hedge.events(hsh["baseline"], hq), hedge.events(hsh[s], hq)
            row = {"config": name, "model": m, "channel": ch, "scenario": s, **r,
                   "series_capacity_gw": float(w.sum() / 1000), "fleet_denominator_gw": denom_mw / 1000,
                   "exposed_gw_base": ad.exposed_gw(ser["baseline"], denom_mw), "exposed_gw_fut": ad.exposed_gw(ser[s], denom_mw),
                   "exposed_gw_given_H_base": ad.exposed_gw(ser["baseline"][h_ev_b], denom_mw) if h_ev_b.any() else np.nan,
                   "exposed_gw_given_H_fut": ad.exposed_gw(ser[s][h_ev_f], denom_mw) if h_ev_f.any() else np.nan,
                   "exposed_pct_fleet_base": 100 * float(np.mean(ser["baseline"])), "exposed_pct_fleet_fut": 100 * float(np.mean(ser[s]))}
            row["dE_given_H_minus_E_gw"] = ((row["exposed_gw_given_H_fut"] - row["exposed_gw_fut"])
                                            - (row["exposed_gw_given_H_base"] - row["exposed_gw_base"]))
            out.append({**row, **{"info_" + k: v for k, v in info.items()}})
    return out


def main():
    paths = load_paths()
    proc, tab = Path(paths["processed_dir"]), Path(paths["outputs_tables_dir"])
    prm = load_params()
    thr = float(prm["drought_spei_threshold"]["value"])
    cfg = prm["review_a3_adaptation"]["value"]
    p = pops.load_populations(proc)
    hy = ec.region_of_plants(proc, p["hydro"])
    fleet = fleet_table(proc, p)
    models = sorted(pd.read_parquet(proc / "spei.parquet", columns=["model"], filters=[("scale", "==", "catchment")])["model"].unique())
    cells = pool_cells(proc, models[0])
    assert set(fleet["cell_id"]) <= set(cells["cell_id"]), "fleet cells outside the pool"
    regions = cell_regions(cells, proc)
    basins = {mw: basin_cells(proc, hy, mw, cfg["uhe_basin_regions"]) for mw in [cfg["large_uhe_mw"], *cfg["sensitivity_uhe_mw"]]}
    print(f"pool {len(cells)} cells, models {models}, basins {[(k, v[1], len(v[0])) for k, v in basins.items()]}", flush=True)
    fleet_mw = float(fleet["cap_operating"].sum())
    rng = np.random.default_rng([*cfg["seed_prefix"], 0])
    cfgs = configurations(fleet, cells, regions, basins, cfg, rng)

    rows = []
    for m in models:
        flags = model_inputs(proc, m, hy, cells, thr)
        for c in cfgs:
            if "draws" in c:
                per = []
                for wr in c["draws"]:
                    per.append(pd.DataFrame(rows_of(c["name"], c["info"], m, flags, hy, wr, wr, fleet_mw)))
                d = pd.concat(per)
                keys = ["config", "model", "channel", "scenario"]
                num = d.drop(columns=[k for k in d.columns if k.startswith("info_")]).groupby(keys, as_index=False).median(numeric_only=True)
                for k, v in c["info"].items():
                    num["info_" + k] = v
                rows += num.to_dict("records")
            else:
                rows += rows_of(c["name"], c["info"], m, flags, hy, c["wd"], c["wh"], fleet_mw)
        del flags
        gc.collect()
        print("model done:", m, flush=True)
    by = pd.DataFrame(rows)

    # gate: base and the operating+planned stage reproduce e1_hedge_delta.csv (block 12) for both channels
    ref = pd.read_csv(tab / "e1_hedge_delta.csv").query("block == 12 and h_channel == 'spi'")
    gate = 0.0
    for cname, fl_name in (("base", "operating"), ("stage_operating_plus_planned", "operating_plus_planned")):
        for ch, tch in (("drought", "spi"), ("heat", "heat")):
            r = ref[(ref["t_channel"] == tch) & (ref["fleet"] == fl_name)].rename(columns={"scenario": "scenario"})
            g = by[(by["config"] == cname) & (by["channel"] == ch)].merge(r, on=["model", "scenario"], suffixes=("", "_ref"))
            assert len(g) == len(models) * 3, (cname, ch, len(g))
            for col in ("dP_HT_A", "P_HT_A_fut", "D_B_base", "D_B_fut"):
                gate = max(gate, float((g[col] - g[col + "_ref"]).abs().max()))
    assert gate < 1e-9, gate
    print(f"gate OK: base and operating+planned reproduce e1_hedge_delta.csv, max diff {gate:.1e}")

    info_cols = [c for c in by.columns if c.startswith("info_")]
    keys = ["config", "channel", "scenario"]
    num_cols = [c for c in by.columns if c not in keys + ["model"] + info_cols]
    summ = by.groupby(keys, as_index=False)[num_cols].median()
    summ["n_gcm"] = by.groupby(keys)["model"].nunique().to_numpy()
    summ["k_dP_up"] = by.groupby(keys)["dP_HT_A"].apply(lambda x: int((x > 0).sum())).to_numpy()
    summ["k_dD_up"] = by.groupby(keys)["dD_B"].apply(lambda x: int((x > 0).sum())).to_numpy()
    for c in info_cols:
        summ[c] = by.groupby(keys)[c].first().to_numpy()
    base_d = summ[summ["config"] == "base"].set_index(["channel", "scenario"])["dP_HT_A"]
    summ["dP_HT_A_vs_base"] = summ["dP_HT_A"] - summ.set_index(["channel", "scenario"]).index.map(base_d).to_numpy()
    write_review_table(summ, "a3_adaptation", paths)
    write_review_table(by, "a3_adaptation_by_gcm", paths)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(summ[summ["scenario"] == "ssp370"][["config", "channel", "D_B_base", "D_B_fut", "dP_HT_A", "k_dP_up", "series_capacity_gw",
                                              "exposed_gw_fut"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
