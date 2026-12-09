"""Review blocks D7 and D9 (command 72, D231): co-location of drought (SPEI-12 and SPI-12) and heat, and time-coincident drought-heat events.

Fleets, sites, capacities and drought windows of scripts/w4_fleet_null.py (operating hydro, one site per plant with the catchment series;
water-dependent thermal, one site per 0.5-degree cell; baseline Jan/1985-Dec/2014, future Dec/2041-Dec/2070). Heat is the monthly count of days
with tasmax >= 35 C (indices_daily n35) of the plant cell. D7: capacity in drought-only, heat-only, both and neither (R_D >= 2, change of the
annual TX35 >= 30 days), SPEI-12 and SPI-12. D9: months in which a site is in drought and in the heat event (craei.review.compound).
Gates: (1) the monthly n35 add up to the annual tx35 of indices_daily; (2) the drought months and valid months per site equal
fn.window_counts; (3) the drought-exposed share equals w4_fleet_null_cells.csv. Writes d7_colocation.csv and d9_compound.csv.
"""

import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w4_fleet_null as fn  # noqa: E402

from craei.config import load_params, load_paths  # noqa: E402
from craei.review import compound as cp  # noqa: E402
from craei.review.tables import write_review_table  # noqa: E402

BASE_M = pd.date_range("1985-01-01", "2014-12-01", freq="MS")
FUT_M = pd.date_range("2041-12-01", "2070-12-01", freq="MS")
FUT_FULL = pd.date_range("2041-01-01", "2070-12-01", freq="MS")


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def heat_by_gcm(proc, cells):
    """{(gcm, 'historical' or ssp): (n_cells, months) monthly n35}, rows in the order of `cells` (lat, lon)."""
    out = {}
    idx = pd.MultiIndex.from_tuples(cells)
    for g in fn.GCMS:
        ix = pd.read_parquet(proc / "indices_daily.parquet", columns=["index", "month", "year", "cell_lat", "cell_lon", "scenario", "value"],
                             filters=[("index", "in", ["n35", "tx35"]), ("model", "==", g)])
        tx = ix[ix["index"] == "tx35"].groupby(["cell_lat", "cell_lon", "scenario", "year"])["value"].sum()
        n = ix[ix["index"] == "n35"].copy()
        n["year"] = n["month"].dt.year
        ann = n.groupby(["cell_lat", "cell_lon", "scenario", "year"])["value"].sum()
        dd = float((ann.reindex(tx.index) - tx).abs().max())
        assert len(ann) == len(tx) and dd < 1e-9, f"n35 monthly sums differ from tx35 ({g}: {dd})"
        for sc in ("historical", *fn.SCEN):
            pv = n[n["scenario"] == sc].pivot_table(index=["cell_lat", "cell_lon"], columns="month", values="value")
            pv = pv.reindex(idx)
            assert not pv.isna().any().any(), "heat series missing for a plant cell"
            out[(g, sc)] = pv
        del ix, n
        gc.collect()
    log("gate 1 OK: monthly n35 add up to the annual tx35 of indices_daily (all GCMs, scenarios and plant cells)")
    return out


def drought_arrays(proc, fleet, hz, slots, gcm):
    """{'base': (x, ok), ssp: (x, ok)} of the sites for one GCM, aligned to BASE_M and FUT_M."""
    scale = "catchment" if fleet == "hydro" else "cell"
    col = fn.VAL[hz]
    sp = pd.read_parquet(proc / "spei.parquet", columns=["id", "scenario", "month", col],
                         filters=[("scale", "==", scale), ("model", "==", gcm)])
    sp = sp[sp["id"].isin(set(slots))]
    res = {}
    for key, scen, months in [("base", "historical", BASE_M)] + [(s, s, FUT_M) for s in fn.SCEN]:
        pv = sp[sp["scenario"] == scen].pivot_table(index="id", columns="month", values=col, dropna=False)
        pv = pv.reindex(index=slots, columns=months)
        x = pv.to_numpy(float)
        res[key] = (x, ~np.isnan(x))
    return res


def with_median(df):
    keys = ["fleet", "hazard", "scenario"]
    med = df.groupby(keys, as_index=False).median(numeric_only=True)
    med.insert(3, "gcm", "median_of_5")
    return pd.concat([df, med], ignore_index=True)


def main():
    t0 = time.time()
    paths, prm = load_paths(), load_params()
    cfg = prm["review_d7_d9_compound"]["value"]
    proc = Path(paths["processed_dir"])
    tab = Path(paths["outputs_tables_dir"])
    th, hd = cfg["drought_threshold"], cfg["heat_delta_days"]
    fl = fn.load_fleets(proc)
    pc = pd.read_parquet(proc / "plant_cell.parquet", columns=["plant_uid", "cell_lat", "cell_lon"])
    pc["cell_id"] = pc["cell_lat"].astype(str) + "_" + pc["cell_lon"].astype(str)
    cell_of_plant = pc.drop_duplicates("plant_uid").set_index("plant_uid")
    cell_of_cell = pc.drop_duplicates("cell_id").set_index("cell_id")
    ref = pd.read_csv(tab / "w4_fleet_null_cells.csv")
    fleet_slots = {}
    for fleet in fn.FLEETS:
        _, slots, _, cap = fn.slot_arrays(proc, fleet, "spei", fl)
        src = cell_of_plant if fleet == "hydro" else cell_of_cell
        fleet_slots[fleet] = (slots, cap, [(src.loc[s, "cell_lat"], src.loc[s, "cell_lon"]) for s in slots])
    all_cells = sorted({c for v in fleet_slots.values() for c in v[2]})
    heat = heat_by_gcm(proc, all_cells)
    pos = {c: i for i, c in enumerate(all_cells)}
    rows7, rows9 = [], []
    gate_cnt, gate_obs = 0, 0.0
    for fleet in fn.FLEETS:
        slots, cap, cells = fleet_slots[fleet]
        hrow = np.array([pos[c] for c in cells])
        for hz in cfg["hazards"]:
            cnt = fn.window_counts(proc, fleet, hz, slots)
            for g in fn.GCMS:
                dr = drought_arrays(proc, fleet, hz, slots, g)
                hb = heat[(g, "historical")].to_numpy(float)[hrow]
                hb360 = hb[:, [m in set(BASE_M) for m in heat[(g, "historical")].columns]]
                p90 = np.quantile(hb360, 0.9, axis=1)
                xb, okb = dr["base"]
                cb = ((xb <= th) & okb).sum(1)
                nb = okb.sum(1)
                for si, s in enumerate(slots):
                    c0, n0 = cnt[(s, g, "b360")]
                    gate_cnt = max(gate_cnt, abs(c0 - cb[si]), abs(n0 - nb[si]))
                bheat = hb360 > p90[:, None]
                rows9.append({"fleet": fleet, "hazard": hz, "scenario": "baseline", "gcm": g, "n_sites": len(slots),
                              "gw_sites": cap.sum() / 1000, **cp.compound_metrics(xb <= th, bheat, okb, cap)})
                for s in fn.SCEN:
                    xf, okf = dr[s]
                    cf, nf = ((xf <= th) & okf).sum(1), okf.sum(1)
                    for si, sid in enumerate(slots):
                        c1, n1 = cnt[(sid, g, s)]
                        gate_cnt = max(gate_cnt, abs(c1 - cf[si]), abs(n1 - nf[si]))
                    hf_all = heat[(g, s)]
                    hf_full = hf_all.to_numpy(float)[hrow]
                    hf = hf_full[:, [m in set(FUT_M) for m in hf_all.columns]]
                    assert hf.shape[1] == len(FUT_M)
                    rows9.append({"fleet": fleet, "hazard": hz, "scenario": s, "gcm": g, "n_sites": len(slots), "gw_sites": cap.sum() / 1000,
                                  **cp.compound_metrics(xf <= th, hf > p90[:, None], okf, cap)})
                    dheat = hf_full.sum(1) / 30.0 - hb.sum(1) / 30.0
                    col = cp.colocation(cb, cf, nb, nf, dheat, cap, cfg["rd_threshold"], hd)
                    r = ref[(ref["fleet"] == fleet) & (ref["hazard"] == hz) & (ref["variant"] == "own") & (ref["block"] == 12)
                            & (ref["scope"] == "cell") & (ref["gcm_set"] == "all5") & (ref["scenario"] == s) & (ref["gcm"] == g)]
                    gate_obs = max(gate_obs, abs(col["pct_drought"] - float(r["obs_pct"].iloc[0])))
                    rows7.append({"fleet": fleet, "hazard": hz, "scenario": s, "gcm": g, "n_sites": len(slots), **col})
                del dr
                gc.collect()
            log(f"{fleet} {hz} done")
    assert gate_cnt == 0, gate_cnt
    assert gate_obs < 1e-9, gate_obs
    log(f"gates OK: drought months per site equal window_counts (max diff {gate_cnt}); drought-exposed share equals w4_fleet_null_cells.csv (max diff {gate_obs:.1e})")
    out7, out9 = pd.DataFrame(rows7), pd.DataFrame(rows9)
    out7, out9 = with_median(out7), with_median(out9)
    write_review_table(out7, "d7_colocation", paths)
    write_review_table(out9, "d9_compound", paths)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    m7 = out7[out7["gcm"] == "median_of_5"]
    print(m7[["fleet", "hazard", "scenario", "pct_drought", "pct_heat", "pct_both", "lift", "gw_both", "gw_emergence"]].round(2).to_string(index=False))
    m9 = out9[out9["gcm"] == "median_of_5"]
    print(m9[["fleet", "hazard", "scenario", "pct_months_compound", "dependence_ratio", "events_per_decade", "mean_duration_months",
              "gw_mean_compound", "share_gw_ever_compound"]].round(2).to_string(index=False))
    log(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
