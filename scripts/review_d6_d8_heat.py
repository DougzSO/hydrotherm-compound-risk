"""Review blocks D6 and D8 (command 72, D230): heat exposure with the hot-day threshold at 30, 35 and 40 C, operating and planned fleets apart.

Annual counts of days with tasmax >= T are recomputed from the cropped daily tasmax of the plant cells (rule of scripts/04_daily_indices.py),
cached per model and scenario under tmp_dir. The delta of the mean annual count (future minus baseline), the unit join and the GW by group,
fleet, scenario and GCM reuse craei.exposure.heat_levels. Gates: (1) the recomputed TX35 and TX40 equal indices_daily.parquet row by row;
(2) at 35 C and delta >= 30 days the share and total GW per group, fleet, scenario and GCM equal w3_heat_curves_by_gcm.csv.
Writes d6_d8_heat_thresholds.csv (min/median/max over the 5 GCMs).
"""

import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from craei.config import load_datasets, load_params, load_paths
from craei.exposure import heat_levels as hl
from craei.exposure.heat_fuel import add_pooled_planned
from craei.hazards.loading import period_years, tasmax_daily, unique_cells_by_country
from craei.review.tables import write_review_table

COUNTRY = "BRA"
TOL = 1e-9
THERMAL = ("thermal_water_dependent", "thermal_air_only")


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def annual_counts(path, cells, y0, y1, temps):
    d = tasmax_daily(path, cells, y0, y1)
    d["year"] = d["date"].dt.year
    out = []
    for t in temps:
        flag = (d["tasmax_c"] >= t).astype(np.int32)
        c = flag.groupby([d["cell_lat"], d["cell_lon"], d["year"]]).sum().rename("value").reset_index()
        out.append(c.assign(temp=float(t)))
    del d
    gc.collect()
    return pd.concat(out, ignore_index=True)


def build_counts(raw, proc, cache, cfg, temps):
    cells = unique_cells_by_country(proc)[COUNTRY]
    ds = load_datasets()
    parts = []
    for model in ds["models"]:
        for scen in ds["scenarios"]:
            f = cache / f"{model}_{scen}.parquet"
            if not f.exists():
                y0, y1 = period_years(scen, ds)
                p = raw / "climate" / "isimip3b" / model / scen / "tasmax" / f"{model}_{scen}_tasmax_{COUNTRY}.nc"
                annual_counts(p, cells, y0, y1, temps).to_parquet(f, index=False)
                log(f"computed {model}/{scen}")
            x = pd.read_parquet(f)
            x["model"], x["scenario"] = model, scen
            x["period"] = "baseline" if scen == "historical" else "future"
            parts.append(x)
    return pd.concat(parts, ignore_index=True)


def gate_indices(cnt, proc):
    ix = pd.read_parquet(proc / "indices_daily.parquet",
                         columns=["index", "cell_lat", "cell_lon", "model", "scenario", "year", "value"],
                         filters=[("index", "in", ["tx35", "tx40"])])
    ix["temp"] = ix["index"].map({"tx35": 35.0, "tx40": 40.0})
    ix["year"] = ix["year"].astype(int)
    m = cnt.merge(ix, on=["cell_lat", "cell_lon", "model", "scenario", "year", "temp"],
                  suffixes=("", "_ix"), how="inner")
    n_ref = len(ix)
    diff = float((m["value"] - m["value_ix"]).abs().max())
    log(f"gate 1: {len(m)} of {n_ref} indices_daily rows matched, max |diff| {diff:.1e}")
    assert len(m) == n_ref and diff < TOL, "recomputed TX35/TX40 differ from indices_daily"


def unit_table(proc):
    units = pd.read_parquet(proc / "plant_units.parquet")
    units = units[(units["country"] == COUNTRY) & units["tech_class"].isin(THERMAL)].reset_index(drop=True)
    units["uid"] = units.index
    units["itaipu"] = "na"
    pc = pd.read_parquet(proc / "plant_cell.parquet", columns=["plant_uid", "cell_lat", "cell_lon"])
    return units, pc


def exposure_by_gcm(d, cut):
    g = hl.expand_groups(add_pooled_planned(d))
    g = g[g["group"].isin(["all_thermal", *THERMAL])]
    g = g.assign(mwe=g["capacity_mw"].where(g["delta"] >= cut, 0.0))
    keys = ["group", "fleet", "scenario", "model"]
    r = g.groupby(keys).agg(mw=("capacity_mw", "sum"), mwe=("mwe", "sum"),
                            n_units=("uid", "nunique")).reset_index()
    r["gw_total"], r["gw_exp"] = r["mw"] / 1000.0, r["mwe"] / 1000.0
    r["pct"] = 100.0 * r["mwe"] / r["mw"]
    return r


def main():
    paths, params = load_paths(), load_params()
    cfg = params["review_d6_d8_heat"]["value"]
    temps, cuts = cfg["tx_thresholds_c"], cfg["delta_cuts_days"]
    proc, tab = Path(paths["processed_dir"]), Path(paths["outputs_tables_dir"])
    cache = Path(paths["tmp_dir"]) / "review_d6_cache"
    cache.mkdir(parents=True, exist_ok=True)
    cnt = build_counts(Path(paths["raw_dir"]), proc, cache, cfg, temps)
    gate_indices(cnt, proc)
    units, pc = unit_table(proc)
    rows = []
    for t in temps:
        ix = cnt[cnt["temp"] == float(t)]
        cv = hl.cell_values(ix)
        d = hl.unit_values(units, pc, cv)
        for cut in cuts:
            r = exposure_by_gcm(d, cut)
            if t == 35 and cut == 30:
                ref = pd.read_csv(tab / "w3_heat_curves_by_gcm.csv")
                ref = ref[ref["threshold"] == 30][["group", "fleet", "scenario", "model", "gw_total", "pct_gw"]]
                m = r.merge(ref, on=["group", "fleet", "scenario", "model"], how="inner")
                dd = max(float((m["pct"] - m["pct_gw"]).abs().max()),
                         float((m["gw_total_x"] - m["gw_total_y"]).abs().max()))
                log(f"gate 2: {len(m)} of {len(r)} rows matched w3_heat_curves_by_gcm, max |diff| {dd:.1e}")
                assert len(m) == len(r) and dd < 1e-6, "35 C / 30 days differs from w3_heat_curves_by_gcm"
            s = r.groupby(["group", "fleet", "scenario"]).agg(
                n_gcm=("model", "nunique"), n_units=("n_units", "first"), gw_total=("gw_total", "first"),
                gw_exp_min=("gw_exp", "min"), gw_exp_median=("gw_exp", "median"), gw_exp_max=("gw_exp", "max"),
                pct_min=("pct", "min"), pct_median=("pct", "median"), pct_max=("pct", "max")).reset_index()
            s.insert(0, "delta_cut_days", cut)
            s.insert(0, "tx_threshold_c", t)
            rows.append(s)
        base = cv.groupby("model")["base"].median()
        log(f"T={t}: median baseline days/yr over cells per GCM {base.round(1).to_dict()}")
    out = pd.concat(rows, ignore_index=True)
    p = write_review_table(out, "d6_d8_heat_thresholds", paths)
    log(f"written {p} ({len(out)} rows)")
    sel = out[(out["group"] == "all_thermal") & (out["scenario"] == "ssp370")]
    print(sel.pivot_table(index=["fleet", "delta_cut_days"], columns="tx_threshold_c", values="pct_median").round(1).to_string())


if __name__ == "__main__":
    sys.exit(main())
