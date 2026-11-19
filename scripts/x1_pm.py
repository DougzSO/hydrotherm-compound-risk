"""X1: Penman-Monteith water balance and SPEI-PM-12 for the Brazilian hydro catchments and thermal cells (D176).

Reads the ISIMIP3b GCM series bias-adjusted to W5E5 (tasmax, tasmin, rsds, sfcwind, hurs; there is no atmospheric
W5E5 in the scope, D176 a), computes daily FAO-56 Penman-Monteith ETo on the fleet cells (the cell set of
07_water_balance.py), sums it by month, and rebuilds the monthly balance D = P - PET_PM with the precipitation of
`water_balance_cell.parquet` (P is not recomputed). Hydro catchments weight-average the cells with the same weights
as the Hargreaves-Samani balance. SPEI-PM-12 uses the fit of SPEI-12 (`spei.fit_spei_distribution`, one fit per
series on 1985-2014). The Hargreaves-Samani files and `spei.parquet` are only read.

Outputs (heavy, `x_dir`): x1_wb_cell_pm_<model>.parquet, x1_wb_catchment_pm.parquet, x1_spei_pm.parquet.
Table: x1_spei_pm_fit.csv. The monthly PM arrays are cached in tmp_dir/x1_cache and a cache is reused only when its
signature (cell keys, input files, settings) matches (D174). No random numbers are drawn.
"""

import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from craei import storage
from craei.config import load_datasets, load_params, load_paths
from craei.hazards import pet, spei
from craei.hazards import x1
from craei.hazards.loading import cells_with_catchments_by_country, download_years_span

COUNTRY = "BRA"
CACHE_VERSION = 1
PM_VARS_PM = ("rsds", "sfcwind", "hurs")


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def pools(proc):
    """(all fleet cells, hydro plant ids, thermal water-dependent cell table) of the country."""
    cells = cells_with_catchments_by_country(proc)[COUNTRY].reset_index(drop=True)
    plants = pd.read_parquet(proc / "plants.parquet", columns=["plant_uid", "country", "tech_class"])
    plants = plants[plants["country"] == COUNTRY]
    hydro = sorted(plants.loc[plants["tech_class"] == "hydro", "plant_uid"])
    units = pd.read_parquet(proc / "plant_units.parquet", columns=["plant_uid", "country", "tech_class"])
    tw = units[(units["country"] == COUNTRY) & (units["tech_class"] == "thermal_water_dependent")]
    pc = pd.read_parquet(proc / "plant_cell.parquet", columns=["plant_uid", "cell_lat", "cell_lon"])
    pc = pc.drop_duplicates("plant_uid")
    pc = pc[pc["plant_uid"].isin(set(tw["plant_uid"]))].copy()
    pc["id"] = pc["cell_lat"].astype(str) + "_" + pc["cell_lon"].astype(str)
    return cells, hydro, pc.drop_duplicates("id")[["cell_lat", "cell_lon", "id"]]


def input_files(raw, model, scenario):
    base = raw / "climate" / "isimip3b" / model / scenario
    files = {v: [base / v / f"{model}_{scenario}_{v}_{COUNTRY}.nc"] for v in ("tasmax", "tasmin")}
    for v in PM_VARS_PM:
        files[v] = sorted((base / v).glob("*.nc"))
        if not files[v]:
            raise FileNotFoundError(f"{base / v}: no files")
    return files


def monthly_pm(raw, cache_dir, model, scenario, cells, years, pm):
    """(month starts, (months, cells) PM ETo) from the cache or from the daily files."""
    files = input_files(raw, model, scenario)
    listing = [f"{v}|{p.name}|{p.stat().st_size}" for v, ps in files.items() for p in ps]
    keys = [f"{a}|{b}" for a, b in zip(cells["cell_lat"], cells["cell_lon"])]
    settings = {**pm, "years": years, "version": CACHE_VERSION}
    sig = x1.signature(keys, listing, settings, n_rows=0)
    cache = cache_dir / f"pm_{model}_{scenario}.npz"
    if cache.exists():
        z = np.load(cache)
        bad = x1.cache_mismatch(z, sig)
        if not bad:
            log(f"  {model}/{scenario}: loaded {cache.name}")
            return pd.DatetimeIndex(z["months"]), z["eto"]
        log(f"  {model}/{scenario}: cache {cache.name} refused (differs in {', '.join(bad)}); regenerating")
    lat, lon = cells["cell_lat"].to_numpy(), cells["cell_lon"].to_numpy()
    data = {}
    index = None
    for v, ps in files.items():
        idx, arr = x1.load_dense(ps, v, lat, lon, *years)
        if index is None:
            index = idx
        elif not index.equals(idx):
            raise ValueError(f"{model}/{scenario}: {v} time axis differs from tasmax")
        if np.isnan(arr).any():
            raise ValueError(f"{model}/{scenario}: NaN in {v}")
        data[v] = arr
    months, eto = x1.monthly_pm_pet(index, data["tasmax"], data["tasmin"], data["rsds"], data["sfcwind"],
                                    data["hurs"], lat, pm)
    storage.assert_heavy_path(cache)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, months=months.values.astype("datetime64[ns]"), eto=eto, **sig)
    return months, eto


def main():
    paths, params, datasets = load_paths(), load_params(), load_datasets()
    proc, raw = Path(paths["processed_dir"]), Path(paths["raw_dir"])
    x_dir = Path(paths["x_dir"])
    cache_dir = Path(paths["tmp_dir"]) / "x1_cache"
    tab = Path(paths["outputs_tables_dir"])
    storage.assert_heavy_path(x_dir)
    x_dir.mkdir(parents=True, exist_ok=True)
    pm = {"altitude_m": float(params["pm_altitude_m"]["value"]),
          "wind_height_m": float(params["pm_wind_height_m"]["value"]),
          "albedo": float(params["pm_albedo"]["value"]),
          "soil_heat_flux_mj": float(params["pm_soil_heat_flux_mj_m2_d"]["value"])}
    clip = float(params["spei_clip_bound"]["value"])
    cells, hydro_ids, thermal = pools(proc)
    log(f"cells {len(cells)}, hydro plants {len(hydro_ids)}, thermal water-dependent cells {len(thermal)}, pm {pm}")
    weights = pd.read_parquet(proc / "catchment_weights.parquet")
    weights = weights[weights["plant_uid"].isin(set(hydro_ids))]

    wb_path = proc / "water_balance_cell.parquet"
    catch_parts, spei_parts, fit_rows = [], [], []
    for model in datasets["models"]:
        wb = pd.read_parquet(wb_path, filters=[("model", "=", model)], columns=[
            "cell_lat", "cell_lon", "model", "scenario", "period", "month", "P", "PET"])
        wb = wb.merge(cells, on=["cell_lat", "cell_lon"])
        frames = []
        for scenario in datasets["scenarios"]:
            years = download_years_span(scenario, datasets)
            months, eto = monthly_pm(raw, cache_dir, model, scenario, cells, years, pm)
            long = pd.DataFrame({
                "cell_lat": np.tile(cells["cell_lat"].to_numpy(), len(months)),
                "cell_lon": np.tile(cells["cell_lon"].to_numpy(), len(months)),
                "month": np.repeat(months.values, len(cells)),
                "PET_PM": eto.ravel(),
            })
            long["month"] = long["month"].astype("datetime64[ms]")
            sub = wb[wb["scenario"] == scenario]
            merged = sub.merge(long, on=["cell_lat", "cell_lon", "month"], how="inner", validate="one_to_one")
            if len(merged) != len(sub) or len(merged) != len(long):
                raise ValueError(f"{model}/{scenario}: PM grid {len(long)} rows and water balance {len(sub)} rows differ")
            frames.append(merged)
            del long, sub, merged
        cell_pm = pd.concat(frames, ignore_index=True).rename(columns={"PET": "PET_HS"})
        cell_pm["D_PM"] = cell_pm["P"] - cell_pm["PET_PM"]
        cell_pm.to_parquet(storage.assert_heavy_path(x_dir / f"x1_wb_cell_pm_{model}.parquet"), index=False)
        log(f"{model}: PM water balance {len(cell_pm)} rows written")

        # hydro catchments: weight-average of the cells, D recomputed at catchment level (as the HS balance).
        cb = cell_pm[["cell_lat", "cell_lon", "model", "scenario", "period", "month", "P", "PET_PM"]]
        cb = cb.rename(columns={"PET_PM": "PET"})
        catch = pet.catchment_water_balance(cb, weights).rename(columns={"PET": "PET_PM", "D": "D_PM"})
        catch_parts.append(catch)
        h = catch[["id", "model", "scenario", "period", "month", "D_PM"]]
        s_h, f_h = x1.standardize_12m(h, "D_PM", ["id", "model"], spei.fit_spei_distribution, clip, "SPEI_PM_12")
        s_h["scale"] = "catchment"

        # thermal water-dependent cells: cell scale, id = "lat_lon" as in spei.parquet.
        t = cell_pm.merge(thermal, on=["cell_lat", "cell_lon"])
        t = t[["id", "model", "scenario", "period", "month", "D_PM"]]
        s_t, f_t = x1.standardize_12m(t, "D_PM", ["id", "model"], spei.fit_spei_distribution, clip, "SPEI_PM_12")
        s_t["scale"] = "cell"
        keep = ["id", "model", "scenario", "period", "month", "SPEI_PM_12", "distribution", "scale"]
        spei_parts += [s_h[keep], s_t[keep]]
        fit_rows += [f_h.assign(scale="catchment"), f_t.assign(scale="cell")]
        log(f"{model}: SPEI-PM-12 {len(s_h)} hydro + {len(s_t)} thermal rows")
        del wb, frames, cell_pm, cb, catch, h, t, s_h, s_t
        gc.collect()

    catch_all = pd.concat(catch_parts, ignore_index=True)
    catch_all.to_parquet(storage.assert_heavy_path(x_dir / "x1_wb_catchment_pm.parquet"), index=False)
    out = pd.concat(spei_parts, ignore_index=True)
    out.to_parquet(storage.assert_heavy_path(x_dir / "x1_spei_pm.parquet"), index=False)
    fit = pd.concat(fit_rows, ignore_index=True)
    dist = out.dropna(subset=["SPEI_PM_12"]).groupby(["scale", "distribution"]).size().rename("n_rows").reset_index()
    summary = fit.groupby("scale").agg(n_series=("id", "size"), n_failed_months=("n_months_failed", "sum")).reset_index()
    tab.mkdir(parents=True, exist_ok=True)
    dist.merge(summary, on="scale").to_csv(tab / "x1_spei_pm_fit.csv", index=False)
    log(f"wrote x1_wb_catchment_pm ({len(catch_all)}) and x1_spei_pm ({len(out)} rows)")
    print(dist.to_string(index=False))


if __name__ == "__main__":
    main()
