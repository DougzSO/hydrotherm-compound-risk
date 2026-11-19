"""X1: Penman-Monteith over Hargreaves-Samani ratio by month and region, baseline 1985-2014 (D176, X1_AUDIT; D200 E29).

Producer of the input of gate G2 of x1_gates.py (before: a scratch script outside the repository). W5E5 rsds, sfcWind and hurs
are absent, so the ISIMIP3b GCM historical series (bias-adjusted to W5E5) stand in. For the 5 GCMs, the cells of the Brazil plants
(plant cells and catchment cells) and z = 0, 500 and 1,000 m, it writes `x1_pm_hs_<gcm>.pkl` (one row per month, z and cell)
into x_dir. Nothing is read from outside the roots of the run: inventory from processed_dir, geometry from the geo root, climate
from raw_dir. The values are those of the original scratch run (same arithmetic, same cells).
"""

import argparse
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr

from craei import storage
from craei.config import CONFIG_DIR, load_datasets, load_paths
from craei.geo.state_assignment import add_macro_region, assign_state
from craei.hazards import pet as P

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w3h_state_coexposure import load_macro_map  # noqa: E402

Z = [0, 500, 1000]
BASELINE = ("1985-01-01", "2014-12-31")


def e0(t):
    return 0.6108 * np.exp(17.27 * t / (t + 237.3))


def fleet_cells(proc: Path, geo: Path) -> pd.DataFrame:
    """Cells of the Brazil plants (plant cells first, then catchment cells) with the macro region of their state."""
    plants = pd.read_parquet(proc / "plants.parquet")
    pc = pd.read_parquet(proc / "plant_cell.parquet")
    cw = pd.read_parquet(proc / "catchment_weights.parquet")
    bra = plants[plants.country == "BRA"]
    c1 = pc[pc.plant_uid.isin(bra.plant_uid)][["cell_lat", "cell_lon"]].drop_duplicates()
    c2 = cw[cw.plant_uid.isin(bra.plant_uid)][["cell_lat", "cell_lon"]].drop_duplicates()
    cells = pd.concat([c1, c2]).drop_duplicates().reset_index(drop=True)
    cells["plant_cell"] = cells.set_index(["cell_lat", "cell_lon"]).index.isin(c1.set_index(["cell_lat", "cell_lon"]).index)
    cells["uid"] = np.arange(len(cells))
    admin1 = gpd.read_file(geo / "natural_earth_brazil.gpkg", layer="brazil_admin1")
    a = assign_state(cells.rename(columns={"cell_lat": "lat", "cell_lon": "lon"})[["uid", "lat", "lon"]], admin1, lat_col="lat", lon_col="lon", uid_col="uid")
    a = add_macro_region(a, load_macro_map(CONFIG_DIR), postal_col="state_postal")
    return cells.merge(a[["uid", "macro_region"]], on="uid")


def load(raw_climate: Path, var: str, gcm: str, la, lo):
    if var in ("tasmax", "tasmin"):
        fs = [raw_climate / gcm / "historical" / var / f"{gcm}_historical_{var}_BRA.nc"]
    else:
        fs = sorted((raw_climate / gcm / "historical" / var).glob("*.nc"))
    parts = []
    for f in fs:
        ds = xr.open_dataset(f)
        parts.append(ds[var].sel(time=slice(*BASELINE)).load().sel(lat=la, lon=lo, method="nearest"))
        ds.close()
    return xr.concat(parts, "time")


def pm(tx, tn, rs, ws, rh, lat, doy, z):
    tx, tn = tx - 273.15, tn - 273.15
    tn = np.minimum(tn, tx)
    tm = (tx + tn) / 2
    es = (e0(tx) + e0(tn)) / 2
    ea = rh / 100 * es
    Pk = 101.3 * ((293 - 0.0065 * z) / 293) ** 5.26
    g = 0.000665 * Pk
    d = 4098 * e0(tm) / (tm + 237.3) ** 2
    ra = P.extraterrestrial_radiation(lat, doy)
    rso = (0.75 + 2e-5 * z) * ra
    rsr = np.clip(rs / np.maximum(rso, 1e-6), 0, 1)
    rnl = 4.903e-9 * (((tx + 273.16) ** 4 + (tn + 273.16) ** 4) / 2) * (0.34 - 0.14 * np.sqrt(np.maximum(ea, 0))) * (1.35 * rsr - 0.35)
    rn = 0.77 * rs - rnl
    u2 = ws * 4.87 / np.log(67.8 * 10 - 5.42)
    eto = (0.408 * d * rn + g * 900 / (tm + 273) * u2 * (es - ea)) / (d + g * (1 + 0.34 * u2))
    return np.clip(eto, 0, None)


def one_gcm(gcm: str, cells: pd.DataFrame, raw_climate: Path, log=print) -> pd.DataFrame:
    t0 = time.time()
    la = xr.DataArray(cells.cell_lat.values, dims="c")
    lo = xr.DataArray(cells.cell_lon.values, dims="c")
    tx, tn, rs, ws, rh = (load(raw_climate, v, gcm, la, lo) for v in ("tasmax", "tasmin", "rsds", "sfcwind", "hurs"))
    tn, rs, ws, rh = [v.reindex(time=tx.time) for v in (tn, rs, ws, rh)]
    n_nan = int(np.isnan(rs.values).sum() + np.isnan(ws.values).sum() + np.isnan(rh.values).sum() + np.isnan(tn.values).sum() + np.isnan(tx.values).sum())
    t = pd.DatetimeIndex(tx.time.values)
    mon, doy_all = t.month.values, t.dayofyear.values
    txv, tnv, rsv, wsv, rhv = (v.values.astype("float32") for v in (tx, tn, rs, ws, rh))
    del tx, tn, rs, ws, rh
    log(f"{gcm}: {len(t)} days; nan inputs {n_nan}; loaded {time.time() - t0:.0f}s")
    rows = []
    lat = cells.cell_lat.values[None, :]
    for m in range(1, 13):
        sel = np.where(mon == m)[0]
        doy = doy_all[sel][:, None]
        txm, tnm, rsm = txv[sel].astype(float), tnv[sel].astype(float), rsv[sel].astype(float) * 0.0864
        wsm, rhm = wsv[sel].astype(float), rhv[sel].astype(float)
        hs = np.clip(P.hargreaves_pet(txm - 273.15, np.minimum(tnm - 273.15, txm - 273.15), P.extraterrestrial_radiation(lat, doy)), 0, None)
        for z in Z:
            pmv = pm(txm, tnm, rsm, wsm, rhm, lat, doy, z)
            rows.append(pd.DataFrame({"gcm": gcm, "z": z, "month": m, "cell": np.arange(len(cells)), "pm": pmv.sum(0) / 30.0, "hs": hs.sum(0) / 30.0}))
    d = pd.concat(rows).merge(cells[["uid", "macro_region", "plant_cell"]], left_on="cell", right_on="uid")
    log(f"{gcm}: {len(d)} rows; {time.time() - t0:.0f}s")
    return d


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-x", default=None, help="directory of the pickles (default: x_dir)")
    args = ap.parse_args()
    paths = load_paths()
    out = Path(args.out_x or paths["x_dir"])
    storage.assert_heavy_path(out)
    out.mkdir(parents=True, exist_ok=True)
    cells = fleet_cells(Path(paths["processed_dir"]), Path(paths["data_root"]) / "external" / "geo")
    print(f"cells {len(cells)}; plant cells {int(cells.plant_cell.sum())}; regions {cells.macro_region.value_counts().to_dict()}")
    raw_climate = Path(paths["raw_dir"]) / "climate" / "isimip3b"
    for gcm in load_datasets()["models"]:
        d = one_gcm(gcm, cells, raw_climate)
        d.to_pickle(storage.assert_heavy_path(out / f"x1_pm_hs_{gcm}.pkl"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
