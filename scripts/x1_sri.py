"""X1: SRI-12 from qtot for the Brazilian hydro catchments and thermal cells, 20 members (D176 e, f).

Members are the 5 GCMs x 4 water models (cwatm, h08, miroc-integ-land, watergap2-2e), ISIMIP3b monthly qtot.
qtot (kg m-2 s-1, per-cell flux) becomes mm per month with the seconds of each month in the calendar of the model
(`x1.qtot_to_mm_per_month`); the period is cut by integer year (baseline 1984-2014 with the extra 1984 year that feeds the
accumulation, future 2041-2070) so the time index is the one of the SPEI series. Hydro: area-weighted mean over the basin
cells with the weights of `catchment_weights.parquet`, renormalized over valid cells, the plant excluded only if every cell
is NaN (`x1.basin_mean`). Thermal: the plant cell. The 12-month accumulation is fit once per series on 1985-2014.
Before the distribution is chosen, the zeros of the baseline 12-month accumulation are counted and written to
`x1_sri_zero_counts.csv`; the fit is the gamma of SPI-12 (`spei.gamma_fit_fn`) when there is none.

Usage: python scripts/x1_sri.py [--zeros-only] [--soc-variant default|consistent] [--models a,b,c] [--out-x DIR] [--out-tables DIR]
[--prefix NAME]. Outputs: x_dir/x1_sri_<water model>.parquet and the tables x1_sri_zero_counts.csv and x1_sri_fit.csv (the defaults).
`--soc-variant consistent` (D189 H7, D191 I1) reads the historical 2015soc qtot of CRAEI_isimip (only with COMPLETE.json and a verified
sha256) and the 2015soc SSP files of raw_dir for the 3 water models that have them; the outputs then take `--prefix`. No random numbers are drawn.
"""

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from craei import storage
from craei.config import load_datasets, load_params, load_paths
from craei.hazards import spei, x1, x1b
from craei.hazards.loading import period_years  # noqa: F401  (kept for the study-period convention)
from x1_pm import COUNTRY, log, pools

WATER_MODELS = ["cwatm", "h08", "miroc-integ-land", "watergap2-2e"]


def qtot_cells(path, lat, lon, first_year, last_year):
    """(year, month, calendar, mm per month (time, cells)) of qtot at the cells for the years in range, from the file `path`."""
    with xr.open_dataset(path) as ds:
        cal = ds["time"].encoding.get("calendar") or ds["time"].attrs.get("calendar", "standard")
        years, months = ds["time"].dt.year.values, ds["time"].dt.month.values
        keep = np.where(x1.year_month_mask(years, months, first_year, last_year))[0]
        da = ds["qtot"].isel(time=keep).load().sel(
            lat=xr.DataArray(lat, dims="c"), lon=xr.DataArray(lon, dims="c"), method="nearest")
        q = da.values.astype(float)
    mm = x1.qtot_to_mm_per_month(q, years[keep], months[keep], cal)
    return years[keep], months[keep], cal, mm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zeros-only", action="store_true")
    ap.add_argument("--soc-variant", default=x1b.SOC_DEFAULT, choices=[x1b.SOC_DEFAULT, x1b.SOC_CONSISTENT])
    ap.add_argument("--models", default=",".join(WATER_MODELS))
    ap.add_argument("--out-x", default=None)
    ap.add_argument("--out-tables", default=None)
    ap.add_argument("--prefix", default="x1_sri")
    args = ap.parse_args()
    zeros_only = args.zeros_only
    models = args.models.split(",")
    paths, params, datasets = load_paths(), load_params(), load_datasets()
    proc, raw = Path(paths["processed_dir"]), Path(paths["raw_dir"])
    root = Path(paths["isimip_sets_dir"])
    consistent_models = list(params["x1b_models"]["value"])
    x_dir = Path(args.out_x) if args.out_x else Path(paths["x_dir"])
    tab = Path(args.out_tables) if args.out_tables else Path(paths["outputs_tables_dir"])
    x_dir.mkdir(parents=True, exist_ok=True)
    clip = float(params["spei_clip_bound"]["value"])
    cells, hydro_ids, thermal = pools(proc)
    lat, lon = cells["cell_lat"].to_numpy(), cells["cell_lon"].to_numpy()
    pos = {(a, b): i for i, (a, b) in enumerate(zip(lat, lon))}
    weights = pd.read_parquet(proc / "catchment_weights.parquet")
    weights = weights[weights["plant_uid"].isin(set(hydro_ids))]
    wmat = np.zeros((len(hydro_ids), len(cells)))
    hid = {h: i for i, h in enumerate(hydro_ids)}
    for p, a, b, w in zip(weights["plant_uid"], weights["cell_lat"], weights["cell_lon"], weights["weight"]):
        wmat[hid[p], pos[(a, b)]] += w
    thermal_idx = np.array([pos[(a, b)] for a, b in zip(thermal["cell_lat"], thermal["cell_lon"])])
    log(f"hydro plants {len(hydro_ids)} (weights sum min {wmat.sum(1).min():.6f} max {wmat.sum(1).max():.6f}), "
        f"thermal cells {len(thermal)}, cells {len(cells)}")

    zero_rows, fit_rows = [], []
    for wm in models:
        frames = []
        for gcm in datasets["models"]:
            for scenario in datasets["scenarios"]:
                y0, y1 = (1984, 2014) if scenario == "historical" else (2041, 2070)
                qpath = x1b.qtot_path(raw, root, wm, gcm, scenario, args.soc_variant, consistent_models)
                years, months, cal, mm = qtot_cells(qpath, lat, lon, y0, y1)
                month = pd.to_datetime({"year": years, "month": months, "day": 1}).astype("datetime64[ms]")
                period = "baseline" if scenario == "historical" else "future"
                hy = x1.basin_mean(mm, wmat)
                th = mm[:, thermal_idx]
                for scale, ids, arr in (("catchment", hydro_ids, hy), ("cell", list(thermal["id"]), th)):
                    frames.append(pd.DataFrame({
                        "id": np.tile(np.array(ids, dtype=object), len(month)),
                        "model": gcm, "water_model": wm, "scenario": scenario, "period": period,
                        "month": np.repeat(month.values, len(ids)), "qtot_mm": arr.ravel(), "scale": scale}))
                del mm, hy, th
            log(f"{wm}/{gcm}: calendar {cal}, months read")
        monthly = pd.concat(frames, ignore_index=True)
        del frames
        group = ["id", "model", "water_model"]
        for scale, part in monthly.groupby("scale", sort=False):
            part = part.drop(columns="scale")
            acc = spei.accumulate(part[[*group, "scenario", "period", "month", "qtot_mm"]], 12, "qtot_mm")
            zc = x1.baseline_zero_counts(acc, "qtot_mm_acc12", group)
            nan_series = int(part.groupby(group)["qtot_mm"].apply(lambda s: s.isna().all()).sum())
            zero_rows.append({"water_model": wm, "scale": scale, "n_series": part.groupby(group).ngroups,
                              "n_series_all_nan": nan_series, "n_series_with_valid_baseline": len(zc),
                              "n_baseline_acc12": int(zc["n_valid"].sum()), "n_zero_acc12": int(zc["n_zero"].sum()),
                              "n_series_with_zero": int((zc["n_zero"] > 0).sum())})
        log(f"{wm}: zero counts {[r for r in zero_rows if r['water_model'] == wm]}")
        if zeros_only:
            continue
        # The zeros are counted above; the choice is the gamma of SPI-12 only if no series has a zero (D176 e).
        if any(r["n_zero_acc12"] > 0 for r in zero_rows):
            raise SystemExit("zeros in the baseline 12-month accumulation: the p0 + gamma mixture of D176 e is needed")
        out_parts = []
        for scale, part in monthly.groupby("scale", sort=False):
            part = part.drop(columns="scale")
            std, fsum = x1.standardize_12m(part, "qtot_mm", group, spei.gamma_fit_fn, clip, "SRI_12")
            std["scale"] = scale
            out_parts.append(std[["id", "model", "water_model", "scenario", "period", "month", "qtot_mm",
                                  "SRI_12", "distribution", "scale"]])
            fit_rows.append(fsum.assign(scale=scale))
        res = pd.concat(out_parts, ignore_index=True)
        res.to_parquet(storage.assert_heavy_path(x_dir / f"{args.prefix}_{wm}.parquet"), index=False)
        log(f"{wm}: SRI-12 written, {len(res)} rows")
        del monthly, out_parts, res
        gc.collect()

    tab.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(zero_rows).to_csv(tab / f"{args.prefix}_zero_counts.csv", index=False)
    if not zeros_only:
        fit = pd.concat(fit_rows, ignore_index=True)
        fit.groupby(["water_model", "scale"]).agg(
            n_series=("id", "size"), n_failed_months=("n_months_failed", "sum")).reset_index().to_csv(
            tab / f"{args.prefix}_fit.csv", index=False)
    print(pd.DataFrame(zero_rows).to_string(index=False))


if __name__ == "__main__":
    main()
