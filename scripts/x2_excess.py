"""X2, step 1: monthly mean of max(0, T - T_ref) per GCM, scenario, thermal cell and month (D179, D182).

T is tasmax (main) and Tmean = (tasmax + tasmin) / 2 (sensitivity), in degrees C. The quantity does not depend on the
range of `a`, so the range is applied later (x2_derate.py) and never enters the cache. The largest daily excess of each
cell is kept for gate G3 (the cap of 100% must never act). The cache (tmp_dir/x2_cache, one .npz per GCM and scenario)
carries the signature of D174 (cell keys, input files with size, settings) and a divergent cache is refused and rebuilt.
Output (heavy, x_dir): x2_excess.parquet. No random numbers are drawn.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from craei import storage
from craei.config import load_datasets, load_params, load_paths
from craei.hazards import x1, x2
from craei.hazards.loading import download_years_span

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x2_common as common  # noqa: E402

CACHE_VERSION = 1


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def one(raw, cache_dir, gcm, scenario, cells, years, t_ref):
    base = raw / "climate" / "isimip3b" / gcm / scenario
    files = {v: base / v / f"{gcm}_{scenario}_{v}_{common.COUNTRY}.nc" for v in ("tasmax", "tasmin")}
    listing = [f"{v}|{p.name}|{p.stat().st_size}" for v, p in files.items()]
    keys = [f"{a}|{b}" for a, b in zip(cells["cell_lat"], cells["cell_lon"])]
    sig = x1.signature(keys, listing, {"t_ref": t_ref, "years": years, "version": CACHE_VERSION}, n_rows=0)
    cache = cache_dir / f"x2_{gcm}_{scenario}.npz"
    if cache.exists():
        z = np.load(cache)
        bad = x1.cache_mismatch(z, sig)
        if not bad:
            log(f"  {gcm}/{scenario}: loaded {cache.name}")
            return {k: z[k] for k in ("months", "ex_tasmax", "ex_tmean", "max_tasmax", "max_tmean")}
        log(f"  {gcm}/{scenario}: cache {cache.name} refused (differs in {', '.join(bad)}); regenerating")
    lat, lon = cells["cell_lat"].to_numpy(), cells["cell_lon"].to_numpy()
    idx_x, tx = x1.load_dense([files["tasmax"]], "tasmax", lat, lon, *years)
    idx_n, tn = x1.load_dense([files["tasmin"]], "tasmin", lat, lon, *years)
    if not idx_x.equals(idx_n):
        raise ValueError(f"{gcm}/{scenario}: tasmax and tasmin time axes differ")
    if np.isnan(tx).any() or np.isnan(tn).any():
        raise ValueError(f"{gcm}/{scenario}: NaN in tasmax or tasmin")
    tx_c = tx.astype(float) - x2.KELVIN_OFFSET_C
    tm_c = (tx.astype(float) + tn.astype(float)) / 2.0 - x2.KELVIN_OFFSET_C
    exx, exm = x2.excess_c(tx_c, t_ref), x2.excess_c(tm_c, t_ref)
    months, mx = x2.monthly_mean(idx_x, exx)
    _, mm = x2.monthly_mean(idx_x, exm)
    out = {"months": months.values.astype("datetime64[ns]"), "ex_tasmax": mx, "ex_tmean": mm,
           "max_tasmax": exx.max(axis=0), "max_tmean": exm.max(axis=0)}
    storage.assert_heavy_path(cache)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **out, **sig)
    return out


def main():
    paths, params, datasets = load_paths(), load_params(), load_datasets()
    raw, x_dir = Path(paths["raw_dir"]), Path(paths["x_dir"])
    cache_dir = Path(paths["tmp_dir"]) / "x2_cache"
    t_ref = float(params["x2_t_ref_c"]["value"])
    storage.assert_heavy_path(x_dir)
    x_dir.mkdir(parents=True, exist_ok=True)
    units = common.load_units()
    cells = units.drop_duplicates("cell_id")[["cell_lat", "cell_lon", "cell_id"]].sort_values("cell_id").reset_index(drop=True)
    log(f"{len(units)} operating thermal units, {len(cells)} cells, T_ref {t_ref}")
    parts, maxima = [], []
    for gcm in datasets["models"]:
        for scenario in datasets["scenarios"]:
            r = one(raw, cache_dir, gcm, scenario, cells, download_years_span(scenario, datasets), t_ref)
            months = pd.DatetimeIndex(r["months"])
            parts.append(pd.DataFrame({
                "gcm": gcm, "scenario": scenario,
                "cell_id": np.tile(cells["cell_id"].to_numpy(), len(months)),
                "month": np.repeat(months.values, len(cells)),
                "excess_tasmax_c": r["ex_tasmax"].ravel(), "excess_tmean_c": r["ex_tmean"].ravel()}))
            maxima.append(pd.DataFrame({"gcm": gcm, "scenario": scenario, "cell_id": cells["cell_id"],
                                        "max_daily_excess_tasmax_c": r["max_tasmax"], "max_daily_excess_tmean_c": r["max_tmean"]}))
    out = pd.concat(parts, ignore_index=True)
    out["month"] = out["month"].astype("datetime64[ms]")
    out.to_parquet(storage.assert_heavy_path(x_dir / "x2_excess.parquet"), index=False)
    pd.concat(maxima, ignore_index=True).to_parquet(storage.assert_heavy_path(x_dir / "x2_excess_max_daily.parquet"), index=False)
    log(f"wrote x2_excess.parquet ({len(out)} rows)")


if __name__ == "__main__":
    main()
