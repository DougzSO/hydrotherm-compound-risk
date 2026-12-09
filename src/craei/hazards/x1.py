"""Helpers of the x1 phase: SPEI-PM, SPI-12 and SRI-12 (D176; docs/extension/X1_AUDIT.md).

Dense daily loading of the cropped ISIMIP3b files, monthly Penman-Monteith aggregation, the qtot
conversion to mm per month with the calendar of each water model, the basin aggregator of the SRI
(area-weighted mean over valid cells), the 12-month standardization shared with SPI-12 and the cache
signature of D174. The index fits are the ones of `craei.hazards.spei`; nothing there is changed.
"""

from __future__ import annotations

import calendar as _calendar
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from craei.hazards import pet, spei

NOLEAP_MONTH_DAYS = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
SECONDS_PER_DAY = 86400.0


# ---- time ---------------------------------------------------------------------------------------------
def month_seconds(year: int, month: int, calendar: str) -> float:
    """Seconds in `month` of `year` in the CF `calendar` of the model (kg m-2 s-1 -> mm per month).

    `standard` and `proleptic_gregorian` follow the Gregorian leap rule (the models' years are all
    after 1582); `365_day` / `noleap` never has a 29 February; `360_day` has 30-day months.
    """
    if calendar in ("standard", "gregorian", "proleptic_gregorian"):
        days = _calendar.monthrange(int(year), int(month))[1]
    elif calendar in ("365_day", "noleap"):
        days = NOLEAP_MONTH_DAYS[int(month) - 1]
    elif calendar == "360_day":
        days = 30
    else:
        raise ValueError(f"unsupported calendar {calendar!r}")
    return days * SECONDS_PER_DAY


def year_month_mask(years: np.ndarray, months: np.ndarray, first_year: int, last_year: int) -> np.ndarray:
    """Rows whose year is in [first_year, last_year], by integer year (independent of the calendar type)."""
    years = np.asarray(years)
    return (years >= first_year) & (years <= last_year)


def qtot_to_mm_per_month(q_flux: np.ndarray, years: np.ndarray, months: np.ndarray, calendar: str) -> np.ndarray:
    """qtot (kg m-2 s-1, shape (time, ...)) to mm per month: 1 kg m-2 of water is 1 mm."""
    seconds = np.array([month_seconds(y, m, calendar) for y, m in zip(years, months)])
    return np.asarray(q_flux, dtype=float) * seconds.reshape((-1,) + (1,) * (np.ndim(q_flux) - 1))


# ---- basin aggregation of the SRI (V5e) ------------------------------------------------------------------
def basin_mean(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Area-weighted mean over valid cells with the weights renormalized, per basin and time step.

    `values` (time, cells) may hold NaN; `weights` (basins, cells) are the `catchment_weights`. A NaN cell
    drops out of both the sum and the weight total; a basin whose cells are all NaN gets NaN (the plant is
    then excluded, not imputed).
    """
    values = np.asarray(values, dtype=float)
    valid = np.isfinite(values)
    num = np.where(valid, values, 0.0) @ weights.T
    den = valid.astype(float) @ weights.T
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(den > 1e-12, num / den, np.nan)
    return out


# ---- dense daily loading --------------------------------------------------------------------------------
def load_dense(files: list[Path], var: str, lat: np.ndarray, lon: np.ndarray, first_year: int, last_year: int):
    """(time index, float32 array (time, cells)) of `var` for the listed files, years first_year..last_year.

    The whole 81 x 81 grid of each file is read before the cells are picked: a point selection on the lazy
    file is orders of magnitude slower (one-day chunks).
    """
    la, lo = xr.DataArray(lat, dims="c"), xr.DataArray(lon, dims="c")
    times, parts = [], []
    for f in files:
        with xr.open_dataset(f) as ds:
            da = ds[var].sel(time=slice(f"{first_year}-01-01", f"{last_year}-12-31"))
            if da.sizes["time"] == 0:
                continue
            sel = da.load().sel(lat=la, lon=lo, method="nearest")
            times.append(pd.DatetimeIndex(sel["time"].values))
            parts.append(sel.values.astype("float32"))
    if not parts:
        raise FileNotFoundError(f"no {var} data in {first_year}-{last_year} among {len(files)} files")
    index = times[0].append(list(times[1:]))
    return index, np.concatenate(parts, axis=0)


def monthly_pm_pet(index: pd.DatetimeIndex, tx_k, tn_k, rsds, sfcwind, hurs, lat: np.ndarray, pm: dict):
    """(month starts, monthly PM ETo (months, cells) in mm) from daily float32 inputs; one year at a time.

    `tx_k`, `tn_k` in K, `rsds` in W m-2, `sfcwind` in m s-1, `hurs` in %. `pm` holds altitude_m,
    wind_height_m, albedo and soil_heat_flux_mj (config/params.yaml).
    """
    months, rows = [], []
    for year in sorted(set(index.year)):
        sel = np.where(index.year == year)[0]
        t = index[sel]
        doy = t.dayofyear.values[:, None]
        ra = pet.extraterrestrial_radiation(lat[None, :], doy)
        tx = tx_k[sel].astype(float) - pet.KELVIN_OFFSET_C
        tn = tn_k[sel].astype(float) - pet.KELVIN_OFFSET_C
        eto = pet.penman_monteith_pet(
            tx, tn, rsds[sel].astype(float) * pet.RSDS_W_M2_TO_MJ_M2_D, sfcwind[sel].astype(float),
            hurs[sel].astype(float), ra, **pm,
        )
        ym = t.month.values
        for m in range(1, 13):
            if (ym == m).any():
                months.append(pd.Timestamp(year=int(year), month=m, day=1))
                rows.append(eto[ym == m].sum(axis=0))
    return pd.DatetimeIndex(months), np.vstack(rows)


# ---- standardization --------------------------------------------------------------------------------------
def standardize_12m(monthly: pd.DataFrame, value_col: str, group_cols: list[str], fit_fn, clip_bound: float, out_col: str, calendar: bool = False):
    """12-month accumulation, single baseline fit per series (1985-2014) and standardization.

    The same steps as `scripts/08_spei.py` (`_fit_and_standardize`, fit_kind="single"). `monthly` carries
    `group_cols`, scenario, period, month and `value_col`. `calendar=True` accumulates over the calendar across `period` labels
    (`spei.accumulate_calendar`, series observed in disjoint blocks, D235). Returns (frame with the accumulation, the index
    and the fitted distribution name; per-series fit summary).
    """
    acc_fn = spei.accumulate_calendar if calendar else spei.accumulate
    acc = acc_fn(monthly[[*group_cols, "scenario", "period", "month", value_col]], 12, value_col)
    acc_col = f"{value_col}_acc12"
    baseline = acc[(acc["period"] == "baseline") & (acc["month"] >= f"{spei.BASELINE_START_YEAR}-01-01")]
    fitted = spei.fit_baseline_single(baseline, acc_col, group_cols, fit_fn)
    out = spei.standardize(acc, acc_col, fitted, group_cols, clip_bound, out_col)
    return out, spei.fit_failure_summary(fitted, group_cols)


def baseline_zero_counts(acc: pd.DataFrame, acc_col: str, group_cols: list[str]) -> pd.DataFrame:
    """Per series: valid baseline accumulations and how many are exactly zero (read before choosing the fit)."""
    base = acc[(acc["period"] == "baseline") & (acc["month"] >= f"{spei.BASELINE_START_YEAR}-01-01")]
    base = base.dropna(subset=[acc_col])
    return base.groupby(group_cols, as_index=False).agg(
        n_valid=(acc_col, "size"), n_zero=(acc_col, lambda s: int((s == 0).sum()))
    )


# ---- cache signature (D174) -------------------------------------------------------------------------------
def signature(keys: list[str], inputs: list[str], settings: dict, n_rows: int) -> dict:
    """Identity of a cache: pool size, sha256 of the sorted keys, of the input list and of the settings."""
    digest = lambda items: hashlib.sha256("\n".join(sorted(items)).encode("utf-8")).hexdigest()  # noqa: E731
    return {
        "pool_n": int(len(keys)),
        "pool_keys_sha256": digest(keys),
        "inputs_sha256": digest(inputs),
        "settings_sha256": digest([f"{k}={settings[k]}" for k in settings]),
        "n_rows": int(n_rows),
    }


def cache_mismatch(z, sig: dict) -> list[str]:
    """Names of the signature fields in which the cached .npz differs from `sig` (empty = valid)."""
    return [k for k, v in sig.items() if k not in z.files or z[k].item() != v]
