"""Helpers of the x6 phase: ENA emulator E3 and its out-of-sample validation (D180, D183, D187).

Pure functions: cell area, runoff flux to volume flow, sums over cell sets, calendar-month climatology, the OLS fit of
a + b x R, the metrics (Pearson r of the anomalies, PBIAS, NSE) and the gate verdict, the block bootstrap of r, the digest
of the pre-registered thresholds and form, and the qtot path reader with the `soc_variant` parameter (D187 Z9).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from craei.exposure import hedge

WATER_MODELS = ["cwatm", "h08", "miroc-integ-land", "watergap2-2e"]
SUBSYSTEMS = ["SE", "S", "NE", "N"]  # ONS ids; SE is the SE/CO of D180
VARIANTS = {0: "primary", 1: "e1_dis", 2: "no_itaipu", 3: "macro_region"}
SOC_DEFAULT = "default"
PRERUN_KEYS = ["x6_r_min", "x6_pbias_max_pct", "x6_nse_min", "x6_grid_r", "x6_grid_pbias_pct", "x6_grid_nse", "x6_halves",
               "x6_min_models_secoc", "x6_form", "x6_n_boot", "x6_block_months", "x6_seed_prefix", "x6_periods"]


# ---- geometry and units ---------------------------------------------------------------------------------
def cell_area_m2(lat_center, dlat_deg: float, dlon_deg: float, radius_m: float) -> np.ndarray:
    """Area (m2) of a lat-lon cell on the sphere: R^2 x dlon(rad) x (sin(lat_n) - sin(lat_s))."""
    lat = np.deg2rad(np.asarray(lat_center, dtype=float))
    half = np.deg2rad(dlat_deg) / 2.0
    return radius_m ** 2 * np.deg2rad(dlon_deg) * (np.sin(lat + half) - np.sin(lat - half))


def flux_to_m3s(flux_kg_m2_s, area_m2, density_kg_m3: float = 1000.0):
    """Runoff flux (kg m-2 s-1) over a cell of `area_m2` as volume flow (m3 s-1)."""
    return np.asarray(flux_kg_m2_s, dtype=float) * np.asarray(area_m2, dtype=float) / density_kg_m3


def sum_over_sets(flux: np.ndarray, area_m2: np.ndarray, membership: np.ndarray, density_kg_m3: float = 1000.0) -> np.ndarray:
    """(time, sets) volume flow in m3 s-1.

    `flux` (time, cells) in kg m-2 s-1, `area_m2` (cells), `membership` (cells, sets) of 0/1: each cell counts once in a set.
    A cell with NaN at a time step drops out of the sum at that step (the cells with NaN are all-NaN in the audit).
    """
    f = np.where(np.isfinite(flux), flux, 0.0)
    w = membership.astype(float) * (np.asarray(area_m2, dtype=float)[:, None] / density_kg_m3)
    return f @ w


# ---- climatology, fit and metrics ---------------------------------------------------------------------------
def calendar_climatology(values: np.ndarray, months: np.ndarray, use: np.ndarray):
    """(mean[1..12], sd[1..12], ddof 1) of each calendar month over the rows with `use` True; index 0 is month 1."""
    mean, sd = np.full(12, np.nan), np.full(12, np.nan)
    for m in range(1, 13):
        v = values[use & (months == m)]
        if v.size > 1:
            mean[m - 1], sd[m - 1] = v.mean(), v.std(ddof=1)
    return mean, sd


def standardize(values: np.ndarray, months: np.ndarray, mean: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """(value - mean of the calendar month) / sd of the calendar month, NaN where the sd is 0 or undefined."""
    s = sd[months - 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(s > 0, (values - mean[months - 1]) / s, np.nan)


def fit_ols(x: np.ndarray, y: np.ndarray):
    """(a, b) of y = a + b x by ordinary least squares (closed form, deterministic)."""
    xm, ym = x.mean(), y.mean()
    sxx = float(((x - xm) ** 2).sum())
    b = float(((x - xm) * (y - ym)).sum()) / sxx
    return float(ym - b * xm), b


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def pbias(obs: np.ndarray, sim: np.ndarray) -> float:
    """100 x sum(obs - sim) / sum(obs) (positive: the simulation underestimates), [MORIASI2007]."""
    return float(100.0 * (obs - sim).sum() / obs.sum())


def nse(obs: np.ndarray, sim: np.ndarray) -> float:
    """1 - sum((obs - sim)^2) / sum((obs - mean(obs))^2), the mean of the observed series of the same window."""
    den = float(((obs - obs.mean()) ** 2).sum())
    return float(1.0 - ((obs - sim) ** 2).sum() / den) if den > 0 else float("nan")


def evaluate(obs: np.ndarray, r_series: np.ndarray, months: np.ndarray, fit: np.ndarray, test: np.ndarray) -> dict:
    """Fit on `fit` rows, evaluate on `test` rows (boolean masks over the 240 months): a, b and the metrics (Z5a, Z5b, Z6c)."""
    a, b = fit_ols(r_series[fit], obs[fit])
    sim = a + b * r_series
    mo, so = calendar_climatology(obs, months, fit)
    ms, ss = calendar_climatology(sim, months, fit)
    ao, asim = standardize(obs, months, mo, so), standardize(sim, months, ms, ss)
    t = test
    return {"a": a, "b": b, "r": pearson(ao[t], asim[t]), "pbias_pct": pbias(obs[t], sim[t]), "nse": nse(obs[t], sim[t]),
            "nse_anomaly": nse(ao[t], asim[t]), "anom_obs": ao[t], "anom_sim": asim[t], "sim": sim}


def passes(r: float, pb: float, ns: float, r_min: float, pbias_max: float, nse_min: float) -> bool:
    """Gate: r >= r_min, |PBIAS| <= pbias_max, NSE > nse_min (NaN never passes)."""
    return bool(np.isfinite(r) and np.isfinite(pb) and np.isfinite(ns) and r >= r_min and abs(pb) <= pbias_max and ns > nse_min)


def bootstrap_r(anom_obs: np.ndarray, anom_sim: np.ndarray, n_boot: int, block: int, rng) -> tuple[float, float]:
    """95% percentile interval of r over moving blocks of the paired test-half anomalies."""
    idx = hedge.mbb_indices(len(anom_obs), block, n_boot, rng)
    xs, ys = anom_obs[idx], anom_sim[idx]
    xs, ys = xs - xs.mean(1, keepdims=True), ys - ys.mean(1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (xs * ys).sum(1) / np.sqrt((xs ** 2).sum(1) * (ys ** 2).sum(1))
    return hedge.percentile_ci(r)


# ---- pre-registration digest (G6) ---------------------------------------------------------------------------
def prerun_digest(params: dict) -> str:
    """sha256 of the canonical JSON of the thresholds, grid, form, definitions, protocol and seeds (x6_* keys)."""
    payload = {k: params[k]["value"] for k in PRERUN_KEYS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


# ---- reading with the socio-economic variant (Z9) -----------------------------------------------------------
def water_path(raw: Path, wmodel: str, gcm: str, scenario: str, var: str, soc_variant: str = SOC_DEFAULT) -> Path:
    """The single NetCDF of `var` for a water model, GCM and scenario in the isimip3b_water tree of `raw_dir`.

    `default` is the current content (histsoc in historical, 2015soc or 2015soc-from-histsoc in the SSPs). Another variant is
    refused here: it would live in a set under CRAEI_isimip and enter only after its COMPLETE.json exists and a command adds it.
    """
    if soc_variant != SOC_DEFAULT:
        raise ValueError(f"soc_variant {soc_variant!r} is not available to the x6 phase (only {SOC_DEFAULT!r})")
    files = sorted((raw / "climate" / "isimip3b_water" / wmodel / gcm / scenario / var).glob("*.nc"))
    if len(files) != 1:
        raise FileNotFoundError(f"{wmodel}/{gcm}/{scenario}/{var}: {len(files)} files")
    return files[0]


def obsclim_path(raw: Path, wmodel: str, var: str) -> Path:
    """The obsclim gswp3-w5e5 histsoc file of `var` (ISIMIP3a, 1901-2019) of a water model."""
    files = sorted((raw / "climate" / "isimip3a_water" / wmodel / "gswp3-w5e5" / var).glob("*.nc"))
    if len(files) != 1:
        raise FileNotFoundError(f"{wmodel}/obsclim/{var}: {len(files)} files")
    return files[0]
