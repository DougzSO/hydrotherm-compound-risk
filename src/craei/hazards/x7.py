"""Helpers of the x7 phase: low-flow trigger for water-cooled thermal plants (D181, D183, D189).

Pure functions: the P10 of each calendar month with linear interpolation (type 7), the strict trigger, the 3 x 3 snap,
the neighbourhood indices, the monthly fraction under the trigger, the block bootstrap with independent baseline and
future indices, the digest of the pre-registered settings, and the dis path reader with the `soc_variant` parameter (B5).
The consistent variant reads only a set that carries COMPLETE.json and verifies the sha256 of every file it opens.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from craei.exposure import hedge

PRERUN_KEYS = ["x7_scope", "x7_trigger", "x7_trigger_quantile", "x7_quantile_method", "x7_periods", "x7_delta_pct", "x7_aggregation",
               "x7_n_boot", "x7_block_months", "x7_ci_level", "x7_seed_prefix", "x7_soc_variant", "x7_soc_consistent_models", "x7_coast"]
SOC_DEFAULT, SOC_CONSISTENT = "default", "consistent"
SET_NAME = "b1_hist2015soc"


# ---- trigger --------------------------------------------------------------------------------------------
def p10_by_month(x: np.ndarray, months: np.ndarray, q: float = 0.10, method: str = "linear") -> np.ndarray:
    """(12, ...) quantile q of the baseline values of each calendar month; `x` has time on axis 0, `months` in 1..12."""
    out = np.empty((12,) + x.shape[1:])
    for m in range(1, 13):
        out[m - 1] = np.quantile(x[months == m], q, axis=0, method=method)
    return out


def trigger(x: np.ndarray, months: np.ndarray, p10: np.ndarray) -> np.ndarray:
    """True where the discharge is strictly below the P10 of its calendar month (equal to the P10 does not fire; a P10 of
    zero never fires because discharge is not negative)."""
    return x < p10[months - 1]


def fraction_under_trigger(trig: np.ndarray, cap_gw: np.ndarray) -> tuple[np.ndarray, float]:
    """(GW under the trigger per month, fleet GW) for a (time, plants) boolean trigger and the capacity of each plant."""
    return trig.astype(float) @ cap_gw, float(cap_gw.sum())


def derate_gw(gw_under_trigger, delta_pct: float):
    """Derating by the scaling delta (D189 H4): delta/100 x GW under the trigger; an envelope, never a forecast."""
    return np.asarray(gw_under_trigger, dtype=float) * (float(delta_pct) / 100.0)


# ---- snap -----------------------------------------------------------------------------------------------
def neighbours(ilat: int, ilon: int, nlat: int, nlon: int, window: int = 3) -> list[tuple[int, int]]:
    """Grid cells of the window centred on (ilat, ilon), inside the grid, in latitude-then-longitude scan order."""
    r = window // 2
    return [(a, b) for a in range(ilat - r, ilat + r + 1) for b in range(ilon - r, ilon + r + 1) if 0 <= a < nlat and 0 <= b < nlon]


def snap_choice(mean_dis: np.ndarray, cells: list[tuple[int, int]]) -> tuple[int, int] | None:
    """Cell of `cells` with the largest mean baseline discharge (first one on ties); None if every mean is NaN."""
    vals = np.array([mean_dis[a, b] for a, b in cells], dtype=float)
    if np.isnan(vals).all():
        return None
    return cells[int(np.nanargmax(vals))]


# ---- bootstrap (H6) -------------------------------------------------------------------------------------
def bootstrap_means(base: np.ndarray, fut: np.ndarray, n_boot: int, block: int, rng, level: float = 95.0) -> dict:
    """Mean of the baseline, of the future and their difference, each with its percentile interval.

    Independent block indices for the two periods (different years, no pairing): the baseline indices are drawn first
    and the future indices next from the same generator.
    """
    ib = hedge.mbb_indices(len(base), block, n_boot, rng)
    iff = hedge.mbb_indices(len(fut), block, n_boot, rng)
    mb, mf = base[ib].mean(1), fut[iff].mean(1)
    out = {}
    for k, pt, dist in (("baseline", base.mean(), mb), ("future", fut.mean(), mf), ("diff", fut.mean() - base.mean(), mf - mb)):
        lo, hi = hedge.percentile_ci(dist, level)
        out[k] = (float(pt), lo, hi)
    return out


# ---- pre-registration digest (G8) -----------------------------------------------------------------------
def prerun_digest(params: dict) -> str:
    payload = {k: params[k]["value"] for k in PRERUN_KEYS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


# ---- reading with the socio-economic variant (H7, B5) ---------------------------------------------------
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


_VERIFIED: dict[str, str] = {}


def consistent_historical_path(isimip_root: Path, wmodel: str, gcm: str, var: str = "dis") -> Path:
    """Historical 2015soc file of CRAEI_isimip for a water model and GCM, read only if the set has COMPLETE.json and the
    sha256 of the file equals the one recorded there (checked once per file per process)."""
    comp = Path(isimip_root) / "_sets" / SET_NAME / "COMPLETE.json"
    if not comp.exists():
        raise FileNotFoundError(f"{comp} is missing: the set is not complete and is not read")
    rec = json.loads(comp.read_text(encoding="utf-8"))["files"]
    stem = f"{wmodel}_{gcm}_w5e5_historical_2015soc_default_{var}_"
    keys = [k for k in rec if Path(k).name.startswith(stem)]
    if len(keys) != 1:
        raise FileNotFoundError(f"{wmodel}/{gcm}/{var}: {len(keys)} files in COMPLETE.json")
    p = Path(isimip_root) / keys[0]
    if str(p) not in _VERIFIED:
        sha = _sha256(p)
        if sha != rec[keys[0]]["sha256"]:
            raise ValueError(f"sha256 of {p.name} differs from COMPLETE.json")
        _VERIFIED[str(p)] = sha
    return p


def dis_path(raw: Path, isimip_root: Path, wmodel: str, gcm: str, scenario: str, soc_variant: str = SOC_DEFAULT,
             consistent_models=()) -> Path:
    """File of `dis` of a member and scenario. default: the isimip3b_water tree of raw_dir (the list of the audit);
    consistent: the historical 2015soc of CRAEI_isimip for the 3 models, the SSP files of raw_dir (2015soc) otherwise."""
    if soc_variant == SOC_CONSISTENT:
        if wmodel not in consistent_models:
            raise ValueError(f"{wmodel} has no 2015soc historical file: the consistent variant has 3 water models")
        if scenario == "historical":
            return consistent_historical_path(isimip_root, wmodel, gcm, "dis")
    elif soc_variant != SOC_DEFAULT:
        raise ValueError(f"unknown soc_variant {soc_variant!r}")
    files = sorted((Path(raw) / "climate" / "isimip3b_water" / wmodel / gcm / scenario / "dis").glob("*.nc"))
    if len(files) != 1:
        raise FileNotFoundError(f"{wmodel}/{gcm}/{scenario}/dis: {len(files)} files")
    return files[0]
