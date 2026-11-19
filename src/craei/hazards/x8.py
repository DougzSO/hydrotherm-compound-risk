"""Helpers of the x8 phase: the five pre-registered sensitivities of the X7 trigger and their propagation to the X3 (D195).

Pure functions: the digest of the pre-registered settings, the rule of each sensitivity read from params.yaml, the "at or below" trigger (kept
out of src/craei/hazards/x7.py so that the X7 module and the phases that watch it do not change), the number of baseline months that must fall
under a quantile (G2), the seed of the bootstrap and the materiality criterion of the S5 (P3).
"""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np

PRERUN_KEYS = ["x8_sensitivities", "x8_quantile", "x8_materiality", "x8_p10_zero", "x8_x3_c1", "x8_seed", "x8_output"]
SENS = ["primary", "S1", "S2", "S3", "S4", "S5"]
SENS_CODE = {s: i for i, s in enumerate(SENS)}
SCEN_CODE = {"baseline": 0, "ssp126": 1, "ssp370": 2, "ssp585": 3}


def prerun_digest(params: dict) -> str:
    payload = {k: params[k]["value"] for k in PRERUN_KEYS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


def rule(params: dict, sens: str) -> dict:
    """{'q', 'le', 'snap', 'years'} of a sensitivity: quantile, True for the 'at or below' comparison, True for the 3 x 3 snap, and the years of
    the baseline used for the quantile (None = the whole 1985-2014 baseline)."""
    d = params["x8_sensitivities"]["value"][sens]
    return {"q": float(d["quantile"]), "le": d["comparison"] == "at_or_below", "snap": d["snap"] == "3x3", "years": None if d["p10_years"] is None else tuple(d["p10_years"])}


def trigger_le(x: np.ndarray, months: np.ndarray, p10: np.ndarray) -> np.ndarray:
    """True where the discharge is at or below the P10 of its calendar month; a NaN discharge or P10 never fires."""
    with np.errstate(invalid="ignore"):
        return x <= p10[months - 1]


def trigger_strict(x: np.ndarray, months: np.ndarray, p10: np.ndarray) -> np.ndarray:
    """Strictly below (the X7 rule), tolerant of NaN series (they never fire)."""
    with np.errstate(invalid="ignore"):
        return x < p10[months - 1]


def expected_below(n: int, q: float, le: bool = False) -> int:
    """Months of n baseline values (no ties, no zero) that fall under the type 7 quantile q: strictly below, or at or below."""
    idx = (n - 1) * q
    if abs(idx - round(idx)) < 1e-12:
        k = int(round(idx))
        return k + 1 if le else k
    return int(math.floor(idx)) + 1


def seed_c1(prefix, sens: str, scenario: str, gcm_index: int) -> list[int]:
    """[23, 48, 1, sensitivity, scenario, GCM]: sensitivity 0 primary and 1 to 5 for S1 to S5; scenario 0 baseline, 1 to 3 the SSPs; GCM 1 to 5."""
    return [*[int(x) for x in prefix], SENS_CODE[sens], SCEN_CODE[scenario], int(gcm_index)]


def seed_ci(prefix, sens: str, scenario: str, gcm_index: int) -> list[int]:
    """[23, 48, 2, sensitivity, scenario (1 to 3), GCM]: the bootstrap of the monthly national fraction (baseline drawn before the future)."""
    return [*[int(x) for x in prefix], SENS_CODE[sens], SCEN_CODE[scenario], int(gcm_index)]


def material(point_pp: float, lo_pp: float, hi_pp: float) -> bool:
    """P3: the S5 median increment lies outside the 95% CI of the primary increment."""
    return bool(point_pp < lo_pp or point_pp > hi_pp)
