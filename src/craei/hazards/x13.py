"""Helpers of the x13 phase: change in runoff availability in both directions (D214).

Pure functions plus the pre-run digest. The classification rules are fixed here and in config/x13.yaml before any result exists.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

PRERUN_KEYS = ["x13_variable", "x13_classes", "x13_gw", "x13_complementarity", "x13_spei_check", "x13_statistics", "x13_seeds", "x13_gates", "x13_inputs"]
CHANGE_PCT, MIN_SIGN_MEMBERS, MIN_VALID, VAR_FACTOR = 10.0, 14, 16, 1.5


def calendar_quantile(x: np.ndarray, months: np.ndarray, q: float) -> np.ndarray:
    """(12, n) linear quantile (type 7) of the (T, n) array x by calendar month."""
    return np.stack([np.quantile(x[months == m], q, axis=0, method="linear") for m in range(1, 13)])


def tail_frequencies(x: np.ndarray, months: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fractions of the months of x strictly below lo and strictly above hi (both (12, n)) of the same calendar month."""
    lo_t, hi_t = lo[months - 1], hi[months - 1]
    return (x < lo_t).mean(0), (x > hi_t).mean(0)


def classify(change: np.ndarray, mult_lo: np.ndarray, mult_hi: np.ndarray) -> dict:
    """Class of each series from the member arrays (members, series); NaN marks an invalid member.

    Returns arrays over series: n_valid, median change, n_pos, n_neg, medians of the multipliers, wetter, drier, more_variable, uncertain, below_min.
    """
    valid = ~np.isnan(change)
    n_valid = valid.sum(0)
    med = np.nanmedian(np.where(valid, change, np.nan), axis=0)
    n_pos = np.nansum(np.where(valid, change > 0, 0), axis=0)
    n_neg = np.nansum(np.where(valid, change < 0, 0), axis=0)
    m_lo = np.nanmedian(mult_lo, axis=0)
    m_hi = np.nanmedian(mult_hi, axis=0)
    below_min = n_valid < MIN_VALID
    wetter = (med >= CHANGE_PCT) & (n_pos >= MIN_SIGN_MEMBERS) & ~below_min
    drier = (med <= -CHANGE_PCT) & (n_neg >= MIN_SIGN_MEMBERS) & ~below_min
    more_var = (m_lo >= VAR_FACTOR) & (m_hi >= VAR_FACTOR) & ~below_min
    return {"n_valid": n_valid, "median_change": med, "n_pos": n_pos, "n_neg": n_neg, "mult_lo": m_lo, "mult_hi": m_hi, "wetter": wetter, "drier": drier,
            "more_variable": more_var, "uncertain": ~(wetter | drier), "below_min": below_min}


def spearman_rows(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spearman rho of each row of x with the same row of y (both (R, T))."""
    rx, ry = rankdata(x, axis=1), rankdata(y, axis=1)
    rx -= rx.mean(1, keepdims=True)
    ry -= ry.mean(1, keepdims=True)
    return (rx * ry).sum(1) / np.sqrt((rx**2).sum(1) * (ry**2).sum(1))


def monthly_anomaly(x: np.ndarray, months: np.ndarray) -> np.ndarray:
    """Standardize the (T,) or (T, n) series by calendar month with the mean and std (ddof 1) of the same array."""
    out = np.empty_like(x, dtype=float)
    for m in range(1, 13):
        s = months == m
        out[s] = (x[s] - x[s].mean(0)) / x[s].std(0, ddof=1)
    return out


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def prerun_digest(cfg: dict, script: Path, helper: Path, inputs: list[Path]) -> str:
    """sha256 of the canonical JSON of the x13 settings, of the script, of this module and of each input file (sorted by name)."""
    payload = {"settings": {k: cfg[k]["value"] for k in PRERUN_KEYS}, "script_sha256": file_sha256(script), "helper_sha256": file_sha256(helper),
               "inputs_sha256": {p.name: file_sha256(p) for p in sorted(inputs, key=lambda q: q.name)}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()
