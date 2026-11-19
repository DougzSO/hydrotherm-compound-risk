"""Helpers of the x3 phase: thermal capacity under the hydro drought, X2 and X7 side by side with a paired CI (D193).

Pure functions: the digest of the pre-registered settings, the seed of the bootstrap, the common 349-month windows, the aggregation
of the 4 water-model members of the SRI (median at the point and in every draw), the hydro capacity exposed (K6) and the linear
combination of series that keeps the pairing (the sum of two series has, in every resample, the conditional difference equal to the
sum of the two conditional differences only when one block index is applied to both).
"""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

PRERUN_KEYS = ["x3_h_indicators", "x3_window", "x3_metric", "x3_delta_pct", "x3_scope", "x3_thermal_sum", "x3_hydro_exposed",
               "x3_ci", "x3_seed", "x3_variants", "x3_candidates", "x3_output"]
INDICATORS = ["spi", "spei_hs", "spei_pm", "sri"]
IND_CODE = {"spi": 1, "spei_hs": 2, "spei_pm": 3, "sri": 4}
SCEN = ["ssp126", "ssp370", "ssp585"]
SCEN_CODE = {"baseline": 0, "ssp126": 1, "ssp370": 2, "ssp585": 3}
BASE_MONTHS = pd.date_range("1985-12-01", "2014-12-01", freq="MS")
FUT_MONTHS = pd.date_range("2041-12-01", "2070-12-01", freq="MS")
N_MONTHS = 349
LABEL = {0: "clima mais mudança de forçamento (histsoc no baseline, 2015soc no futuro; 4 modelos hídricos)",
         1: "forçamento consistente (2015soc nos dois períodos; 3 modelos hídricos)",
         2: "clima mais mudança de forçamento (histsoc no baseline, 2015soc no futuro; os mesmos 3 modelos hídricos)"}


def prerun_digest(params: dict) -> str:
    payload = {k: params[k]["value"] for k in PRERUN_KEYS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


def seed(prefix, variant: int, indicator: str, scenario: str, gcm_index: int) -> list[int]:
    """[23, 43, 1, variant, indicator, scenario, GCM]: indicator 1 to 4 (INDICATORS order), scenario 0 baseline and 1 to 3 ssp126, ssp370,
    ssp585, GCM 1 to 5 in the order of datasets.yaml."""
    return [*[int(x) for x in prefix], int(variant), IND_CODE[indicator], SCEN_CODE[scenario], int(gcm_index)]


def window_index(period: str) -> pd.DatetimeIndex:
    return BASE_MONTHS if period in ("baseline", "historical") else FUT_MONTHS


def truncate_to_window(df: pd.DataFrame, period: str, col: str = "month") -> pd.DataFrame:
    """Rows of `df` whose month is in the 349-month window of the period (the X7 series has 360 months)."""
    return df[df[col].isin(window_index(period))]


def member_median(points: list[np.ndarray], draws: list[np.ndarray] | None = None):
    """Median over members of the point estimates (members, series) and, draw by draw, of the resamples (n_sim, series)."""
    p = np.nanmedian(np.stack(points), axis=0)
    if draws is None:
        return p, None
    return p, np.nanmedian(np.stack(draws), axis=0)


def hydro_exposed_gw(excess_pp, capacity_gw: float):
    """K6: excess (percentage points) divided by 100 and multiplied by the operating hydro capacity (GW); no derating factor."""
    return np.asarray(excess_pp, dtype=float) / 100.0 * float(capacity_gw)


def stack_with_sum(d_x2_row: np.ndarray, d_x7_rows: np.ndarray) -> np.ndarray:
    """Series of the simple sum X2 + X7 (K5): the X2 row (n,) added to every X7 row (k, n)."""
    return np.asarray(d_x7_rows, dtype=float) + np.asarray(d_x2_row, dtype=float)[None, :]
