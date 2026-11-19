"""Helpers of the x9 phase: seasonality of the compound events and of the X7 and X2 series, validation of the GEM fleet against ANEEL, EPE and ONS,
and the partition of the variance (D198).

Pure functions: the digest of the pre-registered settings, the seed of the bootstrap, calendar-month and season profiles with their bootstrap, the
joint-event counts of the E1, the classification of the GEM and ANEEL SIGA records of the B4 and the sum-of-squares partition of a balanced design.
Nothing here reads a file or draws a random number except through a generator passed in.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

PRERUN_KEYS = ["x9_season", "x9_events", "x9_validation", "x9_variance", "x9_seed", "x9_output"]
SCEN = ["ssp126", "ssp370", "ssp585"]
SCEN_CODE = {"baseline": 0, "ssp126": 1, "ssp370": 2, "ssp585": 3}
COMPONENT = {"x7_fraction_profile": 1, "x2_derate_profile": 2, "sum_profile": 3, "e1_joint_events": 4, "x7_conditional_by_season": 5}
SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}
GEM_CATEGORY = {"hydropower": "hydro", "coal": "UTE fóssil", "oil/gas": "UTE fóssil", "bioenergy": "UTE biomassa", "nuclear": "UTN", "wind": "EOL",
                "utility-scale solar": "UFV"}


def prerun_digest(params: dict) -> str:
    payload = {k: params[k]["value"] for k in PRERUN_KEYS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


def seed(prefix, component: str, scenario: str, gcm_index: int) -> list[int]:
    """[23, 49, 1, component, scenario, GCM]: component 1 to 5 (COMPONENT), scenario 0 baseline and 1 to 3 the SSPs, GCM 1 to 5."""
    return [*[int(x) for x in prefix], COMPONENT[component], SCEN_CODE[scenario], int(gcm_index)]


def season_of(month: int) -> str:
    for s, ms in SEASONS.items():
        if int(month) in ms:
            return s
    raise ValueError(f"month {month} not in 1..12")


def calendar_counts(months) -> np.ndarray:
    """(12,) number of months of each calendar month in a month index (1..12 array)."""
    return np.bincount(np.asarray(months, dtype=int), minlength=13)[1:]


def calendar_means(x, months) -> np.ndarray:
    """(..., 12) mean of x (..., n) over the months of each calendar month; NaN where a calendar month is absent."""
    x = np.asarray(x, dtype=float)
    m = np.asarray(months, dtype=int)
    out = np.full(x.shape[:-1] + (12,), np.nan)
    for k in range(12):
        sel = m == k + 1
        if sel.any():
            out[..., k] = x[..., sel].mean(axis=-1)
    return out


def annual_from_calendar(means, months) -> float:
    """Mean of the series recovered from its calendar-month means weighted by the number of months of each calendar month (gate G2)."""
    c = calendar_counts(months).astype(float)
    return float((np.asarray(means, dtype=float) * c).sum() / c.sum())


def weighted_calendar_means(x, months, w) -> np.ndarray:
    """Calendar-month means of x (k, n) on every resample w (n_sim, n) of counts: (n_sim, k, 12), NaN for an empty calendar month."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    m = np.asarray(months, dtype=int)
    out = np.full((w.shape[0], x.shape[0], 12), np.nan)
    for k in range(12):
        sel = m == k + 1
        den = w[:, sel].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[:, :, k] = (w[:, sel] @ x[:, sel].T) / den[:, None]
    return out


def joint_events(h_series, t_series, threshold_h: float, threshold_t: float) -> np.ndarray:
    """Joint event of the E1 variant A: both series strictly above the threshold of their own baseline P90 in the same month."""
    return (np.asarray(h_series, dtype=float) > threshold_h) & (np.asarray(t_series, dtype=float) > threshold_t)


def joint_counts_by_calendar(joint, months) -> np.ndarray:
    """(12,) joint events per calendar month; the sum is the total count of the E1 (gate G3)."""
    m = np.asarray(months, dtype=int)
    return np.array([int(np.asarray(joint)[m == k + 1].sum()) for k in range(12)])


def season_masks(months) -> dict[str, np.ndarray]:
    m = np.asarray(months, dtype=int)
    return {s: np.isin(m, ms) for s, ms in SEASONS.items()}


def seasonal_conditional(h_event, d, months, w=None):
    """Per season: E[d | H, season], E[d | season], their difference and ratio and P(H | season), on the observed months (w None) or on every
    resample w (n_sim, n) of counts; arrays (n_sim or 1, series, 4) in the order of SEASONS, NaN when a season has no H month in the resample."""
    h = np.asarray(h_event, dtype=float)
    d = np.atleast_2d(np.asarray(d, dtype=float))
    if w is None:
        w = np.ones((1, d.shape[1]))
    masks = season_masks(months)
    shape = (w.shape[0], d.shape[0], len(SEASONS))
    cond, unc, diff, ratio, ph = (np.full(shape, np.nan) for _ in range(5))
    with np.errstate(invalid="ignore", divide="ignore"):
        for i, s in enumerate(SEASONS):
            sm = masks[s].astype(float)
            nh = w @ (h * sm)
            ns = w @ sm
            cond[:, :, i] = (w @ ((h * sm)[:, None] * d.T)) / nh[:, None]
            unc[:, :, i] = (w @ (sm[:, None] * d.T)) / ns[:, None]
            ph[:, :, i] = (nh / ns)[:, None]
    diff, ratio = cond - unc, cond / unc
    return {"cond": cond, "unc": unc, "diff": diff, "ratio": ratio, "p_h": ph}


def variance_partition(y: np.ndarray, names: tuple[str, str, str]) -> dict[str, float]:
    """Sum-of-squares partition of a balanced three-way array with one value per cell: main effects, two-way interactions and the three-way
    interaction (the residual of a design without replicates). Returns the sums of squares, the total, the shares and their sum."""
    y = np.asarray(y, dtype=float)
    if y.ndim != 3 or np.isnan(y).any():
        raise ValueError("a balanced design without gaps is required")
    a, b, c = y.shape
    g = y.mean()
    ma, mb, mc = y.mean(axis=(1, 2)), y.mean(axis=(0, 2)), y.mean(axis=(0, 1))
    mab, mac, mbc = y.mean(axis=2), y.mean(axis=1), y.mean(axis=0)
    ss = {
        names[0]: b * c * ((ma - g) ** 2).sum(),
        names[1]: a * c * ((mb - g) ** 2).sum(),
        names[2]: a * b * ((mc - g) ** 2).sum(),
        f"{names[0]}:{names[1]}": c * ((mab - ma[:, None] - mb[None, :] + g) ** 2).sum(),
        f"{names[0]}:{names[2]}": b * ((mac - ma[:, None] - mc[None, :] + g) ** 2).sum(),
        f"{names[1]}:{names[2]}": a * ((mbc - mb[:, None] - mc[None, :] + g) ** 2).sum(),
    }
    res = y - mab[:, :, None] - mac[:, None, :] - mbc[None, :, :] + ma[:, None, None] + mb[None, :, None] + mc[None, None, :] - g
    ss[f"{names[0]}:{names[1]}:{names[2]}"] = (res ** 2).sum()
    total = ((y - g) ** 2).sum()
    out = {f"ss_{k}": float(v) for k, v in ss.items()}
    out["ss_total"] = float(total)
    for k, v in ss.items():
        out[f"share_{k}"] = float(v / total) if total > 0 else float("nan")
    return out


def classify_gem(gem_type: str):
    """B4 source label of a GEM Type, None for the types outside the comparison."""
    return GEM_CATEGORY.get(str(gem_type))


def classify_siga(tipo: str, origem: str):
    """B4 source label of an ANEEL SIGA record: UHE, PCH, CGH, UTN, EOL and UFV by SigTipoGeracao and UTE split by origin (fossil or biomass)."""
    if tipo in ("UHE", "PCH", "CGH", "UTN", "EOL", "UFV"):
        return tipo
    if tipo == "UTE":
        o = str(origem).lower()
        return "UTE fóssil" if o.startswith("f") else "UTE biomassa"
    return None


def flag_difference(value: float, reference: float, pct: float) -> tuple[float, bool]:
    """Relative difference (value - reference) / reference in percent, and whether its magnitude is above `pct` percent of the reference."""
    if reference == 0:
        return float("nan"), False
    d = (value - reference) / reference * 100.0
    return d, abs(d) > pct


def half_unit_tolerance(published: float, digits: int = 10) -> float:
    """Half a unit of the last digit of a value published with `digits` significant digits (D194 M1)."""
    if published == 0:
        return 0.0
    return 0.5 * 10.0 ** (int(np.floor(np.log10(abs(published)))) - (digits - 1))
