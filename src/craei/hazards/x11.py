"""Helpers of the x11 phase: E3 extended to SPEI-PM-12 and SRI-12 against the observed ONS ENA (D206, D212).

Pure functions plus the pre-run digest. The rule that reads the comparison between indicators (non-overlap of the 95% intervals of rho) is fixed here
and in config/x11.yaml before any result exists.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

PRERUN_KEYS = ["x11_indicators", "x11_sri_aggregation", "x11_statistics", "x11_seeds", "x11_reading", "x11_gates", "x11_inputs"]
INDEX_NAMES = {"SPEI-HS": "SPEI_12", "SPEI-PM": "SPEI_PM_12", "SPI-12": "SPI_12", "SRI-12": "SRI_12"}
SPEI_FAMILY = ("SPEI-HS", "SPEI-PM")
OTHER_FAMILY = ("SPI-12", "SRI-12")


def regional_series(matrix: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Capacity-weighted mean over plants of a (plants, months) matrix; refuses NaN (the E3 rule)."""
    if np.isnan(matrix).any():
        raise ValueError("NaN in the plant series of a region")
    return (weights[:, None] * matrix).sum(0) / weights.sum()


def relation(a: tuple[float, float], b: tuple[float, float]) -> str:
    """'higher' if the interval of a lies wholly above that of b, 'lower' if wholly below, else 'comparable' (intervals overlap or touch)."""
    if a[0] > b[1]:
        return "higher"
    if a[1] < b[0]:
        return "lower"
    return "comparable"


def reading(ci: dict[str, tuple[float, float]]) -> dict:
    """Pre-registered reading of SE/CO at lag 0. `ci` maps the 4 indicator names (SPEI-HS, SPEI-PM, SPI-12, SRI-12) to the interval of rho.

    'comparable': all 6 pairs overlap. 'runoff_or_precip_better': some pair has SRI-12 or SPI-12 wholly above a SPEI variant and none has a SPEI
    variant wholly above SRI-12 or SPI-12. 'spei_better': the opposite. 'mixed': both occur; the pairs are reported and the author decides.
    """
    names = list(ci)
    pairs = {f"{a} vs {b}": relation(ci[a], ci[b]) for i, a in enumerate(names) for b in names[i + 1:]}
    other_above = any(relation(ci[o], ci[s]) == "higher" for o in OTHER_FAMILY for s in SPEI_FAMILY)
    spei_above = any(relation(ci[s], ci[o]) == "higher" for o in OTHER_FAMILY for s in SPEI_FAMILY)
    if not other_above and not spei_above:
        label = "comparable" if all(v == "comparable" for k, v in pairs.items() if _cross(k)) else "within-family difference only"
    elif other_above and not spei_above:
        label = "runoff_or_precip_better"
    elif spei_above and not other_above:
        label = "spei_better"
    else:
        label = "mixed"
    return {"label": label, "pairs": pairs}


def _cross(pair_name: str) -> bool:
    a, b = pair_name.split(" vs ")
    return (a in SPEI_FAMILY) != (b in SPEI_FAMILY)


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def prerun_digest(cfg: dict, script: Path, helper: Path, inputs: list[Path]) -> str:
    """sha256 of the canonical JSON of the x11 settings, of the script, of this module and of each input file (sorted by name)."""
    payload = {"settings": {k: cfg[k]["value"] for k in PRERUN_KEYS}, "script_sha256": file_sha256(script), "helper_sha256": file_sha256(helper),
               "inputs_sha256": {p.name: file_sha256(p) for p in sorted(inputs, key=lambda q: q.name)}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()
