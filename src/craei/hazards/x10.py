"""Helpers of the x10 phase: weights of the water-dependence variants, the reading rule and the pre-run digest (D205, D211).

Pure functions, no I/O except the digest of files. A variant changes only the capacity weight of the units of the water-dependent fleet; the
X7 trigger flags and the X2 total component are the same for every variant.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

PRERUN_KEYS = ["x10_variants", "x10_combined_cycle_units", "x10_bioenergy_units", "x10_scope", "x10_seed", "x10_reading", "x10_gate_g1"]
SSPS = ["ssp126", "ssp370", "ssp585"]


def unit_weights(fuel_class: pd.Series, technology: pd.Series, bioenergy_weight: float, combined_cycle_weight: float) -> np.ndarray:
    """Weight of each water-scope unit: bioenergy units take `bioenergy_weight`, units with GEM Technology 'combined cycle' take
    `combined_cycle_weight`, every other unit 1. A unit is never both (bioenergy has no Technology in the GEM)."""
    is_bio = (fuel_class.astype("string") == "bioenergy").fillna(False).to_numpy(bool)
    is_cc = (technology.astype("string") == "combined cycle").fillna(False).to_numpy(bool)
    if (is_bio & is_cc).any():
        raise ValueError("a unit is both bioenergy and combined cycle")
    w = np.ones(len(fuel_class))
    w[is_bio] = float(bioenergy_weight)
    w[is_cc] = float(combined_cycle_weight)
    return w


def reading(increments_v1: dict, increments_v2: dict) -> dict:
    """Pre-registered reading (x10_reading): k = SSPs where the increment is > 0 in BOTH variants; robust 3, sensitive 1 or 2, not robust 0."""
    pos = {s: bool(increments_v1[s] > 0 and increments_v2[s] > 0) for s in SSPS}
    k = sum(pos.values())
    label = "robust" if k == 3 else ("not robust" if k == 0 else "sensitive")
    return {"k": k, "positive_in_both": pos, "label": label}


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def prerun_digest(cfg: dict, script: Path, inputs: list[Path]) -> str:
    """sha256 of the canonical JSON of the x10 settings, the sha256 of the script and the sha256 of each input file (sorted by name)."""
    payload = {"settings": {k: cfg[k]["value"] for k in PRERUN_KEYS}, "script_sha256": file_sha256(script),
               "inputs_sha256": {p.name: file_sha256(p) for p in sorted(inputs, key=lambda q: q.name)}}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()
