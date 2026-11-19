"""Helpers of the x1b phase: SRI-12 of X1 under a consistent socio-economic forcing (L34, D189 H7, D191).

The `soc_variant` of the qtot reader: `default` is the current content of the isimip3b_water tree (histsoc in the baseline,
2015soc in the SSPs, 4 water models); `consistent` reads the historical 2015soc qtot of CRAEI_isimip (3 water models) only
when the set carries COMPLETE.json and the sha256 of each file read equals the recorded one, and the SSP files of the tree.
Also the digest of the pre-registered settings and the seed of the variant null.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from craei.hazards import x7

PRERUN_KEYS = ["x1b_soc_variants", "x1b_models", "x1b_null", "x1b_seed", "x1b_output"]
SOC_DEFAULT, SOC_CONSISTENT = x7.SOC_DEFAULT, x7.SOC_CONSISTENT
WATER_MODELS = ["cwatm", "h08", "miroc-integ-land", "watergap2-2e"]
VARIANT_MARKER = {"restricted": 1, "consistent": 2}


def qtot_path(raw: Path, isimip_root: Path, wmodel: str, gcm: str, scenario: str, soc_variant: str = SOC_DEFAULT,
              consistent_models=()) -> Path:
    """File of qtot of a member and scenario (the same rule as `x7.dis_path`, variable qtot)."""
    if soc_variant == SOC_CONSISTENT:
        if wmodel not in consistent_models:
            raise ValueError(f"{wmodel} has no 2015soc historical file: the consistent variant has 3 water models")
        if scenario == "historical":
            return x7.consistent_historical_path(isimip_root, wmodel, gcm, "qtot")
    elif soc_variant != SOC_DEFAULT:
        raise ValueError(f"unknown soc_variant {soc_variant!r}")
    files = sorted((Path(raw) / "climate" / "isimip3b_water" / wmodel / gcm / scenario / "qtot").glob("*.nc"))
    if len(files) != 1:
        raise FileNotFoundError(f"{wmodel}/{gcm}/{scenario}/qtot: {len(files)} files")
    return files[0]


def null_seed(seed_root: int, variant: str, fleet_id: int, indicator: int, gcm_i: int, wmodel_i: int) -> list[int]:
    """[null_seed, 41, variant marker, fleet, indicator, gcm, water model, 0]; marker 1 is the x1null one."""
    return [int(seed_root), 41, VARIANT_MARKER[variant], int(fleet_id), int(indicator), int(gcm_i), int(wmodel_i), 0]


def prerun_digest(params: dict) -> str:
    payload = {k: params[k]["value"] for k in PRERUN_KEYS}
    payload["fleet_null_n_sim"] = params["fleet_null_n_sim"]["value"]
    payload["null_seed"] = params["null_seed"]["value"]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")).hexdigest()
