"""Shared inputs of the x2 scripts: the operating thermal units with scope, D179 class and cell (D179, D182).

Units are the operating thermal rows of plant_units.parquet (both scopes); the GEM Technology comes from the workbook
by `gem_row` after the fleet overrides (D172), as in docs/extension/X2_AUDIT.md. Capacity of a unit never changes.
"""

from pathlib import Path

import pandas as pd

from craei.config import CONFIG_DIR, load_params, load_paths
from craei.hazards import x2
from craei.inventory import plants as P

COUNTRY = "BRA"
SCOPES = {"thermal_water_dependent": "water", "thermal_air_only": "air"}
CLASS_ORDER = list(x2.CLASSES)


def load_units():
    """DataFrame of the operating thermal units: scope, technology, class, capacity_gw and the cell id."""
    paths, params = load_paths(), load_params()
    proc = Path(paths["processed_dir"])
    gem = P.load_gem(next(Path(paths["gem_file"]).parent.glob("gem_global*.xlsx")))
    gem, _ = P.apply_fleet_overrides(gem, P.load_fleet_overrides(CONFIG_DIR / "fleet_overrides.yaml"))
    u = pd.read_parquet(proc / "plant_units.parquet")
    u = u[(u["country"] == COUNTRY) & u["tech_class"].str.startswith("thermal") & (u["fleet"] == "operating")].copy()
    u["technology"] = gem["Technology"].reindex(u["gem_row"].to_numpy()).to_numpy()
    u["scope"] = u["tech_class"].map(SCOPES)
    u["cls"] = x2.classify_units(u["fuel_class"], u["technology"], params["x2_class_by_technology"]["value"],
                                 params["x2_class_without_technology"]["value"])
    u["capacity_gw"] = u["capacity_mw"] / 1000.0
    pc = pd.read_parquet(proc / "plant_cell.parquet", columns=["plant_uid", "cell_lat", "cell_lon"]).drop_duplicates("plant_uid")
    u = u.merge(pc, on="plant_uid", how="left")
    if u["cell_lat"].isna().any():
        raise ValueError("operating thermal units without a cell")
    u["cell_id"] = u["cell_lat"].astype(str) + "_" + u["cell_lon"].astype(str)
    return u.reset_index(drop=True)


def class_params(params):
    """{class: (a_low, a_high)} in % per degree C."""
    return {"gas": tuple(params["x2_a_gas_pct_per_c"]["value"]), "steam": tuple(params["x2_a_steam_pct_per_c"]["value"]),
            "union": tuple(params["x2_a_union_pct_per_c"]["value"]), "engine": tuple(params["x2_a_engine_pct_per_c"]["value"])}
