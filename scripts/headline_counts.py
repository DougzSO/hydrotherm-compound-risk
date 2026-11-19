"""Plant counts behind Fig 1 and Fig 3, derived from tables on disk (D10).

Single source of the numbers that the figures print in their panel titles, that the article quotes and that
`check_headlines.py` asserts. Nothing here is typed in; every count is computed from:
 - Fig 3: w4g_fd_unit_values.csv (plant x GCM x scenario, ratio) x plants.parquet. A plant is exposed
   when its median ratio over the GCMs is >= `drought_class_rd_ratio`.
 - Fig 1: w3g_heat_cell_class.csv (class_median per cell and scenario) x plant_cell.parquet x plants.parquet,
   Brazilian thermal plants (hydro is outside H1).
`python scripts/headline_counts.py` prints the table.
"""

import sys
from pathlib import Path

import pandas as pd

from craei.config import load_params, load_paths
from craei.countries import iso as country_iso

SCEN = ["ssp126", "ssp370", "ssp585"]
THERMAL = ["thermal_water_dependent", "thermal_air_only"]


def _dirs():
    paths = load_paths()
    return Path(paths["outputs_tables_dir"]), Path(paths["processed_dir"])


def drought_plants() -> pd.DataFrame:
    """One row per (scenario, plant): median ratio over GCMs, tech_class, position and `exposed`."""
    tdir, proc = _dirs()
    rd = float(load_params()["drought_class_rd_ratio"]["value"])
    fd = pd.read_csv(tdir / "w4g_fd_unit_values.csv")
    plants = pd.read_parquet(proc / "plants.parquet")
    med = fd.groupby(["scenario", "plant_uid"], as_index=False)["ratio"].median()
    m = med.merge(plants[["plant_uid", "lat", "lon", "tech_class", "capacity_mw"]], on="plant_uid", how="left")
    if m["lat"].isna().any() or m["tech_class"].isna().any():
        raise ValueError("w4g_fd_unit_values.csv has plants missing from plants.parquet")
    return m.assign(exposed=m["ratio"] >= rd)


def drought_counts() -> pd.DataFrame:
    """Exposed plants and plants per scenario for the sets quoted in the article (Fig 3)."""
    m = drought_plants()
    sets = {
        "all": m,
        "without_air_cooled": m[m["tech_class"] != "thermal_air_only"],
        "hydro": m[m["tech_class"] == "hydro"],
        "thermal_water_dependent": m[m["tech_class"] == "thermal_water_dependent"],
        "thermal_air_only": m[m["tech_class"] == "thermal_air_only"],
    }
    rows = []
    for name, d in sets.items():
        for s in SCEN:
            x = d[d["scenario"] == s]
            rows.append({"set": name, "scenario": s, "exposed": int(x["exposed"].sum()), "plants": len(x)})
    return pd.DataFrame(rows)


def thermal_heat_plants() -> pd.DataFrame:
    """Brazilian thermal plants with their cell; raises if any plant has no cell."""
    _, proc = _dirs()
    plants = pd.read_parquet(proc / "plants.parquet")
    pc = pd.read_parquet(proc / "plant_cell.parquet").drop_duplicates("plant_uid")
    th = plants[(plants["country"] == country_iso()) & plants["tech_class"].isin(THERMAL)]
    th = th.merge(pc, on="plant_uid", how="left")
    if th["cell_lat"].isna().any():
        raise ValueError("thermal plants without a grid cell")
    return th


def heat_class_by_scenario(scenario: str) -> pd.DataFrame:
    """Thermal plants joined to the median heat class of their cell for one scenario."""
    tdir, _ = _dirs()
    cc = pd.read_csv(tdir / "w3g_heat_cell_class.csv")
    cc = cc[cc["scenario"] == scenario][["cell_lat", "cell_lon", "class_median"]]
    j = thermal_heat_plants().merge(cc, on=["cell_lat", "cell_lon"], how="left")
    if j["class_median"].isna().any():
        raise ValueError(f"thermal plants without a heat class in {scenario}")
    return j


def heat_counts() -> pd.DataFrame:
    """Thermal plants in an `extreme` cell per scenario (Fig 1)."""
    rows = []
    for s in SCEN:
        j = heat_class_by_scenario(s)
        rows.append({"scenario": s, "extreme": int((j["class_median"] == "extreme").sum()), "plants": len(j)})
    return pd.DataFrame(rows)


def main() -> int:
    print("Fig 3, plants with median R_D >= threshold:")
    print(drought_counts().pivot(index="set", columns="scenario", values=["exposed", "plants"]).to_string())
    print("\nFig 1, thermal plants in an extreme heat cell:")
    print(heat_counts().to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
