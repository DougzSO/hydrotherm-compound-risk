"""Plant inventory (Spec §1.2, §3 Step 1; COMANDO 13).

Filters the GEM Global Integrated Power Tracker to the 3 study countries and
the fleets defined in D16, aggregates units to plants, classifies technology
per D15, and computes distance to coast (D24: azimuthal equidistant CRS
centered on each country, per Spec §3 Step 1) with 2/5/10 km coastal flags.
"""

import hashlib
from pathlib import Path

import geopandas as gpd
import pandas as pd

COUNTRY_NAMES = {"BRA": "Brazil", "IND": "India", "PRT": "Portugal"}

# D16: GEM Status -> fleet.
_STATUS_TO_FLEET = {
    "operating": "operating",
    "construction": "planned_adv",
    "pre-construction": "planned_adv",
    "announced": "planned_early",
}
_STATUS_EXCLUDED = {
    "shelved",
    "shelved - inferred 2 y",
    "cancelled",
    "cancelled - inferred 4 y",
    "mothballed",
    "retired",
}

# D15: GEM Type -> technology class ("excluded" types are dropped, not counted
# as a fleet). Type "hydropower"/coal/oil-gas/bioenergy/nuclear resolve via
# _classify below since they also need the Technology field.
_TYPE_EXCLUDED = {"wind", "geothermal"}
_THERMAL_TYPES = {"coal", "oil/gas", "bioenergy", "nuclear"}
_AIR_ONLY_TECHNOLOGIES = {"gas turbine", "internal combustion"}
_RUN_OF_RIVER_TECHNOLOGIES = {"run-of-river", "conventional and run-of-river"}
_PUMPED_STORAGE_TECHNOLOGIES = {"pumped storage", "conventional and pumped storage"}

COASTAL_BUFFER_KM_DEFAULT = (2, 5, 10)

# D40: study scope is continental Portugal only (Azores/Madeira excluded, not
# just given a no-data H3 value) -- west, east, south, north. Generous around
# mainland Portugal (lat ~36.8-42.2, lon ~-9.6--6.0), well short of Madeira
# (~32.6-33.1, -17.3--16.2) and the Azores (~36.9-39.7, -31.3--24.7).
_PRT_MAINLAND_BBOX = (-9.6, -6.0, 36.0, 42.5)


def _norm(value: object) -> str:
    return str(value).strip().lower() if pd.notna(value) else ""


def _classify(gem_type: str, technology: str) -> tuple[str, bool, str | None]:
    """Return (tech_class, water_dependent, hydro_type) per D15."""
    if gem_type == "hydropower":
        if technology in _RUN_OF_RIVER_TECHNOLOGIES:
            hydro_type = "run-of-river"
        elif technology in _PUMPED_STORAGE_TECHNOLOGIES:
            hydro_type = "pumped storage"
        else:
            hydro_type = "reservoir"  # D11: missing/unknown type -> reservoir
        return "hydro", True, hydro_type
    if gem_type in _THERMAL_TYPES:
        if gem_type != "nuclear" and technology in _AIR_ONLY_TECHNOLOGIES:
            return "thermal_air_only", False, None
        return "thermal_water_dependent", True, None
    if gem_type == "utility-scale solar":
        return "solar_pv", False, None
    return "other", False, None


def plant_uid(name: str, lat: float, lon: float) -> str:
    key = f"{name}|{lat:.6f}|{lon:.6f}"
    return hashlib.blake2s(key.encode("utf-8")).hexdigest()


def load_gem(gem_path: Path, sheet_name: str = "Power facilities") -> pd.DataFrame:
    return pd.read_excel(gem_path, sheet_name=sheet_name)


def apply_fleet_overrides(gem: pd.DataFrame, cfg: dict | None) -> tuple[pd.DataFrame, list[str]]:
    """Apply config/fleet_overrides.yaml (D171/D172) to the raw GEM frame; returns (frame, log lines).

    The spreadsheet on disk is never changed. `add` appends one GEM-shaped row, `set` changes fields of the
    row with the given `GEM unit/phase ID`, `remove` drops it. A `set`/`remove` that matches other than one
    row raises, so a GEM update that changes an ID is noticed instead of silently skipped.
    """
    log: list[str] = []
    if not cfg:
        return gem, log
    df = gem.copy()
    idcol = "GEM unit/phase ID"
    for o in cfg.get("overrides", []):
        act = o["action"]
        if act == "add":
            row = {c: (None if v == "" else v) for c, v in o["row"].items()}
            if row[idcol] in set(df[idcol].astype(str)):
                raise ValueError(f"override {o['id']}: row {row[idcol]} already exists")
            idx = int(df.index.max()) + 1
            df.loc[idx] = pd.Series(row).reindex(df.columns)
            log.append(f"override {o['id']}: added row {idx} {row['Plant / Project name']} "
                       f"{row['Capacity (MW)']} MW {row['Status']} ({o['source']})")
            continue
        hit = df.index[df[idcol].astype(str) == o["gem_unit_id"]]
        if len(hit) != 1:
            raise ValueError(f"override {o['id']}: {o['gem_unit_id']} matches {len(hit)} rows, expected 1")
        i = hit[0]
        if act == "set":
            for col, new in o["set"].items():
                log.append(f"override {o['id']}: row {i} {col} {df.at[i, col]!r} -> {new!r} ({o['source']})")
                df.at[i, col] = new
        elif act == "remove":
            log.append(f"override {o['id']}: removed row {i} {df.at[i, 'Plant / Project name']} "
                       f"{df.at[i, 'Capacity (MW)']} MW ({o['source']})")
            df = df.drop(index=i)
        else:
            raise ValueError(f"override {o['id']}: unknown action {act!r}")
    return df, log


def load_fleet_overrides(path: Path) -> dict | None:
    import yaml
    return yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else None


def build_inventory(
    gem: pd.DataFrame, countries: dict[str, str] = COUNTRY_NAMES
) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Filter, classify and aggregate GEM units into plants.

    Returns (plants, discarded, n_units_in_scope): `discarded` has one row
    per dropped unit with a `reason` column, `plants` has one row per
    plant_uid (units aggregated), and `n_units_in_scope` is the unit-level
    count for the 3 study countries before any row is dropped — the
    reference total for `kept units + discarded units == n_units_in_scope`.
    """
    df = gem.copy()
    iso_by_name = {v: k for k, v in countries.items()}
    df = df[df["Country/area"].isin(countries.values())].copy()
    df["iso3"] = df["Country/area"].map(iso_by_name)

    reason = pd.Series(pd.NA, index=df.index, dtype="object")
    reason[df["Latitude"].isna() | df["Longitude"].isna()] = "no_coordinate"
    reason[reason.isna() & df["Capacity (MW)"].isna()] = "no_capacity"

    # D40: Azores/Madeira are outside the study's continental scope -- excluded
    # entirely (not just left without an H3 value), same discard mechanism as
    # any other out-of-scope row.
    west, east, south, north = _PRT_MAINLAND_BBOX
    is_prt_non_mainland = (df["iso3"] == "PRT") & reason.isna() & (
        (df["Longitude"] < west)
        | (df["Longitude"] > east)
        | (df["Latitude"] < south)
        | (df["Latitude"] > north)
    )
    reason[is_prt_non_mainland] = "non_mainland_excluded"

    status_norm = df["Status"].map(_norm)
    type_norm = df["Type"].map(_norm)
    reason[reason.isna() & status_norm.isin(_STATUS_EXCLUDED)] = "status_excluded"
    reason[reason.isna() & ~status_norm.isin(_STATUS_TO_FLEET)] = "status_excluded"
    reason[reason.isna() & type_norm.isin(_TYPE_EXCLUDED)] = "technology_excluded"

    df["_reason"] = reason
    discarded = df[df["_reason"].notna()][
        ["Country/area", "Plant / Project name", "Status", "Type", "_reason"]
    ].rename(columns={"_reason": "reason"})

    kept = df[df["_reason"].isna()].copy()
    kept["fleet"] = kept["Status"].map(_norm).map(_STATUS_TO_FLEET)
    classified = kept.apply(
        lambda r: _classify(_norm(r["Type"]), _norm(r["Technology"])), axis=1, result_type="expand"
    )
    kept[["tech_class", "water_dependent", "hydro_type"]] = classified
    kept["plant_uid"] = kept.apply(
        lambda r: plant_uid(str(r["Plant / Project name"]), r["Latitude"], r["Longitude"]), axis=1
    )

    plants = (
        kept.groupby("plant_uid", as_index=False)
        .agg(
            plant_name=("Plant / Project name", "first"),
            country=("iso3", "first"),
            fleet=("fleet", lambda s: s.mode().iat[0]),
            tech_class=("tech_class", lambda s: s.mode().iat[0]),
            water_dependent=("water_dependent", lambda s: s.mode().iat[0]),
            hydro_type=("hydro_type", lambda s: s.mode().iat[0] if s.notna().any() else None),
            capacity_mw=("Capacity (MW)", "sum"),
            lat=("Latitude", "first"),
            lon=("Longitude", "first"),
        )
    )
    return plants, discarded, len(df)


def attach_basin_id(plants: pd.DataFrame, catchment_validation_path: Path) -> pd.DataFrame:
    """Left-join each hydro plant's `basin_id` (HydroBASINS `HYBAS_ID`) from
    COMANDO 14's `catchment_validation.csv` (`spatial.catchments.build_catchment_weights`'s
    `validation` output, already written to disk by `scripts/06_spatial.py`).

    `plant_uid` is deterministic (name/lat/lon hash) and COMANDO 14 was run
    against this same plant set, so this is a plain join, not a
    recomputation -- `basin_id` is `<NA>` for every non-hydro plant (no
    catchment concept applies) and, if `catchment_validation_path` predates a
    later COMANDO 13 rerun, for any hydro plant COMANDO 14 has not yet seen.
    """
    validation = pd.read_csv(catchment_validation_path, usecols=["plant_uid", "basin_id"])
    out = plants.merge(validation, on="plant_uid", how="left")
    out["basin_id"] = out["basin_id"].astype("Int64")
    return out


def add_coastal_distance(
    plants: pd.DataFrame,
    coastline_path: Path,
    bboxes: dict[str, list[float]],
    buffer_deg: float = 2.0,
    flag_km: tuple[float, ...] = COASTAL_BUFFER_KM_DEFAULT,
) -> pd.DataFrame:
    """Add `dist_coast_km` and `coastal_{n}km` flags, D24 (per-country aeqd CRS)."""
    coastline = gpd.read_file(coastline_path)
    plants = plants.copy()
    plants["dist_coast_km"] = pd.NA

    out_parts = []
    for iso, group in plants.groupby("country"):
        west, east, south, north = bboxes[iso]
        clip_box = (west - buffer_deg, south - buffer_deg, east + buffer_deg, north + buffer_deg)
        coast_clip = gpd.clip(coastline, clip_box)

        lat0, lon0 = group["lat"].mean(), group["lon"].mean()
        aeqd = f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +units=m +datum=WGS84"

        pts = gpd.GeoDataFrame(
            group, geometry=gpd.points_from_xy(group["lon"], group["lat"]), crs="EPSG:4326"
        ).to_crs(aeqd)
        coast_proj = coast_clip.to_crs(aeqd)

        joined = gpd.sjoin_nearest(pts, coast_proj[["geometry"]], distance_col="_dist_m")
        joined = joined[~joined.index.duplicated(keep="first")]
        group = group.copy()
        group["dist_coast_km"] = joined["_dist_m"] / 1000.0
        out_parts.append(group)

    plants = pd.concat(out_parts, ignore_index=True)
    for km in flag_km:
        plants[f"coastal_{km}km"] = plants["dist_coast_km"] <= km
    return plants


def write_plants(plants: pd.DataFrame, discarded: pd.DataFrame, processed_dir: Path) -> Path:
    processed_dir.mkdir(parents=True, exist_ok=True)
    out_path = processed_dir / "plants.parquet"
    plants.to_parquet(out_path, index=False)
    discarded.to_csv(processed_dir / "plants_discarded.csv", index=False)
    return out_path
