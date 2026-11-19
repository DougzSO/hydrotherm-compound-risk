"""Pools and the capacity share used by w6_gcm_subset.py (D200, E11).

Copied without change of logic from scripts/w4_null.py (load_pool -> hydro_spei_pool),
scripts/w4c_null_spi.py (load_pool -> hydro_spi_pool), scripts/w4c_null_thermal.py (thermal_cell_ids,
load_pool -> thermal_pool, VALUE_COLS) and scripts/w4c_spi_vs_spei.py (gw_share_rd_ge). Only the
function names that collide were changed. The old scripts stay as they are (phase w4).
"""

import numpy as np
import pandas as pd

from craei.countries import iso as country_iso
from craei.hazards import null_model as nm

N_MONTHS = 360
RD_TH = 2.0
MIN_SITES = 10
VALUE_COL = "SPI_12"
VALUE_COLS = {"spei": "SPEI_12", "spi": "SPI_12"}
COUNTRY = country_iso()


def hydro_spei_pool(proc):
    plants = pd.read_parquet(proc / "plants.parquet", columns=["plant_uid", "country"])
    haz = pd.read_parquet(proc / "plant_hazards.parquet", columns=["plant_uid", "bucket"])
    bra = set(plants.loc[plants["country"] == country_iso(), "plant_uid"])
    hyd = haz[haz["bucket"].isin(["hydro_reservoir", "hydro_run_of_river"])]
    ids = set(hyd["plant_uid"]) & bra
    cols = ["id", "model", "period", "scale", "month", "SPEI_12"]
    flt = [("scale", "==", "catchment"), ("period", "==", "baseline")]
    spei = pd.read_parquet(proc / "spei.parquet", columns=cols, filters=flt)
    pool, keys = nm.build_series_pool(spei, ids, N_MONTHS)
    return pool, keys, len(ids)


def hydro_spi_pool(proc):
    plants = pd.read_parquet(proc / "plants.parquet", columns=["plant_uid", "country"])
    haz = pd.read_parquet(proc / "plant_hazards.parquet", columns=["plant_uid", "bucket"])
    bra = set(plants.loc[plants["country"] == country_iso(), "plant_uid"])
    hyd = haz[haz["bucket"].isin(["hydro_reservoir", "hydro_run_of_river"])]
    ids = set(hyd["plant_uid"]) & bra
    cols = ["id", "model", "period", "scale", "month", VALUE_COL]
    flt = [("scale", "==", "catchment"), ("period", "==", "baseline")]
    spi = pd.read_parquet(proc / "spei.parquet", columns=cols, filters=flt)
    pool, keys = nm.build_series_pool(spi, ids, N_MONTHS, value_col=VALUE_COL)
    return pool, keys, len(ids)


def thermal_cell_ids(proc):
    plants = pd.read_parquet(proc / "plants.parquet",
                              columns=["plant_uid", "country", "tech_class"])
    haz_bucket = pd.read_parquet(proc / "plant_hazards.parquet",
                                  columns=["plant_uid", "bucket"]).drop_duplicates("plant_uid")
    valid_uids = set(haz_bucket.loc[haz_bucket["bucket"] == "thermal_water_dependent", "plant_uid"])
    tw = plants[(plants["country"] == COUNTRY)
                & (plants["tech_class"] == "thermal_water_dependent")
                & plants["plant_uid"].isin(valid_uids)]
    pc = pd.read_parquet(proc / "plant_cell.parquet",
                          columns=["plant_uid", "cell_lat", "cell_lon"])
    tw_cells = tw.merge(pc, on="plant_uid", how="left").dropna(subset=["cell_lat", "cell_lon"])
    n_before, n_after = tw["plant_uid"].nunique(), tw_cells["plant_uid"].nunique()
    if n_after != n_before:
        print(f"WARNING: {n_before - n_after} thermal_water_dependent plants have no assigned cell")
    ids = set(tw_cells["cell_lat"].astype(str) + "_" + tw_cells["cell_lon"].astype(str))
    return ids, n_after


def thermal_pool(proc, ids, value_col):
    cols = ["id", "model", "period", "scale", "month", value_col]
    flt = [("scale", "==", "cell"), ("period", "==", "baseline")]
    df = pd.read_parquet(proc / "spei.parquet", columns=cols, filters=flt)
    return nm.build_series_pool(df, ids, N_MONTHS, value_col=value_col)


def gw_share_rd_ge(d, rd_th=RD_TH):
    keys = ["fleet", "itaipu", "scenario", "model"]
    total = d.groupby(keys)["capacity_mw"].sum().rename("gw_total_mw")
    defined = d[d["ratio"].notna()].copy()
    defined["ge"] = defined["ratio"] >= rd_th
    gw_def = defined.groupby(keys)["capacity_mw"].sum().rename("gw_defined_mw")
    gw_ge = defined[defined["ge"]].groupby(keys)["capacity_mw"].sum().rename("gw_ge_mw")
    undef_gw = d[d["ratio"].isna()].groupby(keys)["capacity_mw"].sum().rename("gw_undefined_mw")
    n_plants = d.groupby(keys)["plant_uid"].nunique().rename("n_plants")
    n_units = d.groupby(keys).size().rename("n_units")
    out = pd.concat([total, gw_def, gw_ge, undef_gw, n_plants, n_units], axis=1).reset_index()
    out[["gw_ge_mw", "gw_undefined_mw"]] = out[["gw_ge_mw", "gw_undefined_mw"]].fillna(0.0)
    out["pct_gw_rd_ge2"] = np.where(out["gw_defined_mw"] > 0,
                                     100.0 * out["gw_ge_mw"] / out["gw_defined_mw"], np.nan)
    out["pct_gw_undefined"] = 100.0 * out["gw_undefined_mw"] / out["gw_total_mw"]
    out["label"] = np.where(out["n_plants"] >= MIN_SITES, "range_reported", "descriptive")
    return out
