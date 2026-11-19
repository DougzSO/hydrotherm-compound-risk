"""X7: distance from each water-dependent thermal plant to the coast (D181, D183 V8, D189 H1, H8).

Plants: the operating thermal plants with water-dependent cooling units of the X2 unit table (`x2_common.load_units`, scope
water, 620 plants, 39.635 GW). Coast: Natural Earth `ne_10m_coastline` of `raw_dir/boundaries` (acquired by code in
`x7_coast_acquire.py`, same sha256), clipped to the frame of Brazil BEFORE projecting to EPSG:5880 and kept within 30 km of the
Brazil outline (the first attempt of the audit, projecting the global file, deformed the lines). A second line (the Brazil outline of
the gpkg without the stretches within 3 km of the neighbours) is computed as a cross-check, as in the audit (line A). Writes
tables/x7_coast.csv (one row per plant, distance in km under both lines and the flags within 10, 25 and 50 km).
"""

import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.ops import unary_union

from craei.config import geo_gpkg, load_params, load_paths

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x2_common as common  # noqa: E402

NEIGHBOUR_BUFFER_M = 3000


def coast_lines(raw: Path, params: dict, gpkg: Path | None = None):
    gpkg = Path(gpkg) if gpkg else geo_gpkg()
    c = params["x7_coast"]["value"]
    frame = tuple(c["frame_lonlat"])
    cl = gpd.read_file(raw / "boundaries" / "ne_10m_coastline.shp", bbox=frame).clip(frame).to_crs(c["projection"])
    br = gpd.read_file(gpkg, layer="brazil_admin0").to_crs(c["projection"])
    sa = gpd.read_file(gpkg, layer="southamerica_admin0").to_crs(c["projection"])
    zone = br.geometry.iloc[0].buffer(c["zone_buffer_m"])
    line_b = unary_union([g.intersection(zone) for g in cl.geometry if g.intersects(zone)])
    border = sa[sa.ADMIN != "Brazil"].geometry.union_all().buffer(NEIGHBOUR_BUFFER_M)
    line_a = br.geometry.iloc[0].boundary.difference(border)
    return line_b, line_a


def distances_km(lat, lon, line, crs) -> np.ndarray:
    pts = gpd.GeoSeries(gpd.points_from_xy(lon, lat), crs="EPSG:4326").to_crs(crs)
    return np.array([p.distance(line) for p in pts]) / 1000.0


def main() -> int:
    paths, params = load_paths(), load_params()
    raw, proc, tab = Path(paths["raw_dir"]), Path(paths["processed_dir"]), Path(paths["outputs_tables_dir"])
    units = common.load_units()
    w = units[units["scope"] == "water"].groupby("plant_uid", as_index=False)["capacity_gw"].sum()
    pl = pd.read_parquet(proc / "plants.parquet", columns=["plant_uid", "lat", "lon"])
    w = w.merge(pl, on="plant_uid", how="left")
    if w["lat"].isna().any():
        raise SystemExit("water-dependent plants without coordinates")
    crs = params["x7_coast"]["value"]["projection"]
    line_b, line_a = coast_lines(raw, params)
    w["dist_km"] = distances_km(w["lat"], w["lon"], line_b, crs)
    w["dist_km_outline"] = distances_km(w["lat"], w["lon"], line_a, crs)
    for km in [params["x7_scope"]["value"]["coastal_exit_km"]] + list(params["x7_scope"]["value"]["sensitivity_coastal_km"]):
        w[f"within_{km}_km"] = w["dist_km"] < km
    cols = ["plant_uid", "lat", "lon", "capacity_gw", "dist_km", "dist_km_outline"] + [c for c in w.columns if c.startswith("within_")]
    w[cols].sort_values("plant_uid").to_csv(tab / "x7_coast.csv", index=False, lineterminator="\n", float_format="%.10g")
    print(f"{len(w)} plants, {w['capacity_gw'].sum():.3f} GW; max |line B - line A| = {float((w['dist_km'] - w['dist_km_outline']).abs().max()):.1f} km")
    for km in (10, 25, 50):
        m = w[f"within_{km}_km"]
        print(f"within {km} km: {int(m.sum())} plants, {w.loc[m, 'capacity_gw'].sum():.3f} GW")
    return 0


if __name__ == "__main__":
    sys.exit(main())
