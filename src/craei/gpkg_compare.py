"""Comparison of GPKG files by content (D200 E31).

A GPKG is an SQLite container: its bytes change at every write (metadata), so its sha256 is never compared. Two files are equal
when they have the same layers and, for each layer, the same number of rows, columns, attributes, CRS and exactly equal
geometries (tolerance 0). The pin of the GADM layer stays by sha256 because it is a copy of a file, not a new write.
"""

import geopandas as gpd
import pyogrio


def compare_gpkg(a, b) -> dict:
    """{"equal": bool, "layers": {layer: {rows, columns_equal, attributes_equal, crs_equal, geometry_equal}}, "layers_equal": bool}."""
    la = sorted(name for name, _ in pyogrio.list_layers(a))
    lb = sorted(name for name, _ in pyogrio.list_layers(b))
    out = {"layers_equal": la == lb, "layers": {}}
    for layer in sorted(set(la) & set(lb)):
        x, y = gpd.read_file(a, layer=layer), gpd.read_file(b, layer=layer)
        attr = [c for c in x.columns if c != "geometry"]
        cols = list(x.columns) == list(y.columns)
        same_rows = len(x) == len(y)
        out["layers"][layer] = {
            "rows": (len(x), len(y)),
            "columns_equal": cols,
            "attributes_equal": bool(cols and same_rows and x[attr].reset_index(drop=True).equals(y[attr].reset_index(drop=True))),
            "crs_equal": x.crs == y.crs,
            "geometry_equal": bool(same_rows and x.geometry.reset_index(drop=True).geom_equals_exact(y.geometry.reset_index(drop=True), tolerance=0).all()),
        }
    out["equal"] = out["layers_equal"] and all(v["columns_equal"] and v["attributes_equal"] and v["crs_equal"] and v["geometry_equal"] and v["rows"][0] == v["rows"][1]
                                                for v in out["layers"].values())
    return out
