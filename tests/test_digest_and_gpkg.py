"""D200 E28 (content digest of the Brazil rows) and E31 (GPKG compared by content, never by sha256)."""

import hashlib
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import yaml
from shapely.geometry import Point

from craei import digest as D
from craei import gpkg_compare as G

REPO = Path(__file__).resolve().parents[1]
KEY = ["id", "model", "scenario", "month", "scale"]


def _spei(ids_extra=()):
    rng = np.random.default_rng(3)
    rows = []
    for model in ("m1", "m2"):
        for i, (id_, scale) in enumerate([("p1", "catchment"), ("p2", "catchment"), ("-1.25_-50.25", "cell")] + list(ids_extra)):
            for mth in pd.date_range("2000-01-01", periods=3, freq="MS"):
                rows.append({"id": id_, "model": model, "scenario": "historical", "period": "baseline", "month": mth,
                             "SPEI_12": float(np.round(rng.normal(), 6)) if i % 4 else np.nan, "distribution": "pearson3",
                             "SPI_12": 0.5, "SPEI_3": np.nan, "scale": scale})
    return pd.DataFrame(rows)


def test_digest_depends_on_content_not_on_container_or_order(tmp_path):
    df = _spei()
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    df.to_parquet(a, index=False, compression="snappy", row_group_size=5)
    df.sample(frac=1, random_state=1).to_parquet(b, index=False, compression="zstd")
    da, db = D.parquet_rows_digest(a, KEY, "model"), D.parquet_rows_digest(b, KEY, "model")
    assert da == db and da["rows"] == len(df)
    changed = df.copy()
    changed.loc[0, "SPI_12"] = 0.5000001
    changed.to_parquet(tmp_path / "c.parquet", index=False)
    assert D.parquet_rows_digest(tmp_path / "c.parquet", KEY, "model")["digest"] != da["digest"]


def test_bra_digest_of_a_multi_country_file_equals_the_digest_of_the_brazil_only_file(tmp_path):
    proc = tmp_path / "proc"
    proc.mkdir()
    pd.DataFrame({"plant_uid": ["p1", "p2", "i1"], "country": ["BRA", "BRA", "IND"], "tech_class": ["hydro", "hydro", "hydro"]}).to_parquet(proc / "plants.parquet")
    pd.DataFrame({"plant_uid": ["p1", "p2", "i1"], "cell_lat": [-1.25, -1.25, 9.75], "cell_lon": [-50.25, -50.25, 77.75]}).to_parquet(proc / "plant_cell.parquet")
    pd.DataFrame({"plant_uid": ["p1", "i1"], "cell_lat": [-1.25, 9.75], "cell_lon": [-50.25, 77.75], "weight": [1.0, 1.0]}).to_parquet(proc / "catchment_weights.parquet")
    both = _spei(ids_extra=[("i1", "catchment"), ("9.75_77.75", "cell")])
    bra_only = both[both["id"].isin(["p1", "p2", "-1.25_-50.25"])]
    both.to_parquet(tmp_path / "both.parquet", index=False)
    bra_only.to_parquet(tmp_path / "bra.parquet", index=False)
    assert D.bra_ids(proc) == {"catchment": {"p1", "p2"}, "cell": {"-1.25_-50.25"}}
    d_both, d_bra = D.spei_bra_digest(tmp_path / "both.parquet", proc), D.spei_bra_digest(tmp_path / "bra.parquet", proc)
    assert d_both == d_bra and d_bra["rows"] == len(bra_only)
    assert hashlib.sha256((tmp_path / "both.parquet").read_bytes()).hexdigest() != hashlib.sha256((tmp_path / "bra.parquet").read_bytes()).hexdigest()


def test_reference_digest_is_versioned_and_x1_gates_use_it_without_sha_literals():
    ref = yaml.safe_load((REPO / "config" / "reference_digests.yaml").read_text(encoding="utf-8"))["spei_bra"]
    assert ref["rows"] == 16095420 and len(ref["digest"]) == 64
    text = (REPO / "scripts" / "x1_gates.py").read_text(encoding="utf-8")
    assert "spei_bra_digest" in text and "reference_digests.yaml" in text
    assert "repro_tmp" not in text and "SPEI_REF" not in text and "x1_scratch" not in text


def test_gpkg_with_different_bytes_but_the_same_content_is_equal_and_a_change_is_not(tmp_path):
    gdf = gpd.GeoDataFrame({"name": ["a", "b"]}, geometry=[Point(0, 0), Point(1, 1)], crs="EPSG:4326")
    a, b, c = tmp_path / "a.gpkg", tmp_path / "b.gpkg", tmp_path / "c.gpkg"
    gdf.to_file(a, layer="l", driver="GPKG")
    gdf.to_file(b, layer="l", driver="GPKG")
    res = G.compare_gpkg(a, b)
    assert res["equal"] and res["layers"]["l"]["geometry_equal"]
    moved = gdf.copy()
    moved.loc[1, "geometry"] = Point(1, 1.0000001)
    moved.to_file(c, layer="l", driver="GPKG")
    r2 = G.compare_gpkg(a, c)
    assert not r2["equal"] and not r2["layers"]["l"]["geometry_equal"] and r2["layers"]["l"]["attributes_equal"]
    other = tmp_path / "d.gpkg"
    gdf.to_file(other, layer="other", driver="GPKG")
    assert G.compare_gpkg(a, other)["layers_equal"] is False
