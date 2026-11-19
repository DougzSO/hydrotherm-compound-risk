"""Content digest of the Brazil rows of a table (D200 E28).

A file that holds several countries cannot be compared by its sha256 with the file of a Brazil-only run (D200 E24), although the
Brazil rows are identical. The digest is a sha256 over the rows of one country sorted by a key, with the values as float64
(numbers), int64 nanoseconds (dates) or UTF-8 text, so it depends on the content and not on the container (row groups,
compression, metadata). The criterion changes only the scope, never the values.
"""

import hashlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def _column_bytes(s: pd.Series) -> bytes:
    if pd.api.types.is_datetime64_any_dtype(s):
        return s.astype("datetime64[ns]").to_numpy().astype("int64").tobytes()
    if pd.api.types.is_bool_dtype(s):
        return s.to_numpy().astype("int8").tobytes()
    if pd.api.types.is_integer_dtype(s) and not s.isna().any():
        return s.to_numpy().astype("int64").tobytes()
    if pd.api.types.is_numeric_dtype(s):
        a = s.to_numpy(dtype="float64", na_value=np.nan)
        return np.ascontiguousarray(np.where(np.isnan(a), np.nan, a)).astype("<f8").tobytes()  # one NaN pattern
    return "\n".join("\x00NA" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v) for v in s.tolist()).encode("utf-8")


def update_digest(h, df: pd.DataFrame, key: list) -> int:
    """Feed the rows of `df`, sorted by `key`, to the running hash `h`; returns the number of rows."""
    d = df.sort_values(key, kind="mergesort").reset_index(drop=True)
    for c in sorted(d.columns):
        h.update(c.encode("utf-8") + b"\x01")
        h.update(hashlib.sha256(_column_bytes(d[c])).digest())
    h.update(str(len(d)).encode())
    return len(d)


def parquet_rows_digest(path, key: list, by: str, keep=None) -> dict:
    """{"digest", "rows", "columns"} of a parquet file: one chunk per value of `by` (sorted), rows filtered by `keep(df)` (a boolean mask).

    Chunks are read one at a time (the file can be larger than the memory)."""
    path = str(path)
    values = sorted(pq.read_table(path, columns=[by]).column(by).unique().to_pylist())
    h, rows, cols = hashlib.sha256(), 0, None
    for v in values:
        d = pd.read_parquet(path, filters=[(by, "=", v)])
        if keep is not None:
            d = d[keep(d)]
        if len(d):
            h.update(str(v).encode("utf-8") + b"\x02")
            rows += update_digest(h, d, key)
            cols = list(d.columns)
    return {"digest": h.hexdigest(), "rows": rows, "columns": sorted(cols or [])}


def bra_ids(processed_dir) -> dict:
    """Ids of the Brazil rows of spei.parquet from the inventory of `processed_dir`: hydro plant_uid (catchment scale) and the
    "lat_lon" cells of the plant cells and of the catchment weights of the Brazil plants (cell scale)."""
    from pathlib import Path

    p = Path(processed_dir)
    plants = pd.read_parquet(p / "plants.parquet", columns=["plant_uid", "country", "tech_class"])
    bra = plants[plants["country"] == "BRA"]
    pc = pd.read_parquet(p / "plant_cell.parquet")
    cw = pd.read_parquet(p / "catchment_weights.parquet")
    cells = pd.concat([pc[pc["plant_uid"].isin(bra["plant_uid"])][["cell_lat", "cell_lon"]],
                       cw[cw["plant_uid"].isin(bra["plant_uid"])][["cell_lat", "cell_lon"]]]).drop_duplicates()
    return {"catchment": set(bra.loc[bra["tech_class"] == "hydro", "plant_uid"]),
            "cell": {f"{a}_{b}" for a, b in zip(cells["cell_lat"], cells["cell_lon"])}}


def spei_bra_digest(spei_path, processed_dir) -> dict:
    """Digest of the Brazil rows of spei.parquet (the ids come from the inventory next to it)."""
    ids = bra_ids(processed_dir)

    def keep(d):
        return ((d["scale"] == "catchment") & d["id"].isin(ids["catchment"])) | ((d["scale"] == "cell") & d["id"].isin(ids["cell"]))

    return parquet_rows_digest(spei_path, ["id", "model", "scenario", "month", "scale"], "model", keep)
