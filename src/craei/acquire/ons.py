"""ONS open data acquisition and comparison with the files already on disk (D184).

`stage` downloads the ONS sources of `config/sources.yaml` (group `ons`) to a staging directory; nothing in
`raw_dir` or `../data` is touched (A2). `compare_ena` and `compare_capacity` report how the staged files differ
from the ones in use (gate G3); adopting a new file is the author's decision.
"""

from pathlib import Path

import pandas as pd

from craei.acquire.core import Options, Source, fetch_all, load_sources, sha256_file

SOURCES_YAML = Path(__file__).resolve().parents[3] / "config" / "sources.yaml"
ENA_KEYS = ["id_subsistema", "ena_data"]


def ons_sources(yaml_path: Path = SOURCES_YAML) -> tuple[list[Source], Options]:
    return load_sources(yaml_path, group="ons")


def stage(out_dir: Path, status_path: Path | None = None, yaml_path: Path = SOURCES_YAML, bar: bool = True):
    """Returns (sources, records, failures)."""
    sources, opt = ons_sources(yaml_path)
    records, failures = fetch_all(sources, out_dir, opt, status_path=status_path, bar=bar)
    return sources, records, failures


def _read_ena(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, sep=";", dtype=str, keep_default_na=False)
    d["id_subsistema"] = d["id_subsistema"].str.strip()
    return d


def _decimals(col: pd.Series) -> int:
    """Largest number of decimals written in a string column (the published precision)."""
    return int(col.str.extract(r"\.(\d+)$")[0].str.len().max() or 0)


def compare_ena(staged_dir: Path, existing_dir: Path, years=range(2000, 2020)) -> pd.DataFrame:
    """Per year, subsystem and value column: daily values that differ.

    `n_differ_exact`: parsed floats not equal (exact equality, the gate criterion). `n_differ_rounded`: the old value
    rounded to the number of decimals of the new file is not equal to it (separates a precision change from a value
    change). `max_abs_diff`: largest absolute difference.
    """
    rows = []
    for y in years:
        a = _read_ena(Path(staged_dir) / f"ENA_DIARIO_SUBSISTEMA_{y}.csv")
        b = _read_ena(Path(existing_dir) / f"ENA_Diario_por_Subsistema-{y}.csv")
        shared = (set(a.columns) & set(b.columns)) - set(ENA_KEYS)
        dec = {c: _decimals(a[c]) for c in shared if c != "nom_subsistema"}
        m = a.merge(b, on=ENA_KEYS, how="outer", suffixes=("_new", "_old"), indicator=True)
        for sub, g in m.groupby("id_subsistema"):
            only_new = int((g["_merge"] == "left_only").sum())
            only_old = int((g["_merge"] == "right_only").sum())
            both = g[g["_merge"] == "both"]
            for c in sorted(shared):
                x, z = both[f"{c}_new"], both[f"{c}_old"]
                if c == "nom_subsistema":
                    n_exact = n_round = int((x.str.strip() != z.str.strip()).sum())
                    mx = float("nan")
                else:
                    xf, zf = pd.to_numeric(x), pd.to_numeric(z)
                    n_exact = int((xf != zf).sum())
                    n_round = int((xf != zf.round(dec[c])).sum())
                    mx = float((xf - zf).abs().max()) if len(both) else float("nan")
                rows.append({"year": y, "id_subsistema": sub, "column": c, "n_both": len(both), "n_differ_exact": n_exact,
                             "n_differ_rounded": n_round, "max_abs_diff": mx, "n_only_new": only_new, "n_only_old": only_old})
        for c in sorted(set(a.columns) ^ set(b.columns)):
            rows.append({"year": y, "id_subsistema": "*", "column": c, "n_both": 0, "n_differ_exact": -1, "n_differ_rounded": -1,
                         "max_abs_diff": float("nan"), "n_only_new": int(c in a.columns), "n_only_old": int(c in b.columns)})
    return pd.DataFrame(rows)


def compare_capacity(staged: Path, existing: Path) -> dict:
    """sha256 equality and, when different, row-level difference of the two capacity files."""
    sa, sb = sha256_file(staged), sha256_file(existing)
    a, b = pd.read_parquet(staged), pd.read_parquet(existing)
    out = {"sha_equal": sa == sb, "sha_new": sa, "sha_old": sb, "rows_new": len(a), "rows_old": len(b),
           "cols_new": list(a.columns), "cols_old": list(b.columns)}
    if list(a.columns) == list(b.columns):
        ka = a.astype(str).agg("|".join, axis=1)
        kb = b.astype(str).agg("|".join, axis=1)
        out["rows_only_new"] = int((~ka.isin(set(kb))).sum())
        out["rows_only_old"] = int((~kb.isin(set(ka))).sum())
        out["frames_equal"] = bool(a.equals(b))
    return out
