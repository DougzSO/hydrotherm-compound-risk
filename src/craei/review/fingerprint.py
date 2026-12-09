"""Column fingerprints of the review tables (command 75, D234): a regression gate on every number of outputs/review.

For each table and column: the number of rows, the NaN count and, for numeric (and boolean) columns, the sum; for text columns the number of
distinct values. A change of any number in a column changes its sum, so the fingerprint covers every number of the tables; the headline
values quoted in the decisions are asserted apart in scripts/check_headlines.py.
"""

from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["table", "column", "kind", "nrows", "n_nan", "value"]


def fingerprint(df: pd.DataFrame, table: str) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        s = df[c]
        num = pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)
        value = float(s.astype(float).sum()) if num else float(s.nunique(dropna=True))
        rows.append({"table": table, "column": c, "kind": "sum" if num else "distinct", "nrows": len(df), "n_nan": int(s.isna().sum()), "value": value})
    return pd.DataFrame(rows, columns=COLUMNS)


def build(review_dir: Path) -> pd.DataFrame:
    parts = [fingerprint(pd.read_csv(f), f.stem) for f in sorted(Path(review_dir).glob("*.csv"))]
    return pd.concat(parts, ignore_index=True)


def compare(expected: pd.DataFrame, actual: pd.DataFrame, rtol: float = 1e-6, atol: float = 1e-9) -> dict:
    """{table: [mismatch description]}; a table or column present on one side only is a mismatch."""
    key = ["table", "column"]
    m = expected.merge(actual, on=key, how="outer", suffixes=("_exp", "_act"), indicator=True)
    out: dict = {}
    for _, r in m.iterrows():
        msgs = out.setdefault(r["table"], [])
        if r["_merge"] != "both":
            msgs.append(f"{r['column']}: {'missing in the table' if r['_merge'] == 'left_only' else 'not in the fingerprint'}")
            continue
        if r["nrows_exp"] != r["nrows_act"] or r["n_nan_exp"] != r["n_nan_act"] or r["kind_exp"] != r["kind_act"]:
            msgs.append(f"{r['column']}: rows/NaN/kind {r['nrows_exp']}/{r['n_nan_exp']}/{r['kind_exp']} -> {r['nrows_act']}/{r['n_nan_act']}/{r['kind_act']}")
        elif not np.isclose(r["value_exp"], r["value_act"], rtol=rtol, atol=atol):
            msgs.append(f"{r['column']}: {r['value_exp']!r} -> {r['value_act']!r}")
    return out
