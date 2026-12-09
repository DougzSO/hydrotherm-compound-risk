"""Writer of the exploratory post-hoc tables (one per block A to E) under `outputs_review_dir`."""

from pathlib import Path

import pandas as pd

STATUS = "exploratory_posthoc"
BLOCKS = ("A", "B", "C", "D", "E")


def write_review_table(df: pd.DataFrame, name: str, paths: dict) -> Path:
    """Write `df` as `<outputs_review_dir>/<name>.csv` (UTF-8, LF) with the post-hoc status column.

    Refuses an empty table and a name that already exists in `outputs_tables_dir` (a V0 table).
    """
    if df.empty:
        raise ValueError(f"review table {name} is empty")
    if (Path(paths["outputs_tables_dir"]) / f"{name}.csv").exists():
        raise FileExistsError(f"{name}.csv exists in outputs_tables_dir (V0); choose another name")
    out = df.copy()
    out["status"] = STATUS
    target = Path(paths["outputs_review_dir"]) / f"{name}.csv"
    out.to_csv(target, index=False, lineterminator="\n", encoding="utf-8")
    return target
