"""Fingerprint of the review tables (command 75, D234): `--write` regenerates config/review_fingerprint.csv, otherwise the tables are compared with it.

The file is written only on request, after the author accepts a change of the review tables; check_headlines.py compares without writing.
"""

import sys
from pathlib import Path

import pandas as pd

from craei.config import load_paths
from craei.review import fingerprint as fp

OUT = Path(__file__).resolve().parents[1] / "config" / "review_fingerprint.csv"


def main() -> int:
    actual = fp.build(Path(load_paths()["outputs_review_dir"]))
    if "--write" in sys.argv:
        actual.to_csv(OUT, index=False, lineterminator="\n", float_format="%.12g")
        print(f"wrote {OUT}: {len(actual)} columns of {actual['table'].nunique()} tables")
        return 0
    bad = {t: m for t, m in fp.compare(pd.read_csv(OUT), actual).items() if m}
    print(f"{len(bad)} tables differ" if bad else "all tables match the fingerprint")
    for t, m in bad.items():
        print(t, m[:3])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
