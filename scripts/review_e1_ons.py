"""E1 (command 67, D222): download ONS open data 2000-2024 with a manifest and write the monthly table.

Writes <review_dir>/ons/{manifest.json, ena|ear|balance/*}, and under outputs_review_dir:
e1_ons_monthly.csv (subsystem x month), e1_ons_quality.csv, e1_ons_manifest.csv (sha256 and access date).
Exploratory post-hoc; nothing in V0 changes.
"""

from pathlib import Path

import pandas as pd

from craei.config import load_paths
from craei.manifest import Manifest
from craei.review import ons
from craei.review.tables import write_review_table

YEARS = range(2000, 2025)


def main():
    paths = load_paths()
    ons_dir = Path(paths["review_dir"]) / "ons"
    manifest = Manifest(ons_dir / "manifest.json")
    entries = ons.download_all(ons_dir, YEARS, manifest)
    write_review_table(pd.DataFrame(entries), "e1_ons_manifest", paths)
    m = ons.monthly_table(ons_dir, YEARS)
    write_review_table(m, "e1_ons_monthly", paths)
    write_review_table(ons.quality(m), "e1_ons_quality", paths)
    print(f"{len(entries)} files, {len(m)} subsystem-months")


if __name__ == "__main__":
    main()
