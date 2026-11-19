"""Acquisition of the Natural Earth 10 m coastline by code (D189 H8, A1 to A5) and its comparison with the copy in use.

Downloads the `ne_10m_coastline` source of `config/sources.yaml` (group naturalearth) into `<isimip_staging_dir>/natural_earth`
with SOURCE.json (URL, UTC date, sha256, bytes, status, licence, code commit). Nothing in `raw_dir` is touched (A2): the staged
zip is compared with `raw_dir/boundaries/ne_10m_coastline.zip` and the shapefile members of both are compared by sha256.
Not a pipeline phase (network). Usage: python scripts/x7_coast_acquire.py
"""

import hashlib
import json
import sys
import zipfile
from pathlib import Path

from craei.acquire.core import fetch_all, load_sources, sha256_file
from craei.config import load_paths

YAML = Path(__file__).resolve().parents[1] / "config" / "sources.yaml"


def member_hashes(z: Path) -> dict:
    with zipfile.ZipFile(z) as f:
        return {n: hashlib.sha256(f.read(n)).hexdigest() for n in sorted(f.namelist())}


def main() -> int:
    paths = load_paths()
    out = Path(paths["isimip_staging_dir"]) / "natural_earth"
    sources, opt = load_sources(YAML, group="naturalearth")
    records, failures = fetch_all(sources, out, opt, status_path=out / "status.json", bar=False)
    print("failures:", failures)
    if failures:
        return 1
    staged = out / "ne_10m_coastline.zip"
    live = Path(paths["raw_dir"]) / "boundaries" / "ne_10m_coastline.zip"
    rec = json.loads((out / "SOURCE.json").read_text(encoding="utf-8"))["files"]["ne_10m_coastline.zip"]
    print("staged:", rec["url"], rec["bytes"], rec["sha256"], "licence:", rec["license"], "fallback_of:", rec.get("fallback_of"))
    print("live  :", live, live.stat().st_size, sha256_file(live))
    print("zip sha256 equal:", sha256_file(staged) == sha256_file(live))
    a, b = member_hashes(staged), member_hashes(live)
    for n in sorted(set(a) | set(b)):
        print(f"  {n}: staged {'-' if n not in a else a[n][:12]} live {'-' if n not in b else b[n][:12]} {'SAME' if a.get(n) == b.get(n) else 'DIFF'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
