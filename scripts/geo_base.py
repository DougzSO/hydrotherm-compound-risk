"""O26: fetch Natural Earth (public domain) via cartopy and keep Brazil layers.

Also builds the article map layers from GADM 4.1 (Phase 9): `brazil_admin0_gadm` and `brazil_admin1_gadm` in
`gadm_brazil.gpkg`, simplified at 0.01 degree, state postal code from HASC_1. GADM is not redistributable:
the gpkg stays outside any public archive (see docs/OPEN_ITEMS.md).

`gadm_brazil.gpkg` is a pinned input (`pinned_inputs` in config/pipeline.yaml): by default this script (copying it first from `geo_pinned_dir_readonly`, read-only, when the geo root lacks it) only checks its
sha256 against the pin and leaves the file untouched. `--rebuild-gadm` rebuilds it from `gadm_bra_dir` with the code
below, which does not reproduce the pinned file (docs/baseline/REPRO_PROOF.md), so the pin must be updated after a rebuild.
"""

import hashlib
import sys
from datetime import date
from pathlib import Path

import geopandas as gpd
import shapely
import yaml
from cartopy.io import shapereader

from craei.config import CONFIG_DIR, load_paths


def fetch(name):
    path = shapereader.natural_earth(resolution="10m", category="cultural", name=name)
    return gpd.read_file(path), path


def pick(gdf, col):
    low = {c.lower(): c for c in gdf.columns}
    return low[col.lower()]


GADM_TOLERANCE = 0.01  # degrees


def build_gadm(out):
    """GADM 4.1 country and state layers, lightly simplified; states keep their shared borders."""
    src = Path(load_paths()["gadm_bra_dir"])
    a0 = gpd.read_file(src / "gadm41_BRA_0_mainland.shp")
    a1 = gpd.read_file(src / "gadm41_BRA_1_mainland.shp")
    assert len(a0) == 1 and len(a1) == 27, (len(a0), len(a1))
    a0["geometry"] = a0.geometry.simplify(GADM_TOLERANCE, preserve_topology=True)
    simp = shapely.coverage_simplify(a1.geometry.to_numpy(), GADM_TOLERANCE)
    a1 = a1.assign(geometry=gpd.GeoSeries(simp, index=a1.index, crs=a1.crs))
    a1["postal"] = a1["HASC_1"].str[-2:]
    a1 = a1[["GID_1", "NAME_1", "postal", "geometry"]]
    assert a1["postal"].nunique() == 27 and a1.geometry.is_valid.all() and a0.geometry.is_valid.all()
    gpkg = out / "gadm_brazil.gpkg"
    a0.to_file(gpkg, layer="brazil_admin0_gadm", driver="GPKG")
    a1.to_file(gpkg, layer="brazil_admin1_gadm", driver="GPKG")
    note = "\n".join([
        "GADM 4.1 Brazil, mainland (gadm41_BRA_0_mainland, gadm41_BRA_1_mainland), simplified "
        + str(GADM_TOLERANCE) + " degree on " + str(date.today()) + ".",
        "GADM licence: free for academic and non-commercial use, redistribution not allowed (gadm.org/license).",
        "Do not include this file in any public archive; cite and obtain from gadm.org.", ""])
    (out / "SOURCE_GADM.txt").write_text(note, encoding="utf-8")
    print("gadm admin0 / admin1:", len(a0), len(a1), "| written:", gpkg)


def check_pinned_gadm(out):
    """Fail unless gadm_brazil.gpkg is present and equals the sha256 pinned in config/pipeline.yaml."""
    with open(Path(CONFIG_DIR) / "pipeline.yaml", encoding="utf-8") as fh:
        pins = {p["token"]: p for p in yaml.safe_load(fh)["pinned_inputs"]}
    pin = pins["geo:gadm_brazil.gpkg"]
    gpkg = out / "gadm_brazil.gpkg"
    if not gpkg.exists():
        raise SystemExit(f"pinned input missing: {gpkg} (restore it, or run with --rebuild-gadm and update the pin)")
    h = hashlib.sha256()
    with open(gpkg, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != pin["sha256"]:
        raise SystemExit(f"pinned input changed: {gpkg} sha256 {h.hexdigest()} != pin {pin['sha256']}")
    print("pinned gadm_brazil.gpkg: sha256 matches the pin of", pin["date"])


def place_pinned_gadm(out, src_dir):
    """Copy the pinned gadm_brazil.gpkg from a read-only input folder (`geo_pinned_dir_readonly`) into the geo root, only if its
    sha256 equals the pin; an existing file in the geo root is never overwritten."""
    dst = out / "gadm_brazil.gpkg"
    if dst.exists() or not src_dir:
        return False
    src = Path(src_dir) / "gadm_brazil.gpkg"
    if not src.exists():
        raise SystemExit(f"geo_pinned_dir_readonly set but {src} does not exist")
    with open(Path(CONFIG_DIR) / "pipeline.yaml", encoding="utf-8") as fh:
        pin = {p["token"]: p for p in yaml.safe_load(fh)["pinned_inputs"]}["geo:gadm_brazil.gpkg"]
    h = hashlib.sha256()
    with open(src, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != pin["sha256"]:
        raise SystemExit(f"pinned input source {src}: sha256 {h.hexdigest()} != pin {pin['sha256']}; not copied")
    import shutil
    shutil.copyfile(src, dst)
    print("pinned gadm_brazil.gpkg copied from", src)
    return True


def main():
    out = Path(load_paths()["processed_dir"]).parent / "external" / "geo"
    out.mkdir(parents=True, exist_ok=True)
    ctry, p0 = fetch("admin_0_countries")
    adm1, p1 = fetch("admin_1_states_provinces")
    bra = ctry[ctry[pick(ctry, "ADM0_A3")] == "BRA"]
    sam = ctry[ctry[pick(ctry, "CONTINENT")] == "South America"]
    bra1 = adm1[adm1[pick(adm1, "adm0_a3")] == "BRA"]
    gpkg = out / "natural_earth_brazil.gpkg"
    bra.to_file(gpkg, layer="brazil_admin0", driver="GPKG")
    sam.to_file(gpkg, layer="southamerica_admin0", driver="GPKG")
    bra1.to_file(gpkg, layer="brazil_admin1", driver="GPKG")
    note = (
        "Natural Earth 10m cultural: admin_0_countries, admin_1_states_provinces.\n"
        "Fetched via cartopy on " + str(date.today()) + ". Terms: public domain\n"
        "(naturalearthdata.com/about/terms-of-use). Source files: " + str(p0)
        + " ; " + str(p1) + "\n"
    )
    (out / "SOURCE.txt").write_text(note, encoding="utf-8")
    print("brazil admin0:", len(bra), "| south america admin0:", len(sam),
          "| brazil admin1:", len(bra1))
    print("crs:", bra.crs, "| bounds:", [round(v, 2) for v in bra.total_bounds])
    print("states sample:", sorted(bra1[pick(bra1, "name")])[:5])
    print("written:", gpkg)
    if "--rebuild-gadm" in sys.argv:
        build_gadm(out)
    else:
        place_pinned_gadm(out, load_paths().get("geo_pinned_dir_readonly"))
        check_pinned_gadm(out)


if __name__ == "__main__":
    main()