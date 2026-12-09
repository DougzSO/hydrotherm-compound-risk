"""E5 (command 67, D222): PCH and CGH of the ANEEL SIGA snapshot versus the UHEs of the inventory, by macro-region.

Reads the stored SIGA snapshot (sha256 verified) and plants.parquet; writes e5_siga_small_hydro.csv to outputs_review_dir.
Exploratory post-hoc; nothing in V0 changes.
"""

from pathlib import Path

import geopandas as gpd
import pandas as pd
import yaml

from craei.acquire.verify import verify_registered
from craei.config import CONFIG_DIR, geo_gpkg, load_paths
from craei.geo.state_assignment import add_macro_region, assign_state
from craei.review.siga import load_siga_hydro, regional_table
from craei.review.tables import write_review_table


def main():
    paths = load_paths()
    macro = yaml.safe_load((CONFIG_DIR / "params.yaml").read_text(encoding="utf-8"))["brazil_macroregion_map"]["value"]
    csv = Path(paths["raw_dir"]) / "validation" / "aneel_siga" / "siga-empreendimentos-geracao-diario.csv"
    verify_registered("aneel_siga", csv)
    siga = load_siga_hydro(csv, macro)
    plants = pd.read_parquet(Path(paths["processed_dir"]) / "plants.parquet")
    hy = plants[(plants["country"] == "BRA") & (plants["tech_class"] == "hydro") & (plants["fleet"] == "operating")]
    admin1 = gpd.read_file(geo_gpkg(), layer="brazil_admin1")
    hy = add_macro_region(assign_state(hy, admin1), macro, postal_col="state_postal")
    t = regional_table(siga, hy)
    write_review_table(t, "e5_siga_small_hydro", paths)
    print(t.round(2).to_string())


if __name__ == "__main__":
    main()
