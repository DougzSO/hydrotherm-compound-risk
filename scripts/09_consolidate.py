"""COMANDO 18: plant-level hazard table (Spec §3 Step 7).

Step 7: `hazards.consolidate.plant_hazards` joins H1 (heat), H2 (drought)
and H4 (Supplementary Information) onto every plant, one row per
(plant, model, scenario, bucket, hazard).

The step only reads already-built parquet files (`plants.parquet`,
`indices_daily.parquet`, `spei.parquet`, `plant_cell.parquet`); no
`groupby(...).transform/apply/rolling` over the full tables (CLAUDE.md
Rule 11) -- `consolidate.py`'s aggregation is `.agg()`/`.mean()` reductions
only.
"""

from pathlib import Path

import pandas as pd

from craei.config import load_paths
from craei.hazards import consolidate


def run_step7(processed_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    inputs = consolidate.load_plant_hazard_inputs(processed_dir)
    hazards, r_d_zeros = consolidate.plant_hazards(
        inputs["plants"], inputs["indices_daily"], inputs["spei"], inputs["plant_cell"]
    )
    hazards.to_parquet(processed_dir / "plant_hazards.parquet", index=False)
    r_d_zeros.to_csv(processed_dir / "plant_hazards_r_d_baseline_zero.csv", index=False)

    plants = inputs["plants"].copy()
    plants["bucket"] = consolidate._assign_bucket(plants)
    print("=== Step 7: plant_hazards.parquet ===")
    print(f"Total rows: {len(hazards)}")
    print("\nRows by bucket x hazard:")
    print(hazards.groupby(["bucket", "hazard"], dropna=False).size().to_string())
    print("\nExpected plant counts by bucket:")
    print(plants["bucket"].value_counts().to_string())

    print("\nNaN counts by hazard (baseline_value/future_value/ratio):")
    nan_report = hazards.groupby("hazard")[["baseline_value", "future_value", "ratio"]].apply(
        lambda d: d.isna().sum()
    )
    print(nan_report.to_string())

    print("\nR_D baseline-zero rate by bucket/country/model/scenario (Action 2):")
    if len(r_d_zeros):
        merged = r_d_zeros.merge(plants[["plant_uid", "country"]], on="plant_uid", how="left")
        counts = merged.groupby(["bucket", "hazard"]).size()
        totals = hazards[hazards["hazard"].str.startswith("f_d_")].groupby(
            ["bucket", "hazard"]
        ).size()
        counts = counts.reindex(totals.index, fill_value=0)
        rate = (counts / totals * 100).round(3)
        print(rate.to_string())
        if (rate > 1.0).any():
            print(
                "\n*** STOP CONDITION (Action 2): R_D baseline-zero rate exceeds 1% in at "
                "least one bucket -- see printed rates above. This needs an author decision "
                "before R_D is used downstream for the affected bucket(s); documented as an "
                "open decision, not resolved here. ***"
            )
    else:
        print("0 rows -- R_D baseline-zero never occurs in this run.")

    return hazards, r_d_zeros


def main() -> None:
    paths = load_paths()
    processed_dir = Path(paths["processed_dir"])

    hazards, r_d_zeros = run_step7(processed_dir)

    print("\n=== Validation (Action 4) ===")
    plants = pd.read_parquet(processed_dir / "plants.parquet")
    plants["bucket"] = consolidate._assign_bucket(plants)
    non_hydro_with_basin_hazard = hazards[
        hazards["hazard"].isin(["f_d_spei12", "f_d_spei3"])
        & hazards["bucket"].isin(
            [consolidate.BUCKET_THERMAL_AIR, consolidate.BUCKET_SOLAR, consolidate.BUCKET_OTHER]
        )
    ]
    print(
        f"Non-hydro/non-water-thermal plants with a SPEI hazard row: {len(non_hydro_with_basin_hazard)} "
        "(must be 0)"
    )
    assert len(non_hydro_with_basin_hazard) == 0

    print("\nDone.")


if __name__ == "__main__":
    main()
