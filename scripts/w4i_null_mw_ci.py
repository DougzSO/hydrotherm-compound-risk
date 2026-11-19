"""Capacity-weighted null and uncertainty interval for the excess over the null.

Two checks on the block-12 null of w4_null.py / w4c_null_thermal.py / w4c_null_spi.py:

1. Weighting. The headline null draws each member of a pair from the pool with equal
   probability per series, but the observed share is capacity-weighted. Here the same
   draw is repeated with probability proportional to operating capacity (hydro: plant
   capacity, Itaipu b; thermal: capacity of the water-dependent plants in the cell),
   next to an equal-weight draw made by the same code, for SPEI-12 and SPI-12.
2. Interval. For each group x hazard x scenario, the excess (observed median share across
   models minus null rate) gets a 95% interval from a cluster bootstrap over plants
   (all models of a plant move together; capacity-weighted shares recomputed per model,
   then the median across models) and a normal draw for the Monte Carlo error of the null.

The headline null (w4c_spi_vs_spei.csv) is NOT changed. Output: w4i_null_mw_ci.csv.

Note: the interval treats assets as independent (AUDIT_DEFECTS D1); it will be replaced.
Operating fleet, SPEI <= -1.5, R_D >= 2, block 12.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from craei.config import load_paths
from craei.countries import iso as country_iso
from craei.exposure.heat_levels import with_itaipu_versions
from craei.hazards import drought_levels as dl
from craei.hazards import null_model as nm

sys.path.insert(0, str(Path(__file__).parent))
import w4c_spi_vs_spei as sv  # noqa: E402

COUNTRY = country_iso()
SEED, N_SIM, N_MONTHS, BLOCK = 23, 20000, 360, 12
N_BOOT = 2000
SPEI_TH, RD_TH = -1.5, 2.0
VALUE_COLS = {"spei": "SPEI_12", "spi": "SPI_12"}
SCENARIOS = ("ssp126", "ssp370", "ssp585")


def pool_arrays(proc, group, value_col, ids):
    scale = "catchment" if group == "hydro" else "cell"
    cols = ["id", "model", "period", "scale", "month", value_col]
    flt = [("scale", "==", scale), ("period", "==", "baseline")]
    df = pd.read_parquet(proc / "spei.parquet", columns=cols, filters=flt)
    pool, keys = nm.build_series_pool(df, ids, N_MONTHS, value_col=value_col)
    return np.vstack(pool), keys


def draw(pool_arr, cdf, n_sim, rng):
    """(n_sim, N_MONTHS) block-resampled series, members chosen by the cumulative weights."""
    idx = np.minimum(np.searchsorted(cdf, rng.random(n_sim)), len(cdf) - 1)
    starts = rng.integers(0, N_MONTHS - BLOCK + 1, size=(n_sim, N_MONTHS // BLOCK))
    cols = (starts[:, :, None] + np.arange(BLOCK)).reshape(n_sim, N_MONTHS)
    return pool_arr[idx[:, None], cols]


def null_rate(pool_arr, weights, seed):
    cdf = np.cumsum(weights / weights.sum())
    rng = np.random.default_rng(seed)
    base = draw(pool_arr, cdf, N_SIM, rng)
    fut = draw(pool_arr, cdf, N_SIM, rng)
    t = nm.null_rate_table(base, fut, [SPEI_TH], [RD_TH]).iloc[0]
    p, n = float(t["pct_rd_ge"]), int(t["n_rd_defined"])
    return p, 100.0 * np.sqrt(p / 100.0 * (1 - p / 100.0) / n)


def plant_model_arrays(d, scenario):
    """Per plant: capacity (n,), and (n, n_models) defined / R_D>=2 indicators."""
    s = d[d["scenario"] == scenario]
    models = sorted(s["model"].unique())
    cap = s.groupby("plant_uid")["capacity_mw"].sum()
    uids = cap.index
    defined = np.zeros((len(uids), len(models)))
    ge = np.zeros_like(defined)
    for j, m in enumerate(models):
        r = s[s["model"] == m].groupby("plant_uid")["ratio"].first().reindex(uids)
        defined[:, j] = r.notna().to_numpy()
        ge[:, j] = (r >= RD_TH).fillna(False).to_numpy()
    return cap.to_numpy(float), defined, ge


def share_pct(w, cap, defined, ge):
    """Capacity-weighted share (%) with R_D>=2 among defined, per model; w are plant counts."""
    num = (w * cap) @ ge
    den = (w * cap) @ defined
    return 100.0 * num / den


def excess_interval(cap, defined, ge, p_null, se_null, rng):
    point = share_pct(np.ones(len(cap)), cap, defined, ge)
    boots = np.empty(N_BOOT)
    for b in range(N_BOOT):
        w = rng.multinomial(len(cap), np.full(len(cap), 1.0 / len(cap)))
        boots[b] = np.median(share_pct(w, cap, defined, ge)) - rng.normal(p_null, se_null)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, lo, hi


def main():
    paths = load_paths()
    proc, tab = Path(paths["processed_dir"]), Path(paths["outputs_tables_dir"])

    units = pd.read_parquet(proc / "plant_units.parquet")
    units = units[(units["country"] == COUNTRY)
                  & units["tech_class"].isin(["hydro", "thermal_water_dependent"])].reset_index(drop=True)
    units["uid"] = units.index
    plants = pd.read_parquet(proc / "plants.parquet",
                             columns=["plant_uid", "plant_name", "country", "capacity_mw"])
    uv = with_itaipu_versions(units, dl.find_plant(plants, COUNTRY, "itaipu", 14000.0))
    valid_tw = set(pd.read_parquet(proc / "plant_hazards.parquet", columns=["plant_uid", "bucket"])
                   .loc[lambda x: x["bucket"] == "thermal_water_dependent", "plant_uid"])
    plant_cell = pd.read_parquet(proc / "plant_cell.parquet", columns=["plant_uid", "cell_lat", "cell_lon"])
    plant_cell["cell_id"] = plant_cell["cell_lat"].astype(str) + "_" + plant_cell["cell_lon"].astype(str)

    rows = []
    for group, spec in sv.GROUPS.items():
        subset = uv[uv["tech_class"] == spec["tech_class"]]
        subset = subset[subset["itaipu"] == ("b" if group == "hydro" else "na")]
        if group == "thermal_water_dependent":
            subset = subset[subset["plant_uid"].isin(valid_tw)]
        oper = subset[subset["fleet"] == "operating"]

        # Pool weights: operating capacity of the site (plant or cell).
        site = oper.groupby("plant_uid")["capacity_mw"].sum()
        if group == "thermal_water_dependent":
            cell_cap = site.rename("cap").reset_index().merge(plant_cell, on="plant_uid")
            ids = set(plant_cell[plant_cell["plant_uid"].isin(subset["plant_uid"])]["cell_id"])
            site = cell_cap.groupby("cell_id")["cap"].sum()
        else:
            ids = set(subset["plant_uid"])

        for hz_label, hazard_name in sv.HAZARDS.items():
            pool_arr, keys = pool_arrays(proc, group, VALUE_COLS[hz_label], ids)
            w_mw = np.array([site.get(k[0], 0.0) for k in keys], float)
            p_eq, se_eq = null_rate(pool_arr, np.ones(len(keys)), [SEED, 1])
            p_mw, se_mw = null_rate(pool_arr, w_mw, [SEED, 2])
            print(f"{group}/{hz_label}: pool {len(keys)} series; null equal {p_eq:.2f} "
                  f"(se {se_eq:.2f}), capacity-weighted {p_mw:.2f} (se {se_mw:.2f})")

            fd = sv.load_fd(proc, subset["plant_uid"], hazard_name, spec["buckets"])
            d = dl.unit_drought_frame(oper, fd)
            for k, scenario in enumerate(SCENARIOS):
                cap, defined, ge = plant_model_arrays(d, scenario)
                rng = np.random.default_rng([SEED, 3, k])
                se = se_mw
                point, lo, hi = excess_interval(cap, defined, ge, p_mw, se, rng)
                obs_m = share_pct(np.ones(len(cap)), cap, defined, ge)
                rows.append({
                    "group": group, "hazard": hz_label, "scenario": scenario,
                    "n_plants": len(cap), "n_models": defined.shape[1],
                    "null_equal_pct": p_eq, "null_equal_se": se_eq,
                    "null_mw_pct": p_mw, "null_mw_se": se_mw,
                    "obs_median_pct": float(np.median(obs_m)),
                    "excess_equal_median_pp": float(np.median(obs_m)) - p_eq,
                    "excess_mw_median_pp": float(np.median(obs_m)) - p_mw,
                    "excess_mw_min_pp": float(obs_m.min()) - p_mw,
                    "excess_mw_max_pp": float(obs_m.max()) - p_mw,
                    "ci95_lo_pp": lo, "ci95_hi_pp": hi,
                })
    out = pd.DataFrame(rows)
    out.to_csv(tab / "w4i_null_mw_ci.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(2).to_string(index=False))
    print(f"\nwritten: w4i_null_mw_ci.csv ({len(out)} rows)")


if __name__ == "__main__":
    main()
