"""Null-model pieces used by the fleet null (w4_fleet_null.py, x5, w6_nonmonotonicity).

Copied without change of logic from scripts/w4c_spi_vs_spei.py (GROUPS, HAZARDS, load_fd) and
scripts/w4i_null_mw_ci.py (COUNTRY, N_MONTHS, BLOCK, RD_TH, pool_arrays, draw, plant_model_arrays,
share_pct), so that the active path does not import the old block-bootstrap null family
(D200, O57). The old scripts stay as they are until the quarantine step.
"""

import numpy as np
import pandas as pd

from craei.countries import iso as country_iso
from craei.hazards import null_model as nm

COUNTRY = country_iso()
N_MONTHS, BLOCK = 360, 12
RD_TH = 2.0

GROUPS = {
    "hydro": {"tech_class": "hydro", "buckets": ["hydro_reservoir", "hydro_run_of_river"]},
    "thermal_water_dependent": {"tech_class": "thermal_water_dependent",
                                 "buckets": ["thermal_water_dependent"]},
}
HAZARDS = {"spei": "f_d_spei12", "spi": "f_d_spi12"}


def load_fd(proc, plant_uids, hazard_name, buckets):
    cols = ["plant_uid", "bucket", "model", "scenario", "hazard",
            "baseline_value", "future_value", "ratio"]
    h = pd.read_parquet(proc / "plant_hazards.parquet", columns=cols)
    h = h[(h["hazard"] == hazard_name) & h["bucket"].isin(buckets)
          & h["plant_uid"].isin(set(plant_uids))]
    return h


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
