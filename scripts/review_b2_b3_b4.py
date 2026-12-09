"""Review blocks B2, B3 and B4 (command 68, D223; exploratory post-hoc, no V0 number changes).

B2  joint-episode count, duration, severity and effective sample size of the control pair (SPI-12 x SPI-12, operating
    fleet), from the stored e1_hedge_series.csv. Variant A (baseline P90 of the GCM) for GCM periods, own P90 for W5E5.
B3  the circular-shift test with whole-year lags only (28 shifts for 348 months, 29 for 360), taken from the stored
    e1_shift_years.csv (already computed by scripts/e1_shift_years.py; not recomputed).
B4  Holm adjustment and simultaneous intervals of D over the 5 macro-regions (thermal restricted to a region, hydro national),
    GCM baseline 1985-2014 and W5E5 1986-2014, as in scripts/e1_colocation.py, with a common block bootstrap across regions.
Writes b2_episodes.csv, b3_shift_years.csv and b4_regional_holm.csv to outputs_review_dir.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_colocation as ec  # noqa: E402
import e1_populations as pops  # noqa: E402
import e1_shift_years as sy  # noqa: E402

from craei.config import load_params, load_paths  # noqa: E402
from craei.exposure import hedge  # noqa: E402
from craei.review import robustness as rb  # noqa: E402
from craei.review.tables import write_review_table  # noqa: E402


def b2(tab, prm):
    s = pd.read_csv(tab / "e1_hedge_series.csv")
    h = s[(s["series"] == "H") & (s["channel"] == "spi")].set_index(["model", "period"])
    t = s[(s["series"] == "T") & (s["fleet"] == "operating") & (s["channel"] == "spi")].set_index(["model", "period"])
    rows = []
    for key in sorted(h.index.unique()):
        hs = h.loc[key].sort_values("t")["value"].to_numpy()
        ts = t.loc[key].sort_values("t")["value"].to_numpy()
        base = (key[0], "baseline")
        variant = "A" if key[1] != "observed" else "B"
        qh = hedge.p90_threshold(h.loc[base].sort_values("t")["value"].to_numpy()) if variant == "A" else hedge.p90_threshold(hs)
        qt = hedge.p90_threshold(t.loc[base].sort_values("t")["value"].to_numpy()) if variant == "A" else hedge.p90_threshold(ts)
        st = rb.episode_stats(hs, ts, hedge.events(hs, qh), hedge.events(ts, qt), prm["gap_months"], prm["acf_max_lag"])
        rows.append({"model": key[0], "period": key[1], "variant": variant, **st})
    return pd.DataFrame(rows)


def b3(tab):
    d = pd.read_csv(tab / "e1_shift_years.csv")
    assert (d["n_lags_year"] == d["n_months"] // 12 - 1).all()
    return d.rename(columns={"D": "D_observed"})


def b4(proc, prm):
    p = pops.load_populations(proc)
    th = ec.region_of_plants(proc, p["operating"])
    thr = float(load_params()["drought_spei_threshold"]["value"])
    models = sorted(pd.read_parquet(proc / "spei.parquet", columns=["model"], filters=[("scale", "==", "catchment")])["model"].unique())
    ser = ec.spi_series(proc, p, thr, models)
    regions = sorted(th["macro_region"].unique())
    rows = []
    for i, m in enumerate([*models, "w5e5"]):
        h, tf = ser[m]
        n = len(h)
        cap = th["capacity_mw"].to_numpy()
        t_reg = {r: hedge.weighted_share(tf[(th["macro_region"] == r).to_numpy()], cap[(th["macro_region"] == r).to_numpy()]) for r in regions}
        est = np.array([hedge.joint_metrics(hedge.events(h, hedge.p90_threshold(h)), hedge.events(t_reg[r], hedge.p90_threshold(t_reg[r])))["D"] for r in regions])
        rng = np.random.default_rng([*prm["seed_prefix"], i])
        idx = hedge.mbb_indices(n, prm["block"], prm["n_boot"], rng)
        draws = np.column_stack([hedge._metrics_from_series(h[idx], t_reg[r][idx], None, None)["D"] for r in regions])
        sim = rb.simultaneous_intervals(draws, est, prm["alpha"])
        p_arb, p_yr = [], []
        for r in regions:
            he, ue = hedge.events(h, hedge.p90_threshold(h)), hedge.events(t_reg[r], hedge.p90_threshold(t_reg[r]))
            p_arb.append(sy.p_value(he, ue, range(12, n - 12 + 1))[1])
            p_yr.append(sy.p_value(he, ue, range(12, n - 12 + 1, 12))[1])
        padj_arb, padj_yr = rb.holm(p_arb), rb.holm(p_yr)
        for j, r in enumerate(regions):
            rows.append({"dataset": m, "region": r, "n_months": n, "D": est[j], "p_arbitrary_lags": p_arb[j], "p_holm_arbitrary": padj_arb[j],
                         "p_year_lags": p_yr[j], "p_holm_year": padj_yr[j],
                         "marginal_lo": np.nanpercentile(draws[:, j], 2.5), "marginal_hi": np.nanpercentile(draws[:, j], 97.5),
                         **sim.iloc[j].to_dict()})
    return pd.DataFrame(rows)


def main():
    paths = load_paths()
    tab, proc = Path(paths["outputs_tables_dir"]), Path(paths["processed_dir"])
    prm = {**load_params()["review_b2_episodes"]["value"], **load_params()["review_b4_regions"]["value"]}
    for name, df in (("b2_episodes", b2(tab, prm)), ("b3_shift_years", b3(tab)), ("b4_regional_holm", b4(proc, prm))):
        write_review_table(df, name, paths)
        print(name, df.shape)


if __name__ == "__main__":
    main()
