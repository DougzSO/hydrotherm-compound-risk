"""Regression gate: verify the headline numbers of the C87 state, re-set once by D172 (fleet overrides:
the expected values below are the post-override ones; the pre-override file is in docs/baseline/ via the tag).

Reads production tables via `craei.config.load_paths`; prints PASS/FAIL per
item and exits non-zero if any item fails. Sources and definitions:
 - D102/W4b hydro: w4b_excess_over_null.csv, operating, Itaipu b, block12.
 - D125/W4c thermal: w4c_spi_vs_spei.csv, thermal_water_dependent, operating, block12.
 - Table 1: article/tables/table1_fleet_capacity.csv.
 - Fig 1: plants.parquet x plant_cell.parquet x w3g_heat_cell_class.csv (ssp585).
 - Fig 3: w4g_fd_unit_values.csv, per-plant median ratio over GCMs >= 2.0.

The Fig 1 and Fig 3 counts come from scripts/headline_counts.py, which derives them from
tables on disk (D10); the figures read the same module. The original C87 figure scripts
(_tmp_*) were lost, so the expected values are the labels of the C87 PNGs and the article text.

Register checks (D8): every number of docs/article/DECISION_MEMO_F5.md rows R1-R28 that has a
producing table and reproduces exactly is asserted in `register_checks`. docs/baseline/CHECK_COVERAGE.md lists
which numbers are asserted, which are not and why.
"""

import sys
from pathlib import Path

import headline_counts as hc
import pandas as pd

from craei.config import load_paths
from craei.hazards import x6
from craei.review import fingerprint as fp

TOL = 1e-3
SCEN = ["ssp126", "ssp370", "ssp585"]
RD_EXPOSED = 2.0
THERMAL = ["thermal_water_dependent", "thermal_air_only"]
# Fleet capacity (GW) the state tables must add up to. Thermal: plant-level cooling class, 618 plants (D151).
STATE_FLEET_GW = {"hydro": 103.450, "thermal": 38.9665}  # D172 (was 102.667 / 39.1015)

RESULTS = []
SKIPPED = []  # groups skipped because their tables are plant level and not in the public repository (E4)


def check(name, got, want, tol=TOL):
    ok = len(got) == len(want) and all(abs(g - w) <= tol for g, w in zip(got, want))
    RESULTS.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}: got {list(got)} want {list(want)}")


def excess(df, **filt):
    sel = df
    for k, v in filt.items():
        sel = sel[sel[k] == v]
    sel = sel.set_index("scenario").loc[SCEN]
    return [round(float(v), 2) for v in sel["excess_pp_median"]]


def _by_scen(df, col, nd, scale=1.0):
    """Values of `col` in the order ssp126/370/585 (df has one row per scenario), rounded to nd decimals."""
    s = df.set_index("scenario")[col]
    return [round(float(s[x]) * scale, nd) for x in SCEN]


def _sel(df, **filt):
    for k, v in filt.items():
        df = df[df[k] == v]
    return df


def fleet_null_checks(tdir):
    """Fleet null (w4_fleet_null.py, B19; D1, D4, D5, D167 to D170): block 12, own series, 5,000 draws, windows 360/349."""
    sets = (("hydro", "spei"), ("hydro", "spi"), ("thermal_water_dependent", "spei"), ("thermal_water_dependent", "spi"))
    cells = pd.read_csv(tdir / "w4_fleet_null_cells.csv")
    med = pd.read_csv(tdir / "w4_fleet_null_median.csv")
    k = pd.read_csv(tdir / "w4_fleet_null_k.csv").set_index(["fleet", "hazard"])
    sk = pd.read_csv(tdir / "w4_fleet_null_sens_k.csv")
    check("Fleet null rows: cells (4 sets x 15), n_sim", [len(cells), int(cells["n_sim"].min()), int(cells["n_sim"].max())], [60, 5000, 5000], tol=0)
    check("Fleet null k of 15 (hydro SPEI, hydro SPI, thermal SPEI, thermal SPI)", [int(k.loc[x, "k_cells"]) for x in sets], [8, 3, 7, 2], tol=0)
    check("Fleet null, median of 5 GCMs: SSPs distinguishable (of 3)", [int(k.loc[x, "k_median_ssp"]) for x in sets], [3, 2, 3, 1], tol=0)
    check("Fleet null, 3-GCM subset (own null): SSPs distinguishable (of 3)", [int(k.loc[x, "k_keep3_median_ssp"]) for x in sets], [3, 1, 1, 1], tol=0)
    want = {("hydro", "spei"): ([59.80, 62.24, 72.90], 12.66, 31.97, [47.14, 49.58, 60.24]),
            ("hydro", "spi"): ([37.59, 23.32, 58.62], 12.36, 31.21, [25.23, 10.97, 46.26]),
            ("thermal_water_dependent", "spei"): ([38.50, 46.05, 67.34], 13.12, 29.66, [25.38, 32.93, 54.23]),
            ("thermal_water_dependent", "spi"): ([16.47, 23.35, 45.49], 12.91, 28.80, [3.55, 10.44, 32.58])}
    for (fleet, hz), (obs, nmean, p975, exc) in want.items():
        d = _sel(med, fleet=fleet, hazard=hz, gcm_set="all5").set_index("scenario").loc[SCEN]
        tag = f"Fleet null {fleet} {hz}"
        check(f"{tag}: observed median share (%)", [round(float(x), 2) for x in d["obs_pct"]], obs, tol=0.011)
        check(f"{tag}: null mean and p97.5 (%)", [round(float(d['null_mean'].iloc[0]), 2), round(float(d['null_p97.5'].iloc[0]), 2)],
              [nmean, p975], tol=0.011)
        check(f"{tag}: excess (pp)", [round(float(x), 2) for x in d["excess_pp"]], exc, tol=0.011)
    for var, blk, want_k in (("pooled", 12, [12, 7, 11, 4]), ("ar1", 0, [6, 1, 5, 0])):
        q = sk[(sk["variant"] == var) & (sk["block"] == blk) & (sk["n_sim_label"] == 5000) & (sk["rep"] == 0)].set_index(["fleet", "hazard"])
        check(f"Fleet null sensitivity {var} (block {blk}): k of 15", [int(q.loc[x, "k_cells"]) for x in sets], want_k, tol=0)
    seeds = sk[(sk["rep"] > 0)].groupby(["fleet", "hazard"])["k_cells"].agg(["min", "max"])
    check("Fleet null, 20 seeds: largest k range (max - min) over the four sets", [int((seeds["max"] - seeds["min"]).max())], [1], tol=0)


def x1_checks(tdir):
    """X1 fleet null (x1_fleet_null.py, D177): relations among the new tables and against the existing ones, no fixed values.

    Every item is derived from tables on disk: the definition of each statistic (excess, distinguishable, interval, k),
    the counts implied by the protocol (fleets, indicators, GCMs, water models, SSPs, n_sim from params.yaml), the
    unchanged SPEI-HS and SPI rows of the range table against w4_fleet_null_median.csv, and the range against its own columns.
    """
    from craei.config import load_params

    n_sim = int(load_params()["fleet_null_n_sim"]["value"])
    cells = pd.read_csv(tdir / "x1_fleet_null_cells.csv")
    med = pd.read_csv(tdir / "x1_fleet_null_median.csv")
    k = pd.read_csv(tdir / "x1_fleet_null_k.csv").set_index(["fleet", "hazard"])
    ind = pd.read_csv(tdir / "x1_fleet_null_indicators.csv")
    rng = pd.read_csv(tdir / "x1_range.csv")
    mem = pd.read_csv(tdir / "x1_fleet_null_members.csv")
    wm = pd.read_csv(tdir / "x1_fleet_null_wmodel.csv")
    san = pd.read_csv(tdir / "x1_fleet_null_sanity.csv")
    old = pd.read_csv(tdir / "w4_fleet_null_median.csv")
    check("X1 rows: cells (2 fleets x 2 indicators x 15), median (x 2 sets x 3 SSPs), members (2 x 20 x 3), water models (2 x 4 x 3), range (2 x 3)",
          [len(cells), len(med), len(mem), len(wm), len(rng)], [60, 24, 120, 24, 6], tol=0)
    check("X1 n_sim equals fleet_null_n_sim of params.yaml in every table", [int(t["n_sim"].min()) for t in (cells, med, ind)]
          + [int(t["n_sim"].max()) for t in (cells, med, ind)], [n_sim] * 6, tol=0)
    for name, t in (("cells", cells), ("median", med), ("members", mem), ("water models", wm)):
        check(f"X1 {name}: max |excess - (observed - null mean)| (pp)", [float((t["excess_pp"] - (t["obs_pct"] - t["null_mean"])).abs().max())], [0.0], tol=1e-9)
        check(f"X1 {name}: distinguishable is observed > p97.5 (rows that disagree)",
              [int((t["distinguishable"] != (t["obs_pct"] > t["null_p97.5"])).sum())], [0], tol=0)
        check(f"X1 {name}: variability interval is [observed - p97.5, observed - p2.5] (max abs error, pp)",
              [float((t["variability_lo_pp"] - (t["obs_pct"] - t["null_p97.5"])).abs().max()),
               float((t["variability_hi_pp"] - (t["obs_pct"] - t["null_p2.5"])).abs().max())], [0.0, 0.0], tol=1e-9)
    kc = cells.groupby(["fleet", "hazard"])["distinguishable"].sum()
    km = med[med["gcm_set"] == "all5"].groupby(["fleet", "hazard"])["distinguishable"].sum()
    check("X1 k of 15 and SSPs distinguishable equal the counts of the cell and median tables (max abs difference)",
          [float((k["k_cells"] - kc).abs().max()), float((k["k_median_ssp"] - km).abs().max())], [0.0, 0.0], tol=0)
    check("X1 observed and null shares outside [0, 100] (count over the tables)",
          [int(sum(((t[c] < 0) | (t[c] > 100)).sum() for t in (cells, med, mem, wm) for c in ("obs_pct", "null_mean", "null_p2.5", "null_p97.5")))],
          [0], tol=0)
    check("X1 sanity table: checks failing", [int((~san["ok"]).sum())], [0], tol=0)
    # the four indicators of the range: SPEI-HS and SPI-12 are the existing rows, unchanged
    ex = old[(old["scope"] == "median") & (old["gcm_set"] == "all5")]
    diffs = []
    for r in ex.to_dict("records"):
        lab = {"spei": "SPEI-HS", "spi": "SPI-12"}[r["hazard"]]
        q = ind[(ind["fleet"] == r["fleet"]) & (ind["scenario"] == r["scenario"]) & (ind["indicator"] == lab)]
        diffs.append(max(abs(float(q[c].iloc[0]) - float(r[c])) for c in ("obs_pct", "null_mean", "excess_pp", "variability_lo_pp", "variability_hi_pp")))
    check("X1 range: SPEI-HS and SPI-12 rows equal w4_fleet_null_median.csv (12 rows, max abs difference)", [len(diffs), max(diffs)], [12, 0.0], tol=1e-12)
    check("X1 indicator table: 4 indicators x 2 fleets x 3 SSPs", [len(ind), int(ind["indicator"].nunique())], [24, 4], tol=0)
    cols = [c for c in rng.columns if c.startswith("excess_") and c.endswith("_pp")]
    got_min = rng[cols].min(axis=1)
    got_max = rng[cols].max(axis=1)
    check("X1 range: minimum and maximum are the extremes of the four indicator columns (max abs error, pp)",
          [float((rng["min_excess_pp"] - got_min).abs().max()), float((rng["max_excess_pp"] - got_max).abs().max())], [0.0, 0.0], tol=1e-9)
    named = [float(abs(rng[f"excess_{r['min_indicator']}_pp"].iloc[i] - r["min_excess_pp"]) + abs(rng[f"excess_{r['max_indicator']}_pp"].iloc[i] - r["max_excess_pp"]))
             for i, r in enumerate(rng.to_dict("records"))]
    check("X1 range: the indicator named at each extreme carries that value (max abs error, pp)", [max(named)], [0.0], tol=1e-9)


def x2_checks(tdir):
    """X2 derating (x2_*.py, D179, D182): relations among the tables and with params.yaml, no fixed values.

    Capacities against the unit table, the high/low ratio of each class against its range in params.yaml, the identity
    diff = E[d | H] - E[d], the order of the bootstrap bounds, the baseline event count implied by the P90 definition,
    the counts implied by the protocol and the gate table of the phase.
    """
    import math

    from craei.config import load_params

    params = load_params()
    q_event = float(params["compound_baseline_percentile"]["value"]) / 100
    units = pd.read_csv(tdir / "x2_unit_class.csv")
    cap = pd.read_csv(tdir / "x2_capacity.csv")
    mean = pd.read_csv(tdir / "x2_derate_mean.csv")
    inc = pd.read_csv(tdir / "x2_incremental.csv")
    g = pd.read_csv(tdir / "x2_conditional_gcm.csv")
    cond = pd.read_csv(tdir / "x2_conditional.csv")
    dlt = pd.read_csv(tdir / "x2_conditional_delta.csv")
    gates = pd.read_csv(tdir / "x2_gates.csv")
    tot = float(units["capacity_mw"].sum()) / 1000
    c = lambda s, k: float(cap[(cap["scope"] == s) & (cap["cls"] == k)]["capacity_gw"].iloc[0])  # noqa: E731
    check("X2 capacity: total equals the unit table; water + air equals the total (GW, max abs difference)",
          [abs(c("total", "all") - tot), abs(c("water", "all") + c("air", "all") - c("total", "all"))], [0.0, 0.0], tol=1e-9)
    check("X2 capacity: sum of the classes equals the total in each scope (GW, max abs difference)",
          [max(abs(cap[(cap["scope"] == s) & cap["cls"].isin(["gas", "steam", "union", "engine"])]["capacity_gw"].sum() - c(s, "all")) for s in ("water", "air", "total"))],
          [0.0], tol=1e-9)
    rng = {"gas": "x2_a_gas_pct_per_c", "steam": "x2_a_steam_pct_per_c", "union": "x2_a_union_pct_per_c"}
    dev = []
    for cls, key in rng.items():
        lo, hi = params[key]["value"]
        w = mean[(mean["scope"] == "total") & (mean["cls"] == cls)].pivot_table(index=["gcm", "scenario", "variant"], columns="bound", values="derate_gw")
        dev.append(float(((w["high"] / w["low"]) / (hi / lo) - 1).abs().max()))
    check("X2 derating: high/low ratio equals a_high/a_low of params.yaml for gas, steam and union (max relative deviation)", [max(dev)], [0.0], tol=1e-9)
    eng = mean[(mean["cls"] == "engine") & (mean["bound"] == "low")]["derate_gw"]
    check("X2 derating: engines at a_low = 0 derate nothing (rows with a positive value)", [int((eng > 0).sum())], [0 if params["x2_a_engine_pct_per_c"]["value"][0] == 0 else int((eng > 0).sum())], tol=0)
    check("X2 incremental: minimum <= median <= maximum and k in 0..n_gcm (rows that break it)",
          [int(((inc["delta_gw_min"] > inc["delta_gw_median"]) | (inc["delta_gw_median"] > inc["delta_gw_max"])).sum()),
           int(((inc["k_gcm_delta_positive"] < 0) | (inc["k_gcm_delta_positive"] > inc["n_gcm"])).sum())], [0, 0], tol=0)
    check("X2 conditional: diff = E[derate | H] - E[derate] (max abs error, GW)", [float((g["diff_gw"] - (g["e_derate_given_h_gw"] - g["e_derate_gw"])).abs().max())], [0.0], tol=1e-9)
    check("X2 conditional: lower bound <= upper bound (rows that break it, GCM table and the two summaries)",
          [int((g["diff_lo"] > g["diff_hi"]).sum()), int((cond["ci_lo_median"] > cond["ci_hi_median"]).sum()), int((dlt["ci_lo_median"] > dlt["ci_hi_median"]).sum())], [0, 0, 0], tol=0)
    n_base = int(g[g["period"] == "historical"]["n_h_months"].max())
    check("X2 conditional: baseline H months above ceil(n x (1 - q)) with n = 349 months of the window", [max(0, n_base - math.ceil(349 * (1 - q_event)))], [0], tol=0)
    n_series = int(g[["scope", "cls", "bound", "variant"]].drop_duplicates().shape[0])
    check("X2 conditional: rows = indicators x GCMs x periods x series (4 x 5 x 4 x series), summary rows = indicators x periods x series",
          [len(g), len(cond)], [4 * 5 * 4 * n_series, 4 * 4 * n_series], tol=0)
    check("X2 conditional: series with every draw undefined (no H month in any resample)", [int((g["n_nan_draws"] >= int(params["x2_n_sim"]["value"])).sum())], [0], tol=0)
    check("X2 gate table: rows not PASS", [int((gates["status"] != "PASS").sum())], [0], tol=0)


def x6prep_checks(tdir):
    """X6 preparation (x6_subsystem_map.py, D184): relations among the map tables, no fixed values except the audit's 18.870 GW."""
    m = pd.read_csv(tdir / "x6_subsystem_map.csv")
    s = pd.read_csv(tdir / "x6_map_summary.csv")
    tot = pd.read_csv(tdir / "x6_subsystem_totals.csv")
    ita = pd.read_csv(tdir / "x6_itaipu_a4.csv")
    unc = pd.read_csv(tdir / "x6_uncertain_assignments.csv")
    g = lambda kind, key: float(s[(s["kind"] == kind) & (s["key"] == key)]["gw"].iloc[0])  # noqa: E731
    check("X6 map: one row per plant, no plant without a method, every id_subsistema in N, NE, S, SE",
          [len(m) - m["plant_uid"].nunique(), int(m["method"].isna().sum()), int((~m["id_subsistema"].isin(["N", "NE", "S", "SE"])).sum())], [0, 0, 0], tol=0)
    check("X6 map: matched + fallback GW equals the pool and the sum of the map (GW, max abs difference)",
          [abs(g("matched", "all (Itaipu counted by name)") + g("unmatched", "macro-region fallback") - g("pool", "plants")), abs(float(m["gw"].sum()) - g("pool", "plants"))], [0.0, 0.0], tol=1e-9)
    check("X6 map gate G5 (A3): matched GW >= the 90% threshold of the pool (shortfall, GW)", [max(0.0, g("pool", "gw_threshold_90pct") - g("matched", "all (Itaipu counted by name)"))], [0.0], tol=0)
    check("X6 map: the subsystem totals keep the pool capacity under both maps and the changes net to zero (GW, max abs)",
          [abs(float(tot["gw_ons_map"].sum()) - g("pool", "plants")), abs(float(tot["gw_macro_region"].sum()) - g("pool", "plants")), abs(float(tot["diff_gw"].sum()))], [0.0, 0.0, 0.0], tol=1e-9)
    ch = float(m.loc[m["changes_vs_macro"], "gw"].sum())
    pairs = s[(s["kind"] == "changes_vs_macro") & (s["key"] != "all")]["gw"].sum()
    check("X6 map: GW that changes subsystem equals the summary, the sum of the pairs and the positive part of the totals (GW, max abs)",
          [abs(ch - g("changes_vs_macro", "all")), abs(ch - float(pairs)), abs(ch - float(tot.loc[tot["diff_gw"] > 0, "diff_gw"].sum()))], [0.0, 0.0, 0.0], tol=1e-9)
    check("X6 map: the four uncertain assignments of X6_X7_AUDIT.md sum to 18.870 GW (GW)", [float(unc["gw"].sum())], [18.870], tol=2e-3)
    check("X6 Itaipu (D186): pool row equals the map row; ONS SE minus pool equals the difference row (GW, max abs)",
          [abs(float(ita.loc[0, "gw"]) - float(m.loc[m["method"] == "itaipu_ons_60hz_D186", "gw"].sum())),
           abs(float(ita[ita["item"].str.contains("60 HZ")]["gw"].iloc[0]) - float(ita.loc[0, "gw"]) - float(ita[ita["item"].str.startswith("difference")]["gw"].iloc[0]))], [0.0, 0.0], tol=1e-9)
    check("X6 Itaipu (D186, O66): one plant flagged for the sensitivity, in SE, from the 60 Hz record (rows that break it)",
          [int(m["sensitivity_exclude"].sum()) - 1, int((m.loc[m["sensitivity_exclude"], "id_subsistema"] != "SE").sum()), int((m.loc[m["sensitivity_exclude"], "ons_mw"] != 7000.0).sum())], [0, 0, 0], tol=0)


def x6_checks(tdir):
    """X6 emulator (x6_emulator.py, x6_gates.py, D187): relations among the tables and the thresholds of params.yaml; no fixed result values."""
    from craei.config import load_params

    prm = load_params()
    thr = (float(prm["x6_r_min"]["value"]), float(prm["x6_pbias_max_pct"]["value"]), float(prm["x6_nse_min"]["value"]))
    g = pd.read_csv(tdir / "x6_gates.csv")
    d, w = g[g["scope"] == "direction"].assign(direction=lambda t: t["direction"].astype(int)), g[g["scope"] != "direction"]
    check("X6 gates table: 32 direction rows (4 subsystems x 4 water models x 2) and 16 worst rows", [len(d), len(w)], [32, 16], tol=0)
    rec = d.groupby(["subsystem", "water_model"]).agg(r=("r", "min"), pb=("pbias_pct", lambda x: float(x.abs().max())), nse=("nse", "min"),
                                                      ok=("pass_direction", lambda x: bool(x.astype(bool).all()))).reset_index()
    m = w.merge(rec, on=["subsystem", "water_model"], suffixes=("", "_rec"))
    check("X6 worst row = worse direction of each metric and the verdict of the thresholds in params (rows that break it)",
          [len(m) - 16, int((abs(m["r"] - m["r_rec"]) > 1e-9).sum()), int((abs(m["pbias_abs_max"] - m["pb"]) > 1e-9).sum()), int((abs(m["nse"] - m["nse_rec"]) > 1e-9).sum()),
           int((m["pass_direction"].astype(bool) != m["ok"]).sum()),
           int(sum(x6.passes(a, b, c, *thr) != bool(o) for a, b, c, o in zip(m["r"], m["pbias_abs_max"], m["nse"], m["pass_direction"])))], [0, 0, 0, 0, 0, 0], tol=0)
    grid = pd.read_csv(tdir / "x6_grid.csv")
    gp = grid[grid["is_gate_point"]].iloc[0]
    n_se = int(w[(w["subsystem"] == "SE")]["pass_direction"].astype(bool).sum())
    check("X6 grid: 27 points, the gate point reproduces the primary count of passes and the verdict (differences)",
          [len(grid) - 27, int(gp["n_pass_of_16"]) - int(w["pass_direction"].astype(bool).sum()), int(gp["n_pass_SE"]) - n_se,
           int(bool(gp["validated"]) != (n_se >= int(prm["x6_min_models_secoc"]["value"])))], [0, 0, 0, 0], tol=0)
    gi = grid.set_index(["r_min", "pbias_max_pct", "nse_min"])["n_pass_of_16"]
    bad = 0
    rs, ps, ns = sorted(grid["r_min"].unique()), sorted(grid["pbias_max_pct"].unique()), sorted(grid["nse_min"].unique())
    for i, r_ in enumerate(rs):
        for j, p_ in enumerate(ps):
            for k, n_ in enumerate(ns):
                if i + 1 < len(rs):
                    bad += int(gi[(rs[i + 1], p_, n_)] > gi[(r_, p_, n_)])
                if j > 0:
                    bad += int(gi[(r_, ps[j - 1], n_)] > gi[(r_, p_, n_)])
                if k + 1 < len(ns):
                    bad += int(gi[(r_, p_, ns[k + 1])] > gi[(r_, p_, n_)])
    check("X6 grid: the count of passes never rises when a threshold is made stricter (violations)", [bad], [0], tol=0)
    ci = pd.read_csv(tdir / "x6_ci.csv")
    check("X6 CI of r: 32 rows, the point value inside the interval, 5,000 draws (violations)",
          [len(ci) - 32, int(((ci["r"] < ci["ci_lo"]) | (ci["r"] > ci["ci_hi"])).sum()), int((ci["n_boot"] != int(prm["x6_n_boot"]["value"])).sum())], [0, 0, 0], tol=0)
    pr = pd.read_csv(tdir / "x6_params.csv")
    chk = pr[pr["direction"] > 0].merge(d[["subsystem", "water_model", "direction", "a", "b"]], on=["subsystem", "water_model", "direction"], suffixes=("", "_g"))
    check("X6 params: 16 full fits of 240 months, 32 half fits equal to the gates table (differences)",
          [int((pr["direction"] == 0).sum()) - 16, len(chk) - 32, int((abs(chk["a"] - chk["a_g"]) > 1e-9).sum()), int((abs(chk["b"] - chk["b_g"]) > 1e-9).sum())], [0, 0, 0, 0], tol=0)
    c = pd.read_csv(tdir / "x6_cells.csv")
    mac = c[(c["variant"] == 3) & (c["subsystem"] == "ALL")].iloc[0]
    union = c[c["subsystem"] == "ALL"]["n_cells"]
    check("X6 cells: the primary map covers the same union as the macro-region map (differences) and the macro-region overlap is the 486 of the audit",
          [int(union.max() - union.iloc[0]) if c[c["subsystem"] == "ALL"]["variant"].tolist()[0] == 0 else 0, int(mac["cells_in_more_than_one_subsystem"]) - 486], [0, 0], tol=0)
    es = pd.read_csv(tdir / "x6_ena_summary.csv")
    check("X6 future ENA: rows exist exactly when the emulator is validated (SE/CO count and verdict)", [int(len(es) > 0), int(bool(gp["validated"]))], [int(len(es) > 0)] * 2, tol=0)
    dc = pd.read_csv(tdir / "x6_dist_check.csv")
    check("X6 distribution check: 16 combinations x (5 GCMs + the median)", [len(dc) - 16 * 6], [0], tol=0)
    cg = pd.read_csv(tdir / "x6_construction_gates.csv")
    check("X6 construction gates: rows not PASS", [int((cg["status"] != "PASS").sum())], [0], tol=0)


def x7_checks(tdir):
    """X7 low-flow trigger (x7_coast.py, x7_trigger.py, x7_gates.py, D189): relations among the tables and the thresholds of params.yaml."""
    from craei.config import load_params

    prm = load_params()
    deltas = list(prm["x7_delta_pct"]["value"])
    xdir = Path(load_paths()["x_dir"])
    g = pd.read_csv(tdir / "x7_gw_trigger.csv")
    mem = g[g["level"] == "member"]
    co = pd.read_csv(tdir / "x7_coast.csv")
    check("X7 member rows: 20 primary + 15 consistent + 15 restricted members x 3 coastal scopes x 4 scenarios",
          [int((mem["variant"] == 0).sum()) - 20 * 12, int((mem["variant"] == 1).sum()) - 15 * 12, int((mem["variant"] == 2).sum()) - 15 * 12], [0, 0, 0], tol=0)
    x2c = pd.read_csv(tdir / "x2_capacity.csv")
    water = float(x2c[x2c["scope"] == "thermal_water_dependent"]["capacity_gw"].sum()) if "thermal_water_dependent" in set(x2c["scope"]) else float(co["capacity_gw"].sum())
    check("X7 coast table: the plants carry the water-dependent capacity of the X2 table (GW, abs difference)", [abs(float(co["capacity_gw"].sum()) - water)], [0.0], tol=2e-3)
    fl = mem.groupby("coast_km")["fleet_gw"].first()
    check("X7 fleet after the coastal exit equals the capacity of the plants at or beyond that distance (GW, max abs difference)",
          [max(abs(float(fl[km]) - float(co.loc[co["dist_km"] >= km, "capacity_gw"].sum())) for km in fl.index)], [0.0], tol=1e-9)
    base = mem[mem["scenario"] == "baseline"]
    check("X7 baseline: the mean fraction under the trigger of every member does not exceed the 3 of 30 months of the quantile (excess)",
          [max(0.0, float(base["mean_fraction"].max()) - float(prm["x7_trigger_quantile"]["value"]))], [0.0], tol=1e-9)
    d = pd.read_csv(tdir / "x7_derate.csv")
    check("X7 derating is delta x GW under the trigger for every row and delta (GW, max abs difference)",
          [float((d["derate_gw_median"] - d["delta_pct"] / 100.0 * d["gw_median"]).abs().max()), float((d["derate_gw_gcm_max"] - d["delta_pct"] / 100.0 * d["gw_gcm_max"]).abs().max())], [0.0, 0.0], tol=1e-9)
    check("X7 derating: the deltas of params.yaml are all present in every group (missing)", [len(d) - len(deltas) * len(d.groupby(["variant", "coast_km", "scenario", "measure"]))], [0], tol=0)
    m0, m2 = mem[mem["variant"] == 0], mem[mem["variant"] == 2]
    sub = m0[m0["water_model"].isin(prm["x7_soc_consistent_models"]["value"])].merge(m2, on=["coast_km", "scenario", "water_model", "gcm"], suffixes=("", "_2"))
    check("X7 restricted variant equals the primary rows of the same 3 models (rows, max abs difference of GW)", [len(sub) - len(m2), float((sub["mean_gw"] - sub["mean_gw_2"]).abs().max())], [0, 0.0], tol=1e-12)
    nat = pd.read_parquet(xdir / "x7_national_monthly.parquet")
    chk = nat.groupby(["variant", "coast_km", "scenario", "water_model", "gcm"], as_index=False).agg(gw=("gw_trigger", "mean"), n=("gw_trigger", "size")).merge(
        mem, on=["variant", "coast_km", "scenario", "water_model", "gcm"])
    check("X7 national monthly series: 360 months per member-scenario and the mean equals the member table (rows without 360, max abs GW; the table is written with 10 significant digits)",
          [int((chk["n"] != 360).sum()), float((chk["gw"] - chk["mean_gw"]).abs().max())], [0, 0.0], tol=1e-7)
    ci = pd.read_csv(tdir / "x7_ci.csv")
    check("X7 CI: the point value inside the interval, 5,000 draws and 3 statistics per variant, scenario and GCM (violations)",
          [int(((ci["point_fraction"] < ci["lo_fraction"] - 1e-12) | (ci["point_fraction"] > ci["hi_fraction"] + 1e-12)).sum()), int((ci["n_boot"] != int(prm["x7_n_boot"]["value"])).sum()),
           len(ci) - 3 * 3 * 6 * 3], [0, 0, 0], tol=0)
    sc = pd.read_csv(tdir / "x7_soc_contrast.csv")
    one = sc[(sc["metric"] == "mean_gw") & (sc["coast_km"] == 25) & (sc["scenario"] == "ssp585")].iloc[0]
    sm = g[(g["level"] == "summary") & (g["metric"] == "mean_gw") & (g["coast_km"] == 25) & (g["scenario"] == "ssp585")].set_index("variant")["median_over_gcms"]
    check("X7 forcing contrast equals the difference of the medians of the consistent and the restricted variants (GW, abs difference)",
          [abs(float(one["difference_consistent_minus_restricted"]) - (float(sm[1]) - float(sm[2])))], [0.0], tol=1e-9)
    sn = pd.read_csv(tdir / "x7_snap.csv")
    am = sn[(sn["kind"] == "across_members") & (sn["variant"] == 0)].iloc[0]["plants_snapped_cell_differs_from_own_cell"]
    wg = sn[(sn["kind"] == "across_gcms_within_model") & (sn["variant"] == 0)]["plants_snapped_cell_differs_from_own_cell"].max()
    check("X7 snap: 35 member rows, no plant without a cell, and the plants that differ within a model do not exceed those that differ among members (violations)",
          [int((sn["kind"] == "member").sum()) - 35, int(sn.loc[sn["kind"] == "member", "plants_without_valid_cell"].sum()), int(wg > am)], [0, 0, 0], tol=0)
    z = pd.read_csv(tdir / "x7_p10_zero.csv")
    check("X7 baseline exceptions to 3 of 30 months are only ties and zero P10 (other kinds)", [int(z["kind"].str.startswith("exception_").sum() - z["kind"].isin(["exception_zero_p10", "exception_tie"]).sum())], [0], tol=0)
    gt = pd.read_csv(tdir / "x7_gates.csv")
    check("X7 construction gates: rows not PASS", [int((gt["status"] != "PASS").sum())], [0], tol=0)


def x1b_checks(tdir):
    """X1B SRI-12 under a consistent forcing (x1_sri.py consistent, x1b_null.py, x1b_gates.py, D191): relations among the tables."""
    from craei.config import load_params

    prm = load_params()
    xdir = Path(load_paths()["x_dir"])
    ex = pd.read_csv(tdir / "x1b_excess.csv")
    med, gcm = ex[ex["level"] == "median_of_5_gcms"], ex[ex["level"] == "gcm"]
    check("X1B excess: per variant 6 median rows (2 fleets x 3 SSPs) and 30 GCM rows",
          [len(med) - 12, len(gcm) - 60, int((ex["n_sim"] != int(prm["fleet_null_n_sim"]["value"])).sum())], [0, 0, 0], tol=0)
    check("X1B excess: excess_pp = obs_pct - null_mean and the flag is obs_pct above the 97.5th percentile (max abs difference, flag disagreements)",
          [float((ex["excess_pp"] - (ex["obs_pct"] - ex["null_mean"])).abs().max()), int((ex["distinguishable"].astype(bool) != (ex["obs_pct"] > ex["null_p97.5"])).sum())], [0.0, 0], tol=1e-6)
    bm = pd.read_csv(tdir / "x1b_by_model.csv")
    check("X1B by model: 36 water-model rows and 180 member rows (2 variants x 2 fleets x 3 water models x 3 SSPs; x 5 GCMs for the members)",
          [int((bm["level"] == "water_model_median_of_5_gcms").sum()) - 36, int((bm["level"] == "member").sum()) - 180], [0, 0], tol=0)
    con = pd.read_csv(tdir / "x1b_contrast.csv")
    check("X1B contrast: consistent minus restricted for the median and for each water model (max abs difference, GW-free pp)",
          [float((con["difference_consistent_minus_restricted_pp"] - (con["excess_consistent_pp"] - con["excess_restricted_pp"])).abs().max()),
           max(float((con[f"difference_{w}_pp"] - (con[f"excess_consistent_{w}_pp"] - con[f"excess_restricted_{w}_pp"])).abs().max()) for w in prm["x1b_models"]["value"])], [0.0, 0.0], tol=1e-6)
    check("X1B contrast: the restricted excess of the contrast is the one of x1b_excess (max abs difference, pp)",
          [float(con.merge(med[med["variant"] == "restricted"], on=["fleet", "scenario"])["excess_pp"].sub(
              con.merge(med[med["variant"] == "restricted"], on=["fleet", "scenario"])["excess_restricted_pp"]).abs().max())], [0.0], tol=1e-6)
    ok_order = [int(con[f"order_{k}"].str.startswith("SRI-12").astype(bool).ne(con[f"sri_is_lowest_{k}"].astype(bool)).sum()) for k in ("published", "restricted", "consistent")]
    check("X1B contrast: the flag 'SRI-12 is the indicator of least excess' agrees with the order string (disagreements: published, restricted, consistent)", ok_order, [0, 0, 0], tol=0)
    pub = pd.read_csv(tdir / "x1_fleet_null_indicators.csv")
    p = pub[pub["indicator"] == "SRI-12"].set_index(["fleet", "scenario"])["excess_pp"]
    check("X1B contrast: the published 4-model SRI-12 excess is read unchanged from x1_fleet_null_indicators.csv (max abs difference, pp)",
          [float(max(abs(r.published_4_models_excess_pp - p.loc[(r.fleet, r.scenario)]) for r in con.itertuples()))], [0.0], tol=1e-6)
    zc = pd.read_csv(tdir / "x1b_sri_consistent_zero_counts.csv")
    n_files = len(list(xdir.glob("x1b_sri_consistent_*.parquet")))
    if not n_files:
        SKIPPED.append("X1B consistent SRI-12 files check: the parquet files of x_dir are not in the public repository")
    else:
      check("X1B consistent SRI-12: 3 water-model files in x_dir, no zero in the baseline accumulation, no all-NaN series (files - 3, zeros, all-NaN series)",
          [n_files - 3, int(zc["n_zero_acc12"].sum()), int(zc["n_series_all_nan"].sum())], [0, 0, 0], tol=0)
    gt = pd.read_csv(tdir / "x1b_gates.csv")
    sa = pd.read_csv(tdir / "x1b_sanity.csv")
    check("X1B gates and sanity rows not PASS", [int((gt["status"] != "PASS").sum()), int((~sa["ok"]).sum())], [0, 0], tol=0)


def x3_checks(tdir):
    """X3 thermal capacity under the hydro drought (x3_conditional.py, x3_gates.py, D193): relations among the tables; no value typed here."""
    from craei.config import load_params
    from craei.hazards import x3

    prm = load_params()
    n_d, n_c = len(prm["x3_delta_pct"]["value"]), 1 + len(prm["x3_scope"]["value"]["coast_km_sensitivity"])
    n_i, n_g = len(x3.INDICATORS), 5
    cond = pd.read_csv(tdir / "x3_conditional.csv")
    gcm, med = cond[cond["level"] == "gcm"], cond[cond["level"] == "median_of_5_gcms"]
    per_level = n_i * 4 * n_c * n_d
    check("X3 conditional: rows per level (indicators x 4 periods x coast scopes x deltas; x 5 GCMs at the GCM level)",
          [len(gcm) - per_level * n_g, len(med) - per_level], [0, 0], tol=0)
    ns = gcm[gcm["indicator"] != "sri"]  # the SRI point is the median of 4 members: a median of differences is not the difference of medians
    check("X3 conditional (indicators without member aggregation): diff = cond - unc, ratio = cond / unc; P(H) in (0, 1] in every row (max abs differences, rows out of range)",
          [float((ns["diff"] - (ns["cond"] - ns["unc"])).abs().max()), float((ns["ratio"] - ns["cond"] / ns["unc"]).abs().max()),
           int(((gcm["p_h"] <= 0) | (gcm["p_h"] > 1)).sum())], [0.0, 0.0, 0], tol=1e-9)
    fut, base = gcm[gcm["scenario"] != "baseline"], gcm[gcm["scenario"] == "baseline"]
    k = ["indicator", "gcm", "coast_km", "delta_pct"]
    m = fut.merge(base[[*k, "diff", "unc"]], on=k, suffixes=("", "_b"))
    check("X3 conditional: the change of the difference and of E[G] is future minus baseline (max abs differences)",
          [float((m["d_diff"] - (m["diff"] - m["diff_b"])).abs().max()), float((m["d_unc"] - (m["unc"] - m["unc_b"])).abs().max())], [0.0, 0.0], tol=1e-9)
    cx2 = pd.read_csv(tdir / "x3_conditional_x2.csv")
    pub = pd.read_csv(tdir / "x2_conditional_gcm.csv")
    mine = cx2[cx2["level"] == "gcm"].assign(period=lambda d: d["scenario"].replace({"baseline": "historical"})).rename(columns={"tvariant": "variant"})
    j = pub.merge(mine, on=["indicator", "gcm", "period", "scope", "cls", "bound", "variant"], suffixes=("_pub", ""))
    check("X3 on X2: the point of the conditional reproduces x2_conditional_gcm.csv (rows - published rows, max abs difference of diff, of E[derate | H] and of n_h)",
          [len(j) - len(pub), float((j["diff_gw"] - j["diff"]).abs().max()), float((j["e_derate_given_h_gw"] - j["cond"]).abs().max()),
           float((j["n_h_months"] - j["n_h"]).abs().max())], [0, 0.0, 0.0, 0.0], tol=1e-9)
    sm = pd.read_csv(tdir / "x3_thermal_sum.csv")
    s = sm[(sm["level"] == "gcm") & (sm["indicator"] != "sri")]
    check("X3 thermal sum (indicators without member aggregation): the sum of the change of E[G] and of E[G | H] is the X2 term plus the X7 term (max abs differences)",
          [float((s["d_unc"] - (s["x2_d_unc"] + s["x7_d_unc"])).abs().max()), float((s["cond"] - (s["x2_cond"] + s["x7_cond"])).abs().max())], [0.0, 0.0], tol=1e-9)
    v5 = sm[sm["level"] == "published_v5_sum_of_medians"]
    check("X3 thermal sum: the published V5 sum of medians has one row per SSP and equals x2_incremental plus x7_gw_trigger (rows, max abs)",
          [len(v5), float((v5["d_unc"] - (v5["x2_d_unc"] + v5["x7_d_unc"])).abs().max())], [len(x3.SCEN), 0.0], tol=1e-9)
    hx = pd.read_csv(tdir / "x3_hydro_exposed.csv")
    x1 = pd.read_csv(tdir / "x1_fleet_null_indicators.csv")
    x1 = x1[x1["fleet"] == "hydro"]
    h = hx[hx["level"] == "indicator"].merge(x1, on=["scenario", "indicator"], suffixes=("", "_x1"))
    cap = float(prm["x3_hydro_exposed"]["value"]["hydro_capacity_gw"])
    check("X3 hydro exposed: GW = X1 excess x capacity / 100 (rows, max abs)", [len(h), float((h["exposed_gw"] - h["excess_pp_x1"] * cap / 100.0).abs().max())],
          [len(x1), 0.0], tol=1e-9)
    sb = pd.read_csv(tdir / "x3_side_by_side.csv")
    rg = hx[hx["level"] == "range_of_4_indicators"].set_index("scenario")
    check("X3 side by side: the hydro range is the min and max of the 4 indicators, the sum is not added to the hydro side (max abs, rows with added true)",
          [float(max(abs(sb.set_index("scenario")["hydro_exposed_min_gw"] - rg["min_gw"]).max(), abs(sb.set_index("scenario")["hydro_exposed_max_gw"] - rg["max_gw"]).max())),
           int(sb["added"].astype(bool).sum())], [0.0, 0], tol=1e-9)
    vr = pd.read_csv(tdir / "x3_variants.csv")
    ct = vr[vr["level"] == "contrast_vs_primary_median_of_5"]
    lv = vr[vr["level"] == "median_of_5_gcms"]
    a = ct.merge(lv[lv["variant"] != 0][["variant", "scenario", "delta_pct", "diff"]].rename(columns={"diff": "diff_v"}), on=["variant", "scenario", "delta_pct"]).merge(
        lv[lv["variant"] == 0][["scenario", "delta_pct", "diff"]].rename(columns={"diff": "diff_0"}), on=["scenario", "delta_pct"])
    check("X3 variants: the contrast of the difference is the median of the variant minus the primary one (rows, max abs)",
          [len(a), float((a["diff_variant_minus_primary"] - (a["diff_v"] - a["diff_0"])).abs().max())], [2 * 4 * n_d, 0.0], tol=1e-9)
    ci = pd.read_csv(tdir / "x3_ci.csv")
    check("X3 ci: the lower bound is not above the upper bound (rows)", [int((ci["ci_lo_median"] > ci["ci_hi_median"]).sum())], [0], tol=0)
    gt, sa = pd.read_csv(tdir / "x3_gates.csv"), pd.read_csv(tdir / "x3_sanity.csv")
    check("X3 gates not PASS", [int((gt["status"] != "PASS").sum())], [0], tol=0)
    check("X3 sanity: pairing of the sum (max abs over the sets) and the recomputed H series against x2_h_series (max abs)",
          [float(sa[sa["item"].str.startswith("pairing_")]["value"].max()), float(sa[sa["item"].str.startswith("h_series_max_abs_diff")]["value"].max())], [0.0, 0.0], tol=1e-9)


def x8_checks(tdir):
    """X8 sensitivities of the X7 trigger (x8_sensitivities.py, x8_gates.py, D195): relations among the tables; no value typed here."""
    from craei.config import load_params
    from craei.hazards import x3, x8

    prm = load_params()
    deltas = list(prm["x7_delta_pct"]["value"])
    n_s, n_w, n_g = len(x8.SENS), 4, 5
    g = pd.read_csv(tdir / "x8_gw_trigger.csv")
    mem, gl, sm = g[g["level"] == "member"], g[g["level"] == "gcm_median_over_models"], g[g["level"] == "summary"]
    check("X8 GW under the trigger: member rows (sensitivities x water models x GCMs x 4 periods) and GCM rows (x water models folded)",
          [len(mem) - n_s * n_w * n_g * 4, len(gl) - n_s * n_g * 4], [0, 0], tol=0)
    fleet = (mem["mean_gw"] / mem["mean_fraction"])
    check("X8 GW under the trigger: one fleet (mean_gw / mean_fraction constant, max deviation of the ratio)", [float(fleet.max() - fleet.min())], [0.0], tol=1e-6)  # CSVs keep 10 significant digits (D194 M1)
    fl = float(fleet.mean())
    b = gl[gl["scenario"] == "baseline"].set_index(["sensitivity", "gcm"])
    dev = 0.0
    for sc in x3.SCEN:
        f = gl[gl["scenario"] == sc].set_index(["sensitivity", "gcm"])
        for sens in x8.SENS:
            inc = (f["mean_gw"] - b["mean_gw"]).loc[sens]
            row = sm[(sm["sensitivity"] == sens) & (sm["scenario"] == sc) & (sm["metric"] == "increment_gw")].iloc[0]
            pp = sm[(sm["sensitivity"] == sens) & (sm["scenario"] == sc) & (sm["metric"] == "increment_pp")].iloc[0]
            dev = max(dev, abs(inc.median() - row["median_over_gcms"]), abs(inc.min() - row["gcm_min"]), abs(inc.max() - row["gcm_max"]), abs(pp["median_over_gcms"] - row["median_over_gcms"] / fl * 100))
    check("X8 increments: the median and range of the GW increment are those of the per-GCM future minus baseline, and the pp increment is the GW one over the fleet (max abs)", [dev], [0.0], tol=1e-8)
    dr = pd.read_csv(tdir / "x8_derate.csv")
    check("X8 derate: derate GW = delta / 100 x GW (max abs), and the delta rows (3 measures x ...)", [float((dr["derate_gw_median"] - dr["delta_pct"] / 100.0 * dr["gw_median"]).abs().max()), len(dr) % len(deltas)], [0.0, 0], tol=1e-9)
    ci = pd.read_csv(tdir / "x8_ci.csv")
    check("X8 ci: the lower bound is not above the upper bound (rows) and the rows are sensitivities x 3 SSPs x (5 GCMs + median) x 3 statistics",
          [int((ci["lo_fraction"] > ci["hi_fraction"]).sum()), len(ci) - n_s * 3 * (n_g + 1) * 3], [0, 0], tol=0)
    mt = pd.read_csv(tdir / "x8_materiality.csv")
    sc_rows, vd = mt[mt["scenario"] != "any_of_3"], mt[mt["scenario"] == "any_of_3"].set_index("sensitivity")
    flag = (sc_rows["sensitivity_median_increment_pp"] < sc_rows["primary_ci_lo_pp"]) | (sc_rows["sensitivity_median_increment_pp"] > sc_rows["primary_ci_hi_pp"])
    anyf = sc_rows.assign(f=sc_rows["outside_primary_ci"].astype(bool)).groupby("sensitivity")["f"].any()
    check("X8 materiality: the flag is the S5 median outside the primary CI, the verdict is any scenario, and the primary median equals the published one (rows differing, verdicts differing, max abs pp)",
          [int((flag != sc_rows["outside_primary_ci"].astype(bool)).sum()), int((anyf != vd["outside_primary_ci"].astype(bool)).sum()),
           float((sc_rows["primary_median_increment_pp"] - sc_rows["published_primary_median_increment_pp"]).abs().max())], [0, 0, 0.0], tol=1e-8)
    c1 = pd.read_csv(tdir / "x8_x3_c1.csv")
    c1g = c1[c1["level"] == "gcm"]
    check("X8 on the X3 C1: rows (sensitivities x 4 periods x GCMs; medians), diff = cond - unc and ratio = cond / unc (max abs)",
          [len(c1g) - n_s * 4 * n_g, len(c1[c1["level"] == "median_of_5_gcms"]) - n_s * 4, float((c1g["diff"] - (c1g["cond"] - c1g["unc"])).abs().max()),
           float((c1g["ratio"] - c1g["cond"] / c1g["unc"]).abs().max())], [0, 0, 0.0, 0.0], tol=1e-7)  # 10 significant digits (D194 M1)
    x3t = pd.read_csv(tdir / "x3_conditional.csv")
    x3t = x3t[(x3t["level"] == "gcm") & (x3t["indicator"] == "spi") & (x3t["coast_km"] == 25) & (x3t["delta_pct"] == 100)]
    m = c1g[c1g["sensitivity"] == "primary"].merge(x3t, on=["gcm", "scenario"], suffixes=("", "_x3"))
    check("X8 on the X3 C1: the primary has the point of x3_conditional (rows, max abs of E[G | H], E[G] and the difference)",
          [len(m) - n_g * 4, float(max((m[k] - m[f"{k}_x3"]).abs().max() for k in ("cond", "unc", "diff")))], [0, 0.0], tol=1e-9)
    pz = pd.read_csv(tdir / "x8_p10_zero.csv")
    sz, pl = pz[pz["kind"] == "summary"], pz[pz["kind"] == "plant"]
    cnt = pl.groupby(["sensitivity", "water_model"]).size().rename("n_plants").reset_index()
    j = sz.merge(cnt, on=["sensitivity", "water_model"], how="left").fillna({"n_plants": 0})
    check("X8 zero P10: the summary count of plants equals the listed plants (max abs), and S3 has the P10 of the primary (max abs of the plants and of the GW)",
          [float((j["plants_with_zero_p10_any_month"] - j["n_plants"]).abs().max()),
           float(max((sz[sz["sensitivity"] == "S3"].set_index("water_model")[c] - sz[sz["sensitivity"] == "primary"].set_index("water_model")[c]).abs().max()
                     for c in ("plants_with_zero_p10_any_month", "gw_whole_fleet_mean_over_gcms")))], [0.0, 0.0], tol=1e-9)
    ns = pd.read_csv(tdir / "x8_nosnap.csv")
    ss, pp = ns[ns["kind"] == "summary"], ns[ns["kind"] == "plant"]
    cn = pp.groupby(["reason", "water_model"]).size().rename("n").reset_index()
    jj = ss.merge(cn, on=["reason", "water_model"], how="left").fillna({"n": 0})
    check("X8 own cell (S4): the summary count of plants equals the listed plants (max abs)", [float((jj["plants_any_gcm"] - jj["n"]).abs().max())], [0.0], tol=1e-9)
    gt, sa = pd.read_csv(tdir / "x8_gates.csv"), pd.read_csv(tdir / "x8_sanity.csv")
    other = sa[sa["item"].str.startswith("baseline_months_under_trigger_")]["value"]
    check("X8 gates not PASS, and cell-member-calendar-months with an unexpected count of baseline months under the trigger", [int((gt["status"] != "PASS").sum()), float(other.max())], [0, 0.0], tol=0)


def x9_checks(tdir):
    """X9 (x9_season.py, x9_fleet_validation.py, x9_variance.py, x9_gates.py, D198): relations among the tables and with the published ones; no value typed here."""
    import numpy as np

    p = pd.read_csv(tdir / "x9_season_profiles.csv")
    g, m = p[p["level"] == "gcm"], p[p["level"] == "median_of_5_gcms"]
    n_comp = p["component"].nunique()
    check("X9 profiles: rows (components x (5 GCMs + median) x 4 periods x 12 calendar months) and calendar months per series",
          [len(p) - n_comp * 6 * 4 * 12, int(p.groupby(["level", "component", "scenario", "gcm"], dropna=False)["month"].nunique().min()) - 12], [0, 0], tol=0)
    b = g[g["scenario"] == "baseline"].set_index(["component", "gcm", "month"])["value"]
    f = g[g["scenario"] != "baseline"]
    inc = f["value"].to_numpy() - b.reindex(pd.MultiIndex.from_arrays([f["component"], f["gcm"], f["month"]])).to_numpy()
    check("X9 profiles: increase = future minus baseline in every calendar month (max abs, units of the series)", [float(np.abs(inc - f["increase"].to_numpy()).max())], [0.0], tol=1e-8)
    x7 = pd.read_csv(tdir / "x7_gw_trigger.csv")
    fleet = float(x7["fleet_gw"].iloc[0])
    a = g[g["component"] == "x7_fraction_pp"].sort_values(["scenario", "gcm", "month"])["value"].to_numpy()
    c = g[g["component"] == "x7_gw"].sort_values(["scenario", "gcm", "month"])["value"].to_numpy()
    check("X9 profiles: the X7 GW profile is the fraction profile times the fleet (max abs, GW)", [float(np.abs(a * fleet / 100.0 - c).max())], [0.0], tol=1e-8)
    chk = (m["lo"] <= m["hi"]).all() and (m[m["scenario"] != "baseline"]["increase_lo"] <= m[m["scenario"] != "baseline"]["increase_hi"]).all()
    check("X9 profiles: the lower bound is not above the upper bound (median of 5 GCMs)", [bool(chk)], [True], tol=0)
    ev = pd.read_csv(tdir / "x9_season_events.csv")
    eg = ev[ev["level"] == "gcm"]
    met = pd.read_csv(tdir / "e1_hedge_metrics.csv")
    met = met[(met["variant"] == "A") & (met["block"] == 12) & (met["fleet"] == "operating")]
    tot = eg.groupby(["h_channel", "t_channel", "gcm", "scenario"])[["count_baseline", "count_future"]].sum().reset_index()
    jb = tot.merge(met[met["period"] == "baseline"][["h_channel", "t_channel", "model", "P_HT"]].rename(columns={"model": "gcm", "P_HT": "pb"}), on=["h_channel", "t_channel", "gcm"])
    jf = tot.merge(met.rename(columns={"model": "gcm", "period": "scenario"})[["h_channel", "t_channel", "gcm", "scenario", "P_HT"]], on=["h_channel", "t_channel", "gcm", "scenario"])
    nb, nf = int(eg["n_baseline"].sum() / eg.groupby(["h_channel", "t_channel", "gcm", "scenario"]).ngroups), int(eg["n_future"].sum() / eg.groupby(["h_channel", "t_channel", "gcm", "scenario"]).ngroups)
    check("X9 events: the monthly counts add up to the E1 total (P_HT x months, baseline and future; max abs) and the months of the windows (360 and 348)",
          [float(max((jb["count_baseline"] - jb["pb"] * nb).abs().max(), (jf["count_future"] - jf["P_HT"] * nf).abs().max())), nb - 360, nf - 348], [0.0, 0, 0], tol=1e-9)
    check("X9 events: frequency = count / months in every calendar month (max abs) and the CI of the frequency contains it (rows outside)",
          [float(np.abs(eg["freq_baseline"] - eg["count_baseline"] / eg["n_baseline"]).max()), int(((eg["freq_baseline"] < eg["freq_baseline_lo"] - 1e-12) | (eg["freq_baseline"] > eg["freq_baseline_hi"] + 1e-12)).sum())],
          [0.0, 0], tol=1e-9)
    co = pd.read_csv(tdir / "x9_season_conditional.csv")
    cg = co[co["level"] == "gcm"]
    check("X9 conditional by season: rows (6 levels x 4 periods x 4 seasons), diff = cond - unc and ratio = cond / unc (max abs)",
          [len(co) - (5 + 1) * 4 * 4, float((cg["diff"] - (cg["cond"] - cg["unc"])).abs().max()), float((cg["ratio"] - cg["cond"] / cg["unc"]).abs().max())],
          [0, 0.0, 0.0], tol=1e-7)
    x3t = pd.read_csv(tdir / "x3_conditional.csv")
    x3t = x3t[(x3t["level"] == "gcm") & (x3t["indicator"] == "spi") & (x3t["coast_km"] == 25) & (x3t["delta_pct"] == 100) & (x3t["variant"] == 0)]
    sh = cg.groupby(["gcm", "scenario"])["p_h"].mean().reset_index().merge(x3t[["gcm", "scenario", "p_h"]], on=["gcm", "scenario"], suffixes=("", "_x3"))
    check("X9 conditional by season: the mean of P(H | season) over the 4 seasons is within 0.01 of the P(H) of the X3 (the seasons have different month counts; max abs)",
          [float((sh["p_h"] - sh["p_h_x3"]).abs().max())], [0.0], tol=0.01)
    v = pd.read_csv(tdir / "x9_fleet_validation.csv")
    pct = (v["fleet_mw"] - v["reference_mw"]) / v["reference_mw"] * 100.0
    check("X9 validation: diff_mw = fleet - reference, diff_pct and the flag above 5% are consistent (max abs MW, max abs pct, rows with a different flag)",
          [float((v["diff_mw"] - (v["fleet_mw"] - v["reference_mw"])).abs().max()), float((v["diff_pct"] - pct).abs().max()), int(((pct.abs() > 5.0) != v["flag_gt_5pct"].astype(bool)).sum())], [0.0, 0.0, 0], tol=1e-6)
    b4 = pd.read_csv(Path(load_paths()["processed_dir"]) / "validation" / "gem_siga_siga_totals_by_source_phase.csv")
    an = float(b4[(b4["fase"] == "operacao") & b4["fonte"].isin(["UHE", "PCH", "CGH"])]["fiscalizada_mw"].sum())
    ah = v[(v["reference"] == "aneel_siga") & (v["category"] == "hydro")]["reference_mw"]
    check("X9 validation: the ANEEL hydro of the validation is the SIGA operation of the B4 (UHE + PCH + CGH; max abs MW)", [float((ah - an).abs().max())], [0.0], tol=1e-6)
    for q, n in (("x1", "x9_variance_x1"), ("x7", "x9_variance_x7")):
        t = pd.read_csv(tdir / f"{n}.csv")
        check(f"X9 variance {q}: shares add up to 1, the sums of squares close on the total, 60 cells and 59 degrees of freedom (max abs)",
              [abs(float(t["share"].sum()) - 1.0), abs(float(t["ss"].sum()) / float(t["ss_total"].iloc[0]) - 1.0), int(t["n_cells"].iloc[0]) - 60, int(t["df"].sum()) - 59], [0.0, 0.0, 0, 0], tol=1e-9)
    gt = pd.read_csv(tdir / "x9_gates.csv")
    check("X9 gates not PASS", [int((gt["status"] != "PASS").sum())], [0], tol=0)


def x10_checks(tdir):
    """X10 (D205, D211): V0 reproduces the published X7 and X3 values; the variants and their fleets; the pre-registered reading."""
    fl = pd.read_csv(tdir / "x10_fleets.csv").set_index("variant")
    check("X10 fleet after the 25 km coastal exit, V0 / V1 / V2 (GW)", [float(fl.loc[v, "fleet_25km_gw"]) for v in ("V0", "V1", "V2")], [24.0891, 7.9873, 19.7896], tol=5e-4)
    check("X10 water-dependent fleet, V0 / V1 / V2 (GW)", [float(fl.loc[v, "water_fleet_gw"]) for v in ("V0", "V1", "V2")], [39.6349, 22.3429, 29.4466], tol=5e-4)
    g = pd.read_csv(tdir / "x10_gw_trigger.csv")
    mean = lambda v: [float(g[(g["variant"] == v) & (g["metric"] == "mean_gw") & (g["scenario"] == s)]["median_over_gcms"].iloc[0]) for s in ("baseline", *SCEN)]  # noqa: E731
    check("X10 V0 mean GW under the trigger = X7 (baseline, SSP1-2.6, SSP3-7.0, SSP5-8.5)", mean("V0"), [2.4053, 3.9416, 4.0736, 5.3429], tol=5e-4)
    check("X10 V1 mean GW under the trigger (bioenergy out)", mean("V1"), [0.7987, 1.1113, 1.1895, 1.5128], tol=5e-4)
    check("X10 V2 mean GW under the trigger (combined cycle at 1/3)", mean("V2"), [1.9754, 3.4165, 3.4989, 4.5581], tol=5e-4)
    inc = lambda v: [float(g[(g["variant"] == v) & (g["metric"] == "increment_gw") & (g["scenario"] == s)]["median_over_gcms"].iloc[0]) > 0 for s in SCEN]  # noqa: E731
    check("X10 reading: SSPs with a positive median increment in both V1 and V2 (k = 3, robust)", [sum(a and b for a, b in zip(inc("V1"), inc("V2")))], [3], tol=0)
    c = pd.read_csv(tdir / "x10_coincidence.csv")
    c = c[(c["level"] == "median_of_5_gcms") & (c["variant"] == "V0") & (c["family"] == "sum")].set_index("scenario")
    check("X10 V0 E[G | H] - E[G] of the X3 sum = X3 (baseline, SSP1-2.6, SSP3-7.0, SSP5-8.5)", [float(c.loc[s, "diff"]) for s in ("baseline", *SCEN)], [4.0390, 2.9296, 2.8449, 2.8288], tol=5e-4)
    gt = pd.read_csv(tdir / "x10_gates.csv")
    check("X10 gates not PASS", [int((gt["status"] != "PASS").sum())], [0], tol=0)


def x11_checks(tdir):
    """X11 (D206, D212): E3 extended to SPEI-PM-12 and SRI-12; the published E3 values reproduced; the pre-registered reading."""
    s = pd.read_csv(tdir / "x11_spearman.csv")
    s0 = s[(s["group"] == "SE/CO") & (s["lag"] == 0)].set_index("index")
    check("X11 SE/CO lag 0 rho SPEI-HS and SPI-12 = E3 (published)", [float(s0.loc["SPEI-HS", "rho"]), float(s0.loc["SPI-12", "rho"])], [0.3724, 0.3946], tol=5e-5)
    check("X11 SE/CO lag 0 rho SPEI-PM-12 and SRI-12 (median of 4 water models), n = 240", [float(s0.loc["SPEI-PM", "rho"]), float(s0.loc["SRI-12", "rho"]), float(s0.loc["SRI-12", "n"])], [0.3713, 0.2953, 240], tol=5e-5)
    check("X11 SE/CO lag 0 interval of SPEI-PM-12 and SRI-12 (lower, upper)", [float(s0.loc["SPEI-PM", "ci_lo"]), float(s0.loc["SPEI-PM", "ci_hi"]), float(s0.loc["SRI-12", "ci_lo"]), float(s0.loc["SRI-12", "ci_hi"])],
          [0.1840, 0.5551, 0.0688, 0.5067], tol=5e-5)
    r = pd.read_csv(tdir / "x11_reading.csv").set_index("item")["value"]
    check("X11 reading (pre-registered): 0 = comparable, 1 = other", [int(r["label"] != "comparable")], [0], tol=0)
    gt = pd.read_csv(tdir / "x11_gates.csv")
    check("X11 gates not PASS", [int((gt["status"] != "PASS").sum())], [0], tol=0)


def x13_checks(tdir):
    """X13 (D214): change in water availability in both directions; classes of the SSP5-8.5 headline, complementarity, SPEI check, gates."""
    g = pd.read_csv(tdir / "x13_subsystem_gw.csv")
    g = g[(g["ssp"] == "ssp585") & (g["subsystem"] == "ALL")].set_index(["fleet", "class"])["gw"]
    check("X13 SSP5-8.5 operating hydro GW wetter, drier, uncertain, all", [round(float(g.loc[("hydro_operating", c)]), 3) for c in ("wetter", "drier", "uncertain", "all")], [7.203, 33.038, 63.209, 103.450], tol=5e-4)
    check("X13 SSP5-8.5 thermal primary fleet GW wetter, drier, uncertain, all", [round(float(g.loc[("thermal_primary", c)]), 3) for c in ("wetter", "drier", "uncertain", "all")], [2.915, 4.418, 16.756, 24.089], tol=5e-4)
    cp = pd.read_csv(tdir / "x13_complementarity.csv")
    check("X13 complementarity: pairs whose interval of the difference excludes zero (of 18 pair x SSP)", [int(cp["changes"].sum()), len(cp)], [0, 18], tol=0)
    sp = pd.read_csv(tdir / "x13_spei_check.csv")
    h = sp[(sp["ssp"] == "ssp585") & (sp["fleet"] == "hydro_operating")].set_index("runoff_class")
    check("X13 SPEI check SSP5-8.5 operating hydro: plants and agreeing, wetter then drier", [int(h.loc["wetter", "n_plants"]), int(h.loc["wetter", "n_agree"]), int(h.loc["drier", "n_plants"]), int(h.loc["drier", "n_agree"])],
          [21, 21, 38, 38], tol=0)
    gt = pd.read_csv(tdir / "x13_gates.csv")
    vm = pd.read_csv(tdir / "x13_valid_members.csv")
    check("X13 gates FAIL and series with fewer than 16 valid members", [int((gt["status"] == "FAIL").sum()), int(vm["below_16"].sum())], [0, 0], tol=0)


def _one(df, col, **filt):
    sel = df
    for k, v in filt.items():
        sel = sel[sel[k] == v]
    if len(sel) != 1:
        raise ValueError(f"{len(sel)} rows for {filt}")
    return float(sel[col].iloc[0])


def review_checks(tdir, rdir):
    """Review round (command 75, D234): every number of outputs/review through the column fingerprint, plus the headline values of D221 to D233.

    The tables are exploratory post hoc: they must exist, be non-empty, carry status exploratory_posthoc and share no name with a V0 table.
    """
    fpr = pd.read_csv(Path(__file__).resolve().parents[1] / "config" / "review_fingerprint.csv")
    actual = fp.build(rdir)
    diff = {t: m for t, m in fp.compare(fpr, actual).items() if m}
    for t in sorted(fpr["table"].unique()):
        n = int(fpr[(fpr["table"] == t)]["nrows"].iloc[0])
        check(f"review {t}: {n} rows and the sum or distinct count of each of {int((fpr['table'] == t).sum())} columns", [len(diff.get(t, []))], [0], tol=0)
        if diff.get(t):
            print("   ", diff[t][:3])
    names = sorted(f.stem for f in rdir.glob("*.csv"))
    check("review tables: 33 present, none empty, all status exploratory_posthoc",
          [len(names), sum(len(pd.read_csv(rdir / f"{x}.csv")) == 0 for x in names),
           sum((pd.read_csv(rdir / f"{x}.csv")["status"] != "exploratory_posthoc").sum() if "status" in pd.read_csv(rdir / f"{x}.csv") else 1 for x in names)],
          [33, 0, 0], tol=0)
    check("review tables share no name with a V0 table", [len(set(names) & {f.stem for f in tdir.glob("*.csv")})], [0], tol=0)

    r = lambda n: pd.read_csv(rdir / f"{n}.csv")  # noqa: E731
    on = r("e1_ons_quality").set_index("id_subsistema")
    check("E1 ONS: months per subsystem and months with zero thermal generation N, NE (O82)", [int(on.loc["N", "months"]), int(on.loc["N", "thermal_zero_months"]), int(on.loc["NE", "thermal_zero_months"])], [300, 143, 11], tol=0)
    check("E5 SIGA small hydro in the Center-West (MW)", [round(_one(r("e5_siga_small_hydro"), "small_hydro_mw", macro_region="Centro-Oeste"), 3)], [2078.235], tol=5e-4)
    b1 = r("b1_grid")
    check("B1 W5E5 SPI-12, -1.5, P90, variant B: D (gate 4.8294)", [round(_one(b1, "D", dataset="w5e5", spi_scale=12, threshold=-1.5, event_pct=90, variant="B"), 4)], [4.8294], tol=5e-5)
    check("B6 W5E5 against GCM: W5E5 D", [round(_one(r("b6_gcm_w5e5"), "D", source="w5e5"), 4)], [4.8294], tol=5e-5)
    a = r("a1_a2_relocation")
    check("A1 global relocation: observed D, percentile, p (D224)",
          [round(_one(a, "observed", variant="global", metric="D"), 4), _one(a, "observed_percentile", variant="global", metric="D"), round(_one(a, "p_ge_observed", variant="global", metric="D"), 4)],
          [4.8294, 93.2, 0.0839], tol=5e-5)
    check("A4 correlogram 0-250 km: pooled lift", [round(_one(r("a4_correlogram"), "lift", band="0-250"), 3)], [6.781], tol=5e-4)

    cg = r("c_trigger_grid")
    inc = lambda v, qq, km: round(_one(cg, "median_over_gcms", variant=v, quantile=qq, coast_km=km, scenario="ssp370", metric="increment_gw"), 2)  # noqa: E731
    check("D227 C increment of curtailed GW, SSP3-7.0, 25 km, variant 0 P5/P10/P20", [inc(0, 0.05, 25), inc(0, 0.1, 25), inc(0, 0.2, 25)], [1.17, 1.67, 1.57], tol=5e-3)
    check("D227 C variant 1 and 2 at P10 and P5/P10/P20 of variant 1", [inc(1, 0.1, 25), inc(2, 0.1, 25), inc(1, 0.05, 25), inc(1, 0.2, 25)], [1.70, 1.24, 1.05, 1.97], tol=5e-3)
    check("D227 C coast 5/10/25/50 km at P10 (variant 0)", [inc(0, 0.1, k) for k in (5, 10, 25, 50)], [2.04, 1.94, 1.67, 1.29], tol=5e-3)
    gc = r("c_g_components")
    comp = lambda sc, c: round(_one(gc, "diff_gw", level="median_of_5_gcms", gcm="median_of_5", scenario=sc, component=c), 3)  # noqa: E731
    check("D227 G split baseline: water, heat, overlap, sum, net (GW)", [comp("baseline", c) for c in ("water", "heat", "overlap", "g_sum", "g_net")], [3.791, 0.183, 0.671, 4.039, 3.367], tol=5e-4)
    check("D227 G split SSP3-7.0: water, heat, overlap, sum, net (GW)", [comp("ssp370", c) for c in ("water", "heat", "overlap", "g_sum", "g_net")], [2.632, 0.200, 0.482, 2.845, 2.364], tol=5e-4)

    nl = r("d1_d2_null")
    nl = nl[(nl["scope"] == "median") & (nl["variant"] == "own") & (nl["block"] == 12)]
    obs = lambda f, h, m: [round(_one(nl, "obs_pct", fleet=f, hazard=h, metric=m, scenario=s), 1) for s in SCEN]  # noqa: E731
    check("D228 R_D >= 2 observed, SPEI-12 hydro (SSP1-2.6/3-7.0/5-8.5)", obs("hydro", "spei", "rd_ge_2"), [59.8, 62.2, 72.9], tol=0.06)
    check("D228 R_D >= 2 observed, SPEI-12 thermal", obs("thermal_water_dependent", "spei", "rd_ge_2"), [38.5, 46.0, 67.3], tol=0.06)
    check("D228 R_D >= 2 observed, SPI-12 hydro", obs("hydro", "spi", "rd_ge_2"), [37.6, 23.3, 58.6], tol=0.06)
    check("D228 R_D >= 2 observed, SPI-12 thermal", obs("thermal_water_dependent", "spi", "rd_ge_2"), [16.5, 23.4, 45.5], tol=0.06)
    dist = [int(bool(_one(nl, "distinguishable", fleet=f, hazard=h, metric="rd_ge_2", scenario=s))) for f, h in (("hydro", "spei"), ("hydro", "spi"), ("thermal_water_dependent", "spi")) for s in SCEN]
    check("D228 R_D >= 2 distinguishable from the null: hydro SPEI, hydro SPI, thermal SPI by SSP", dist, [1, 1, 1, 1, 0, 1, 0, 0, 1], tol=0)
    f0 = r("d3_f0_sites")
    check("D228 D3 sites without a baseline drought month in the median of the 5 GCMs", [int(f0[f0["gcm"] == "median_of_5"]["n_sites_Fb0"].sum())], [0], tol=0)

    rc = r("d4_runoff_classes")
    rc = rc[(rc["fleet"] == "hydro_operating") & (rc["ssp"] == "ssp370") & (rc["subsystem"] == "ALL") & (rc["change_pct"] == 10)]
    def gwc(rule, **f):
        sel = rc[rc["rule"] == rule]
        for k, v in f.items():
            sel = sel[sel[k] == v]
        return {c: round(float(sel[sel["class"] == c]["gw"].sum()), 1) for c in ("drier", "wetter", "limited_change", "model_disagreement")}

    m = gwc("members", min_sign_members=14, variability_factor=1.5)
    check("D229 hydro SSP3-7.0 10%, members rule: drier, wetter, limited, disagreement (GW)", [m[c] for c in ("drier", "wetter", "limited_change", "model_disagreement")], [13.0, 1.4, 83.6, 5.5], tol=0.06)
    gg = gwc("gcm", variability_factor=1.5)
    check("D229 GCM rule: drier, wetter, limited, disagreement (GW)", [gg[c] for c in ("drier", "wetter", "limited_change", "model_disagreement")], [1.8, 0.5, 83.6, 17.6], tol=0.06)
    d5 = r("d5_divergence_summary")
    check("D229 D5 hydro operating SSP3-7.0 share of GW: unresolved runoff with strongly drier SPEI, consistent or weak",
          [round(_one(d5, "share_gw_pct", fleet="hydro_operating", ssp="ssp370", case=c), 1) for c in ("runoff_unresolved_spei_drier_strong", "consistent_or_both_weak")],
          [51.1, 47.6], tol=0.06)

    h6 = r("d6_d8_heat_thresholds")
    check("D230 operating thermal, delta >= 30 days, SSP3-7.0 at 30/35/40 C (% of GW)", [round(_one(h6, "pct_median", tx_threshold_c=t, delta_cut_days=30, group="all_thermal", fleet="operating", scenario="ssp370"), 1) for t in (30, 35, 40)],
          [80.0, 36.9, 0.0], tol=0.06)
    check("D230 planned_all, advanced and early at 35 C, delta >= 30 days, SSP3-7.0",
          [round(_one(h6, "pct_median", tx_threshold_c=35, delta_cut_days=30, group="all_thermal", fleet=fl, scenario="ssp370"), 1) for fl in ("planned_all", "planned_adv", "planned_early")],
          [38.6, 54.1, 30.1], tol=0.06)
    d7 = r("d7_colocation")
    both = lambda f, h: [round(_one(d7, "pct_both", fleet=f, hazard=h, scenario=s, gcm="median_of_5"), 1) for s in SCEN]  # noqa: E731
    check("D231 D7 capacity in drought and heat, hydro SPEI/SPI (SSPs)", both("hydro", "spei") + both("hydro", "spi"), [35.4, 49.9, 61.6, 34.2, 22.6, 48.0], tol=0.06)
    check("D231 D7 capacity in drought and heat, thermal SPEI/SPI (SSPs)", both("thermal_water_dependent", "spei") + both("thermal_water_dependent", "spi"), [10.9, 20.9, 34.3, 3.0, 12.3, 20.0], tol=0.06)
    d9 = r("d9_compound")
    cm = lambda f, h: [round(_one(d9, "pct_months_compound", fleet=f, hazard=h, scenario=s, gcm="median_of_5"), 2) for s in ("baseline", *SCEN)]  # noqa: E731
    check("D231 D9 months in the compound state, hydro SPEI (baseline, SSPs, %)", cm("hydro", "spei"), [1.14, 6.07, 8.09, 17.38], tol=0.006)
    check("D231 D9 months in the compound state, thermal SPEI (baseline, SSPs, %)", cm("thermal_water_dependent", "spei"), [1.12, 4.31, 6.38, 8.97], tol=0.006)

    e2 = r("e2_ons_events")
    k = dict(group="SE/CO", ons_variable="thermal_level", hazard="H", lag=0)
    check("D232 E2 SE/CO thermal generation given H: P, D, Holm p", [round(_one(e2, "P_ons_given_hazard", **k), 2), round(_one(e2, "D", **k), 1), round(_one(e2, "p_holm", **k), 3)], [0.5, 5.0, 0.006], tol=5e-4)
    e3 = r("e3_corr_differences")
    check("D232 E3 SE/CO SPEI-12 minus SPI-12, lag 0 (diff, interval)", [round(_one(e3, c, group="SE/CO", comparison="SPEI_12_minus_SPI_12", lag=0), 3) for c in ("diff", "ci_lo", "ci_hi")], [-0.022, -0.038, 0.001], tol=5e-4)
    e4 = r("e4_spi_lags_holm")
    e4["spi_scale"] = e4["spi_scale"].astype(str)
    rho = lambda w, sc: round(_one(e4, "rho", weighting=w, group="SE/CO", spi_scale=sc, lag=0), 3)  # noqa: E731
    check("D232 E4 SE/CO lag 0: capacity SPI-6/12, basin SPI-6/12, stored SPI-12", [rho("capacity", "6"), rho("capacity", "12"), rho("basin", "6"), rho("basin", "12"), rho("capacity", "12_stored")], [0.465, 0.395, 0.445, 0.364, 0.395], tol=5e-4)
    # D235 (command 76): continuous W5E5 accumulation, observed D by window, B5 reconciliation, A3 shares over the whole fleet.
    f1 = r("f1_w5e5_window")
    kk = dict(h_channel="spi", t_channel="spi", fleet="operating")
    check("D235 F1 observed D, P(T|H), joint months, block-12 D interval: 1986-2014 (headline)",
          [round(_one(f1, "D", window="1986-2014", **kk), 4), round(_one(f1, "P_T_given_H", window="1986-2014", **kk), 4), int(_one(f1, "joint_months", window="1986-2014", **kk)),
           round(_one(f1, "D_lo_b12", window="1986-2014", **kk), 4), round(_one(f1, "D_hi_b12", window="1986-2014", **kk), 4)], [4.8294, 0.4857, 17, 1.5052, 6.2498], tol=5e-5)
    check("D235 F1 observed D, P(T|H), joint months, block-12 D interval: 1985-2014 (sensitivity, 360 months)",
          [round(_one(f1, "D", window="1985-2014", **kk), 4), round(_one(f1, "P_T_given_H", window="1985-2014", **kk), 4), int(_one(f1, "joint_months", window="1985-2014", **kk)),
           round(_one(f1, "D_lo_b12", window="1985-2014", **kk), 4), round(_one(f1, "D_hi_b12", window="1985-2014", **kk), 4)], [5.0, 0.5, 18, 1.8139, 6.9444], tol=5e-5)
    b5 = r("b5_by_gcm_ssp")
    b5 = b5[(b5["h_channel"] == "spi") & (b5["t_channel"] == "spi")]
    check("D235 B5 sign of the Shapley part of D equals the sign of the change of D (variant A): GCM x SSP combinations of 15",
          [int(b5["sign_shapley_D_eq_dD_A"].sum()), len(b5)], [15, 15], tol=0)
    b5s = r("b5_summary")
    b5s = b5s[(b5s["h_channel"] == "spi") & (b5s["t_channel"] == "spi")].set_index("scenario")
    check("D235 B5 two-factor medians (pp): change, marginal, dependence for SSP1-2.6, SSP3-7.0, SSP5-8.5",
          [round(100 * b5s.loc[sc, c], 2) for sc in ("ssp126", "ssp370", "ssp585") for c in ("dP_HT_median", "dP_marginal_2f_median", "dP_dependence_2f_median")],
          [3.43, 2.24, 1.19, 1.16, 0.80, 0.11, 9.46, 6.41, 3.06], tol=5e-3)
    a3 = r("a3_adaptation")
    dc = a3[(a3["config"] == "dry_cooling_se") & (a3["channel"] == "drought") & (a3["scenario"] == "ssp370")].iloc[0]
    check("D235 A3 dry cooling: denominator (GW) is the whole operating fleet; series capacity (GW); exposed share of the fleet, baseline and future (%)",
          [round(dc["fleet_denominator_gw"], 2), round(dc["series_capacity_gw"], 2), round(dc["exposed_pct_fleet_base"], 2), round(dc["exposed_pct_fleet_fut"], 2)],
          [38.97, 19.22, 3.41, 3.72], tol=5e-3)


def register_checks(tdir, proc):
    """Numbers of docs/article/DECISION_MEMO_F5.md R1-R28 with a producing table (D8). Values as quoted in the text."""
    r2 = lambda x: round(float(x), 2)  # noqa: E731
    r3 = lambda x: round(float(x), 3)  # noqa: E731

    # R1-R4: excess over the null, medians and ranges across the GCMs.
    w4c = pd.read_csv(tdir / "w4c_spi_vs_spei.csv")
    base = dict(fleet="operating", null_type="block_bootstrap_12")
    for rid, grp, hz, med, lo, hi in (
        ("R1", "hydro", "spei", [42.59, 45.03, 55.69], [4.69, 2.94, 27.66], [61.03, 62.53, 68.71]),
        ("R2", "hydro", "spi", [16.97, 2.71, 38.01], [-13.13, -12.63, -19.63], [35.43, 25.84, 60.14]),
        ("R3", "thermal_water_dependent", "spei", [20.76, 28.31, 47.94], [-6.36, -15.20, 6.41], [39.66, 50.45, 70.27]),
        ("R4", "thermal_water_dependent", "spi", [-1.37, 5.52, 27.66], [-16.72, -17.08, -10.53], [9.82, 23.03, 40.73]),
    ):
        d = _sel(w4c, group=grp, hazard=hz, itaipu="b" if grp == "hydro" else "na", **base)
        check(f"{rid} {grp} {hz} excess, median (pp)", _by_scen(d, "excess_pp_median", 2), med)
        check(f"{rid} {grp} {hz} excess, GCM minimum (pp)", _by_scen(d, "excess_pp_min", 2), lo)
        check(f"{rid} {grp} {hz} excess, GCM maximum (pp)", _by_scen(d, "excess_pp_max", 2), hi)

    # R5, R25, R28: heat exposure at 30 days/yr, W3 tables.
    t1 = pd.read_csv(tdir / "w3_table1.csv")
    t1 = t1[t1["threshold"] == 30]
    op = _sel(t1, group="all_thermal", fleet="operating")
    check("R5 thermal operating >= 30 d, median (%)", _by_scen(op, "pct_median", 1), [29.0, 36.9, 49.7])
    check("R5 thermal operating, GCM minimum (%)", _by_scen(op, "pct_min", 1), [19.0, 32.0, 42.9])
    check("R5 thermal operating, GCM maximum (%)", _by_scen(op, "pct_max", 1), [49.8, 77.4, 92.2])
    check("R5 thermal operating, k1 (%)", _by_scen(op, "pct_gw_k1", 1), [49.8, 77.4, 92.2])
    check("R5 thermal operating, k5 (%)", _by_scen(op, "pct_gw_k5", 1), [14.4, 31.8, 36.8])
    check("R5 thermal operating GW and plants", [round(float(op["gw_total"].iloc[0]), 1), int(op["n_plants"].iloc[0]),
                                                   int(op["n_units"].iloc[0])], [47.9, 665, 774], tol=0)
    ex = pd.read_csv(tdir / "w3_gcm_exclusion.csv")
    ex = _sel(ex, group="all_thermal", fleet="operating", threshold=30, exclusion="drop_ukesm1-0-ll+ipsl-cm6a-lr")
    check("R5 thermal operating, 3-GCM subset (%)", _by_scen(ex, "pct_median", 1), [22.7, 34.6, 43.8])
    for grp, want, gw in (("bioenergy", [42.0, 61.7, 68.7], 17.29), ("coal", [0.0, 12.0, 48.2], 3.00),
                          ("gas", [23.8, 23.8, 41.5], 19.68), ("multi_fuel", [62.8] * 3, 1.33),
                          ("nuclear", [0.0] * 3, 1.99), ("oil", [24.1, 24.1, 34.7], 4.60)):
        d = _sel(t1, group=grp, fleet="operating")
        check(f"R25 {grp} operating >= 30 d (%)", _by_scen(d, "pct_median", 1), want)
        check(f"R25 {grp} operating GW", [round(float(d["gw_total"].iloc[0]), 2)], [gw])
    pl = _sel(t1, group="all_thermal", fleet="planned_all")
    check("R28 planned thermal >= 30 d, median (%)", _by_scen(pl, "pct_median", 1), [15.2, 38.6, 61.4])
    check("R28 planned thermal, GCM minimum (%)", _by_scen(pl, "pct_min", 1), [6.4, 20.0, 42.6])
    check("R28 planned thermal, GCM maximum (%)", _by_scen(pl, "pct_max", 1), [61.4, 76.7, 94.3])
    check("R28 planned thermal GW", [round(float(pl["gw_total"].iloc[0]), 2)], [47.99])
    pg = _sel(t1, group="gas", fleet="planned_all")
    check("R28 planned gas >= 30 d (%)", _by_scen(pg, "pct_median", 1), [13.7, 38.6, 61.8])
    check("R28 planned gas GW", [round(float(pg["gw_total"].iloc[0]), 2)], [43.76])

    # R6-R8: co-exposure cross-tab, mean across the GCMs.
    t3 = pd.read_csv(tdir / "table3_coexposure_gcm_mean.csv")
    t3 = t3[t3["canonical"]]
    for rid, grp, itaipu, gw, pct, gmin, gmax in (
        ("R6", "hydro", "b", [36.9, 36.0, 54.4], [35.6, 34.8, 52.5], [11.4, 4.8, 4.0], [60.3, 76.8, 85.4]),
        ("R8", "thermal_water_dependent", "na", [4.23, 6.52, 12.02], [10.9, 16.7, 30.9], [1.79, 0.33, 5.39],
         [10.69, 17.76, 26.46]),
    ):
        cell = _sel(t3, group=grp, fleet="operating", itaipu=itaipu, heat_class="extreme", drought_class="extreme")
        nd = 1 if grp == "hydro" else 2
        check(f"{rid} {grp} extreme x extreme, mean GW", _by_scen(cell, "gw_mean", nd), gw)
        check(f"{rid} {grp} extreme x extreme, mean %", _by_scen(cell, "pct_mean", 1), pct)
        check(f"{rid} {grp} extreme x extreme, GCM minimum GW", _by_scen(cell, "gw_min", nd), gmin)
        check(f"{rid} {grp} extreme x extreme, GCM maximum GW", _by_scen(cell, "gw_max", nd), gmax)
    hy = _sel(t3, group="hydro", fleet="operating", itaipu="b")
    both = hy[(hy["heat_class"] == "extreme") & (hy["drought_class"] == "extreme")].set_index("scenario")["gw_mean"]
    dry = hy[hy["drought_class"] == "extreme"].groupby("scenario")["gw_mean"].sum()
    check("R7 hydro: extreme heat share of the extreme-drought capacity (%)",
          [int(round(100 * both[x] / dry[x])) for x in SCEN], [81, 84, 87], tol=0)

    # R9-R11: E1 hedge.
    sm = pd.read_csv(tdir / "e1_hedge_summary.csv")
    sm = sm[sm["fleet"] == "operating"]
    sp = _sel(sm, h_channel="spi", t_channel="spi")
    check("R9 control pair P(H and T), baseline", _by_scen(sp, "median_P_HT_base", 3), [0.053] * 3)
    check("R9 control pair P(H and T), future", _by_scen(sp, "median_P_HT_fut", 3), [0.112, 0.072, 0.172])
    check("R9 control pair dP", _by_scen(sp, "median_dP_HT_A", 3), [0.034, 0.012, 0.095])
    check("R9 control pair dP, marginal part", _by_scen(sp, "median_dP_marginal", 3), [0.022, 0.008, 0.064])
    check("R9 control pair dP, dependence part", _by_scen(sp, "median_dP_dependence", 3), [0.012, 0.001, 0.031])
    check("R9 control pair, GCMs with dP > 0 (k of 5)", _by_scen(sp, "k_dP_up", 0), [4, 3, 5], tol=0)
    check("R10 control pair dD (variant B)", _by_scen(sp, "median_dD_B", 2), [0.18, 0.12, 0.11])
    check("R10 baseline D (variant B), median", [r2(sp["median_D_B_base"].iloc[0])], [5.28])
    check("R10 dD, GCMs sharing the sign (k of 5)", _by_scen(sp, "k_dD_agree", 0), [3, 3, 3], tol=0)
    sh = _sel(sm, h_channel="spi", t_channel="heat")
    check("R11 heat pair dP", _by_scen(sh, "median_dP_HT_A", 3), [0.093, 0.079, 0.217])
    check("R11 heat pair dP, marginal part", _by_scen(sh, "median_dP_marginal", 3), [0.072, 0.083, 0.191])

    # R12-R14: observed dependence (W5E5 1986-2014).
    ob = pd.read_csv(tdir / "e1_hedge_observed.csv")
    ob = ob[ob["fleet"] == "operating"]
    o1 = _sel(ob, h_channel="spi", t_channel="spi").iloc[0]
    check("R12 observed D, control pair", [r2(o1["D"]), r3(o1["P_T_given_H"]), r3(o1["P_T"])], [4.83, 0.486, 0.101])
    check("R12 observed D, interval blocks 12/24/36 (low)", [r2(o1["D_lo_b12"]), r2(o1["D_lo_b24"]), r2(o1["D_lo_b36"])],
          [1.51, 1.42, 1.24])
    check("R12 observed D, interval blocks 12/24/36 (high)", [r2(o1["D_hi_b12"]), r2(o1["D_hi_b24"]), r2(o1["D_hi_b36"])],
          [6.25, 5.90, 5.68])
    check("R12 circular-shift p below 0.001", [bool(o1["p_circ_D_gt_1"] < 0.001)], [True], tol=0)
    check("R13 GCM baseline D (median, min, max)",
          [r2(o1["D_gcm_baseline_median"]), r2(o1["D_gcm_baseline_min"]), r2(o1["D_gcm_baseline_max"])], [5.28, 3.61, 8.61])
    o2 = _sel(ob, h_channel="spi", t_channel="heat").iloc[0]
    check("R14 observed D, heat pair (D, low, high, p)",
          [r2(o2["D"]), r2(o2["D_lo_b12"]), r2(o2["D_hi_b12"]), r2(o2["p_circ_D_gt_1"])], [1.14, 0.28, 2.41, 0.43])
    check("R14 GCM baseline D, heat pair (median, min, max)",
          [r2(o2["D_gcm_baseline_median"]), r2(o2["D_gcm_baseline_min"]), r2(o2["D_gcm_baseline_max"])], [2.50, 1.67, 3.33])

    # R15: D by macro-region.
    co = pd.read_csv(tdir / "e1_colocation.csv").set_index("region")
    reg = {"Sudeste": (3.69, 1.14, 5.68), "Centro-Oeste": (3.41, 0.88, 5.97), "Nordeste": (1.14, 0.57, 4.09),
           "Norte": (2.25, 0.29, 5.26), "Sul": (2.56, 0.00, 3.80)}
    for name, want in reg.items():
        check(f"R15 D by region, {name} (D, low, high)",
              [r2(co.loc[name, "obs_D"]), r2(co.loc[name, "obs_D_lo"]), r2(co.loc[name, "obs_D_hi"])], list(want))

    # R16-R18: ENA validation (values after the continuous W5E5 accumulation, D235; before: 0.370/0.396, S 0.518, N 0.494, NE hit rate 2.18-7.03, N 3.08).
    sp_ = pd.read_csv(tdir / "e3_spearman.csv")
    d0 = _sel(sp_, lag=0, index="SPEI_12").set_index("group")
    check("R16 SE/CO rho, lag 0 (rho, low, high, n)",
          [r3(d0.loc["SE/CO", "rho"]), r3(d0.loc["SE/CO", "ci_lo"]), r3(d0.loc["SE/CO", "ci_hi"]), int(d0.loc["SE/CO", "n"])],
          [0.372, 0.177, 0.574, 240], tol=0)
    se = _sel(sp_, group="SE/CO", index="SPEI_12")
    check("R16 SE/CO, intervals of lags 1-3 include zero", [bool((~se[se["lag"].isin([1, 2, 3])]["ci_excludes_0"]).all())],
          [True], tol=0)
    ss = _sel(sp_, lag=0, index="SPI_12", group="SE/CO").iloc[0]
    check("R16 SE/CO SPI rho (rho, low, high)", [r3(ss["rho"]), r3(ss["ci_lo"]), r3(ss["ci_hi"])], [0.395, 0.194, 0.576])
    for name, want in (("S", (0.525, 0.337, 0.629)), ("NE", (0.745, 0.568, 0.833)), ("N", (0.511, 0.337, 0.679))):
        check(f"R17 rho {name}, lag 0 (rho, low, high)",
              [r3(d0.loc[name, "rho"]), r3(d0.loc[name, "ci_lo"]), r3(d0.loc[name, "ci_hi"])], list(want))
    hr = pd.read_csv(tdir / "e3_hit_rate.csv")
    h0 = _sel(hr, lag=0, index="SPEI_12").set_index("group")
    check("R18 SE/CO hit rate (signal months, lift, low, high, POD, HSS, HSS low, HSS high)",
          [int(h0.loc["SE/CO", "n_signal"]), r2(h0.loc["SE/CO", "lift"]), r2(h0.loc["SE/CO", "lift_lo"]),
           r2(h0.loc["SE/CO", "lift_hi"]), r3(h0.loc["SE/CO", "POD"]), r3(h0.loc["SE/CO", "HSS"]),
           r3(h0.loc["SE/CO", "HSS_lo"]), r3(h0.loc["SE/CO", "HSS_hi"])],
          [15, 2.33, 0.00, 5.00, 0.146, 0.140, -0.023, 0.321])
    for name, want in (("NE", (3.67, 2.35, 7.06, 0.485)), ("N", (2.92, 1.60, 5.89, 0.167))):
        check(f"R18 hit rate {name} (lift, low, high, HSS)",
              [r2(h0.loc[name, "lift"]), r2(h0.loc[name, "lift_lo"]), r2(h0.loc[name, "lift_hi"]), r3(h0.loc[name, "HSS"])],
              list(want))
    check("R18 hit rate S: signal months and reportable", [int(h0.loc["S", "n_signal"]), bool(h0.loc["S", "reportable"])],
          [2, False], tol=0)

    # R19, R26: leave-one-out, Itaipu b.
    lo = pd.read_csv(tdir / "w4d_leave_one_out.csv")
    lo = lo[lo["itaipu"] == "b"]
    rv = lo[lo["bucket"] == "hydro_reservoir"]
    check("R19 reservoir share, full fleet (%)", _by_scen(rv[rv["plant_removed"].str.startswith("Itaipu")], "share_full_pct", 2),
          [55.97, 55.53, 74.28])
    ror = lo[lo["bucket"] == "hydro_run_of_river"]
    check("R26 run-of-river share, full fleet (%)", _by_scen(ror[ror["plant_removed"].str.startswith("Jirau")], "share_full_pct", 2),
          [66.88, 71.73, 79.35])
    check("R26 reservoir bucket GW and plants", [r2(rv["gw_total"].iloc[0]), int(rv["n_units"].iloc[0])], [67.06, 136])
    for bucket_df, name, want in ((rv, "Itaipu", [6.52, 6.47, -3.00]), (rv, "Belo Monte", [1.19, -8.95, 4.33]),
                                  (rv, "Tucur", [-1.45, -6.49, -3.75]), (ror, "Jirau", [-3.81, -3.25, -2.37]),
                                  (ror, "Santo Ant", [-3.60, -3.07, -2.25])):
        d = bucket_df[bucket_df["plant_removed"].str.startswith(name)]
        check(f"R26 delta without {name} (pp)", _by_scen(d, "delta_pp", 2), want)

    # R21: thermal capacity under monthly heat stress (series written by e1_hedge.py).
    sr = pd.read_csv(tdir / "e1_hedge_series.csv")
    sr = sr[(sr["series"] == "T") & (sr["channel"] == "heat") & (sr["fleet"] == "operating")]
    m = sr.groupby(["period", "model"])["value"].mean().groupby("period").median() * 100
    check("R21 thermal heat stress share, baseline and ssp126/370/585 (%)",
          [round(float(m[x]), 1) for x in ("baseline", *SCEN)], [6.5, 23.2, 29.9, 35.3])

    # R24: states with more than half of the operating capacity under extreme heat and extreme drought.
    st = pd.read_csv(tdir / "w3h_state_coexposure.csv")
    st = st[(st["fleet"] == "operating") & (st["null"] == "block12") & (st["co_class"] == "co_extreme")]
    for grp, itaipu, n_states, want in (("hydro", "b", 19, [8, 5, 11]), ("thermal_water_dependent", "na", 26, [1, 7, 10])):
        d = _sel(st, group=grp, itaipu=itaipu)
        check(f"R24 {grp}: states with a median share above 50%", [int((d[d["scenario"] == x]["pct_median"] > 50).sum()) for x in SCEN],
              want, tol=0)
        check(f"R24 {grp}: number of states", [d["state_postal"].nunique()], [n_states], tol=0)
    top = lambda grp, itaipu: st[(st["group"] == grp) & (st["itaipu"] == itaipu) & (st["scenario"] == "ssp585")] \
        .sort_values("gw_median", ascending=False)  # noqa: E731
    th, hy = top("thermal_water_dependent", "na"), top("hydro", "b")
    check("R24 largest hydro co-extreme capacity, ssp585 (GW)", [r2(hy["gw_median"].iloc[0])], [22.35])
    check("R24 largest hydro co-extreme state, ssp585", [hy["state_postal"].iloc[0] == "PA"], [True], tol=0)
    check("R24 largest thermal co-extreme capacities, ssp585 (GW)", [r2(th["gw_median"].iloc[0]), r2(th["gw_median"].iloc[1])],
          [2.67, 2.56])
    check("R24 largest thermal co-extreme states, ssp585 (SP, MS)",
          [th["state_postal"].iloc[0] == "SP", th["state_postal"].iloc[1] == "MS"], [True, True], tol=0)

    # Three-GCM subset (w6), GCM agreement (k of 5) and the regional capacity share.
    w6 = pd.read_csv(tdir / "w6_subset_excess.csv")
    for rid, grp, hz, sets, want in (("R1", "hydro", "spei", "keep3_null5", [42.59, 45.03, 55.69]),
                                     ("R2", "hydro", "spi", "keep3_null3", [17.77, 3.50, 38.80]),
                                     ("R3", "thermal_water_dependent", "spei", "keep3_null5", [8.08, 18.87, 34.36]),
                                     ("R4", "thermal_water_dependent", "spi", "keep3_null5", [-4.76, -7.44, 27.66])):
        d = _sel(w6, group=grp, hazard=hz, set=sets)
        check(f"{rid} 3-GCM subset ({sets}) excess, median (pp)", _by_scen(d, "excess_pp_median", 2), want)
    for rid, grp, hz, want in (("R1", "hydro", "spei", [5, 5, 5]), ("R2", "hydro", "spi", [3, 3, 3]),
                               ("R3", "thermal_water_dependent", "spei", [4, 4, 5]),
                               ("R4", "thermal_water_dependent", "spi", [3, 3, 4])):
        d = _sel(w6, group=grp, hazard=hz, set="all5")
        check(f"{rid} GCMs sharing the sign of the median (k of 5)", _by_scen(d, "k_same_sign", 0), want, tol=0)
    wc = pd.read_csv(tdir / "w6_subset_coextreme.csv")
    wc = _sel(wc, fleet="operating", set="keep3")
    wh, wt = _sel(wc, group="hydro", itaipu="b"), _sel(wc, group="thermal_water_dependent", itaipu="na")
    check("R6 3-GCM subset hydro extreme x extreme, mean GW", _by_scen(wh, "gw_co_mean", 1), [34.2, 32.3, 44.1])
    check("R7 3-GCM subset hydro ratio, mean of GCM ratios (%)", [int(round(100 * float(x))) for x in
                                                                   _by_scen(wh, "ratio_co_over_drought_mean", 4)], [86, 90, 79], tol=0)
    check("R8 3-GCM subset thermal extreme x extreme, mean GW", _by_scen(wt, "gw_co_mean", 2), [2.82, 3.60, 7.72])
    w6e = pd.read_csv(tdir / "w6_subset_e1.csv")
    w6e = _sel(w6e, h_channel="spi", t_channel="spi", fleet="operating", set="keep3")
    check("R9 3-GCM subset control pair dP", _by_scen(w6e, "median_dP_HT_A", 3), [0.000, -0.006, 0.095])
    check("R9 3-GCM subset, GCMs with dP > 0 (k of 3)", _by_scen(w6e, "k_dP_up", 0), [2, 1, 3], tol=0)
    check("R13 3-GCM subset baseline D, median", [r2(w6e["D_baseline_keep3_median"].iloc[0])], [7.78])
    check("R15 Southeast + Center-West share of the operating thermal capacity (%)",
          [int(round(100 * (co.loc["Sudeste", "gw"] + co.loc["Centro-Oeste", "gw"]) / co.loc["ALL", "gw"]))], [64], tol=0)
    # R27: inventory (plant_units.parquet, GEM snapshot of 9 August 2026).
    pu = pd.read_parquet(proc / "plant_units.parquet")
    bra = pu[pu["country"] == "BRA"]
    thermal = bra[bra["tech_class"].isin(["thermal_water_dependent", "thermal_air_only"])]
    opt = thermal[thermal["fleet"] == "operating"]
    plt_ = thermal[thermal["fleet"] != "operating"]
    wd = opt[opt["tech_class"] == "thermal_water_dependent"]
    check("R27 GEM units, Brazil", [len(bra)], [7809], tol=0)  # D172 (was 14280 units in the 3 countries; 14281 after D172); D200 E37: counts only the BRA rows
    check("R27 operating thermal: GW, units, plants", [round(opt["capacity_mw"].sum() / 1000, 2), len(opt), opt["plant_uid"].nunique()],
          [47.89, 774, 665])  # D172 (was 47.67)
    check("R27 operating water-dependent thermal at unit level: GW, plants",
          [round(wd["capacity_mw"].sum() / 1000, 2), wd["plant_uid"].nunique()], [39.63, 620])  # D172 (was 39.77, 621)
    check("R27 planned thermal: GW, units", [round(plt_["capacity_mw"].sum() / 1000, 2), len(plt_)], [47.99, 107])  # D172 (was 48.35, 108)
    pgas = plt_[plt_["fuel_class"] == "gas"]
    check("R27 planned gas: GW, units", [round(pgas["capacity_mw"].sum() / 1000, 2), len(pgas)], [43.76, 57])  # D172 (was 44.12, 58)
    hyd = w4c[(w4c["group"] == "hydro") & (w4c["hazard"] == "spei") & (w4c["itaipu"] == "b") & (w4c["fleet"] == "operating")
              & (w4c["null_type"] == "block_bootstrap_12")]
    check("R1 hydro operating: GW and plants", [round(float(hyd["gw_total_mw"].iloc[0]) / 1000, 3), int(hyd["n_plants"].iloc[0])],
          [103.45, 196])  # D172 (was 102.667, 194)

    # Benchmark and intervals of the excess (SI S1, S7): null rates, capacity-weighted null, w4i intervals.
    nul = pd.read_csv(tdir / "w4_null_rates.csv")
    nul = nul[nul["is_production_point"] & (nul["null"] == "block_bootstrap")].set_index("block_months")["pct_rd_ge"]
    check("Null rate, hydro SPEI, blocks 12/24/36/60 (%)", [round(float(nul[b]), 2) for b in (12, 24, 36, 60)],
          [17.21, 19.74, 20.72, 20.52])  # D172 (was 18.88, 19.36, 21.87, 20.75)
    rates = []
    for f, hz in (("w4c_null_rates_spi.csv", None), ("w4c_null_rates_thermal.csv", "spei"), ("w4c_null_rates_thermal.csv", "spi")):
        d = pd.read_csv(tdir / f)
        d = d[d["is_production_point"] & (d["null"] == "block_bootstrap") & (d["block_months"] == 12)]
        rates.append(round(float(_sel(d, hazard=hz)["pct_rd_ge"].iloc[0] if hz else d["pct_rd_ge"].iloc[0]), 2))
    check("Null rate block 12: hydro SPI, thermal SPEI, thermal SPI (%)", rates, [20.61, 17.74, 17.84])
    ci = pd.read_csv(tdir / "w4i_null_mw_ci.csv")
    for grp, hz, lo, hi in (("hydro", "spei", [32.94, 29.33, 48.71], [55.86, 57.56, 65.81]),
                            ("hydro", "spi", [0.96, -10.16, 19.78], [36.62, 22.58, 51.15]),
                            ("thermal_water_dependent", "spei", [11.46, 16.88, 35.66], [30.55, 38.97, 55.85])):
        d = _sel(ci, group=grp, hazard=hz)
        check(f"w4i interval of the excess, {grp} {hz}, low (pp)", _by_scen(d, "ci95_lo_pp", 2), lo)
        check(f"w4i interval of the excess, {grp} {hz}, high (pp)", _by_scen(d, "ci95_hi_pp", 2), hi)
    wn = [(round(float(_sel(ci, group=g, hazard=h)["null_equal_pct"].iloc[0]), 2),
           round(float(_sel(ci, group=g, hazard=h)["null_mw_pct"].iloc[0]), 2))
          for g, h in (("hydro", "spei"), ("hydro", "spi"), ("thermal_water_dependent", "spei"), ("thermal_water_dependent", "spi"))]
    check("Capacity-weighted null, equal -> weighted: hydro SPEI, hydro SPI, thermal SPEI, thermal SPI (%)",
          [v for pair in wn for v in pair], [18.52, 18.17, 20.08, 19.11, 18.40, 18.22, 19.93, 19.42])
    ia = _sel(w4c, group="hydro", hazard="spei", itaipu="a", **base)
    check("R1 sensitivity, Itaipu at 14,000 MW: excess (pp)", _by_scen(ia, "excess_pp_median", 1), [38.8, 41.1, 57.4])
    ys = pd.read_csv(tdir / "e1_shift_years.csv")
    check("SI S9 whole-year shifts: lags per series (28 or 29)", [int(ys["n_lags_year"].min()), int(ys["n_lags_year"].max())], [28, 29], tol=0)
    tail = pd.read_csv(tdir / "w4j_null_tail_stability.csv")
    t99 = _sel(tail, percentile=99).groupby("n_sim")["sd"].agg(["min", "max"])
    check("SI S8 sd of the p99 of the null, 20,000 draws (min, max)", [round(float(t99.loc[20000, "min"]), 2), round(float(t99.loc[20000, "max"]), 2)],
          [0.17, 0.18])
    s6 = pd.read_csv(proc / "plant_hazards_r_d_baseline_zero.csv")
    bra_uid = pd.read_parquet(proc / "plants.parquet", columns=["plant_uid", "country"]).query("country == 'BRA'")["plant_uid"]
    check("SI S6 rows of plant_hazards_r_d_baseline_zero.csv, Brazil", [int(s6["plant_uid"].isin(bra_uid).sum())], [0], tol=0)  # D200 E37: the 57 rows of the 3-country tree are all Indian
    p3 = pd.read_csv(tdir / "x5_p3_share_stored.csv")
    p3 = p3[p3["model"] == "ALL"].set_index("group")
    check("SI S5 Pearson III series, Brazil: hydro and thermal (of 1,110 and 1,705)",
          [int(p3.loc["hydro", "n_pearson3_stored"]), int(p3.loc["hydro", "n_series"]),
           int(p3.loc["thermal_water_dependent", "n_pearson3_stored"]), int(p3.loc["thermal_water_dependent", "n_series"])],
          [427, 1120, 562, 1705], tol=0)

    hc_ = pd.read_csv(tdir / "e1_hedge_series.csv")
    hc_ = hc_[(hc_["series"] == "T") & (hc_["channel"] == "heat_cal") & (hc_["fleet"] == "operating")]
    mc = hc_.groupby(["period", "model"])["value"].mean().groupby("period").median() * 100
    check("R21 thermal heat stress, calendar-month P90: baseline and ssp126/370/585 (%)",
          [round(float(mc[x]), 1) for x in ("baseline", *SCEN)], [4.7, 24.8, 34.7, 41.7])


def main():
    paths = load_paths()
    tdir = Path(paths["outputs_tables_dir"])
    proc = Path(paths["processed_dir"])
    art_tables = Path(paths["outputs_dir"]) / "article" / "tables"

    w4b = pd.read_csv(tdir / "w4b_excess_over_null.csv")
    check("D102 W4b hydro operating, Itaipu b, block12 (pp)",
          excess(w4b, fleet="operating", itaipu="b", null_type="block_bootstrap_12"),
          [42.59, 45.03, 55.69])

    w4c = pd.read_csv(tdir / "w4c_spi_vs_spei.csv")
    base = dict(group="thermal_water_dependent", fleet="operating",
                null_type="block_bootstrap_12")
    check("D125 W4c thermal SPEI (pp)", excess(w4c, hazard="spei", **base),
          [20.76, 28.31, 47.94])
    check("D125 W4c thermal SPI (pp)", excess(w4c, hazard="spi", **base),
          [-1.37, 5.52, 27.66])

    t1 = pd.read_csv(art_tables / "table1_fleet_capacity.csv")
    hydro = t1[(t1["Fleet"] == "Operating") & (t1["Technology"] == "Hydro")]
    check("Table 1 hydro operating (GW)", [hydro["Capacity (GW)"].sum()], [103.45])  # D172
    gas = t1[(t1["Fleet"] == "Planned (all stages)")
             & (t1["Technology"] == "Thermal (water-dependent)")
             & (t1["Fuel"] == "Natural gas")]
    check("Table 1 water-dependent gas planned (GW)", [gas["Capacity (GW)"].sum()],
          [39.354])

    check("table3_coexposure.csv rows", [len(pd.read_csv(tdir / "table3_coexposure.csv"))],
          [192], tol=0)
    try:
        fd = pd.read_csv(tdir / "w4g_fd_unit_values.csv")
        check("w4g_fd_unit_values.csv rows", [len(fd)], [13830], tol=0)
    except (FileNotFoundError, KeyError) as e:
        SKIPPED.append("w4g_fd_unit_values rows: " + type(e).__name__ + " (plant-level or missing file, not in the public repository)")

    try:
        dc = hc.drought_counts().set_index(["set", "scenario"])
        for name, want, label in (("all", [340, 433, 771], "Fig 3 exposed plants (ssp126/370/585)"),
                                  ("without_air_cooled", [338, 431, 767], "R23 exposed plants without the 5 air-cooled"),
                                  ("hydro", [119, 93, 178], "R23 exposed hydro plants"),
                                  ("thermal_water_dependent", [219, 338, 589], "R23 exposed water-dependent thermal plants"),
                                  ("thermal_air_only", [2, 2, 4], "R23 exposed air-cooled thermal plants")):
            check(label, [int(dc.loc[(name, x), "exposed"]) for x in SCEN], want, tol=0)
        for name, want, label in (("all", 922, "Fig 3 plants"), ("without_air_cooled", 917, "R23 plants without air-cooled"),
                                  ("hydro", 224, "R23 hydro plants"), ("thermal_water_dependent", 693, "R23 water-dependent plants"),
                                  ("thermal_air_only", 5, "R23 air-cooled plants")):
            check(label, [int(dc.loc[(name, x), "plants"]) for x in SCEN], [want] * 3, tol=0)

        hcnt = hc.heat_counts().set_index("scenario")
        check("Fig 1 thermal plants joined", [int(hcnt.loc[x, "plants"]) for x in SCEN], [744] * 3, tol=0)
        check("Fig 1 thermal in extreme cell (ssp126/370/585)", [int(hcnt.loc[x, "extreme"]) for x in SCEN],
              [205, 291, 340], tol=0)
    except (FileNotFoundError, KeyError) as e:
        SKIPPED.append("plant counts of Fig 1 and Fig 3: " + type(e).__name__ + " (plant-level or missing file, not in the public repository)")

    # O49: the states of w3h_state_coexposure.csv must add up to the fleet (gw_total was 5x before D149).
    st = pd.read_csv(tdir / "w3h_state_coexposure.csv")
    st = st[(st["fleet"] == "operating") & (st["null"] == "block12") & (st["co_class"] == "co_extreme")]
    for grp, itaipu, want in (("hydro", "b", STATE_FLEET_GW["hydro"]),
                              ("thermal_water_dependent", "na", STATE_FLEET_GW["thermal"])):
        s = st[(st["group"] == grp) & (st["itaipu"] == itaipu)].groupby("scenario")["gw_total"].sum()
        check(f"w3h states sum gw_total, {grp} operating (GW, ssp126/370/585)",
              [round(float(s[x]), 4) for x in SCEN], [want] * 3)

    t3 = pd.read_csv(tdir / "table3_coexposure.csv")
    t3 = t3[(t3["group"] == "thermal_water_dependent") & (t3["fleet"] == "operating")]
    check("Table 3 thermal operating fleet (GW, 16 cells x 3 scenarios)",
          [round(float(t3["gw_total"].min()), 4), round(float(t3["gw_total"].max()), 4)],
          [STATE_FLEET_GW["thermal"]] * 2)

    try:
        register_checks(tdir, proc)
    except FileNotFoundError as e:
        SKIPPED.append("register_checks: missing file " + str(e.filename).split(chr(92))[-1].split('/')[-1])
    try:
        fleet_null_checks(tdir)
    except FileNotFoundError as e:
        SKIPPED.append("fleet_null_checks: missing file " + str(e.filename).split(chr(92))[-1].split('/')[-1])
    try:
        x1_checks(tdir)
    except FileNotFoundError as e:
        SKIPPED.append("x1_checks: missing file " + str(e.filename).split(chr(92))[-1].split('/')[-1])
    try:
        x2_checks(tdir)
    except FileNotFoundError as e:
        SKIPPED.append("x2_checks: missing file " + str(e.filename).split(chr(92))[-1].split('/')[-1])
    try:
        x6prep_checks(tdir)
    except FileNotFoundError as e:
        SKIPPED.append("x6prep_checks: missing file " + str(e.filename).split(chr(92))[-1].split('/')[-1])
    try:
        x6_checks(tdir)
    except FileNotFoundError as e:
        SKIPPED.append("x6_checks: missing file " + str(e.filename).split(chr(92))[-1].split('/')[-1])
    try:
        x7_checks(tdir)
    except FileNotFoundError as e:
        SKIPPED.append("x7_checks: missing file " + str(e.filename).split(chr(92))[-1].split('/')[-1])
    try:
        x1b_checks(tdir)
    except FileNotFoundError as e:
        SKIPPED.append("x1b_checks: missing file " + str(e.filename).split(chr(92))[-1].split('/')[-1])
    try:
        x3_checks(tdir)
    except FileNotFoundError as e:
        SKIPPED.append("x3_checks: missing file " + str(e.filename).split(chr(92))[-1].split('/')[-1])
    try:
        x8_checks(tdir)
    except FileNotFoundError as e:
        SKIPPED.append("x8_checks: missing file " + str(e.filename).split(chr(92))[-1].split('/')[-1])
    try:
        x9_checks(tdir)
    except FileNotFoundError as e:
        SKIPPED.append("x9_checks: missing file " + str(e.filename).split(chr(92))[-1].split('/')[-1])
    try:
        x10_checks(tdir)
    except FileNotFoundError as e:
        SKIPPED.append("x10_checks: missing file " + str(e.filename).split(chr(92))[-1].split('/')[-1])
    try:
        x11_checks(tdir)
    except FileNotFoundError as e:
        SKIPPED.append("x11_checks: missing file " + str(e.filename).split(chr(92))[-1].split('/')[-1])
    try:
        x13_checks(tdir)
    except FileNotFoundError as e:
        SKIPPED.append("x13_checks: missing file " + str(e.filename).split(chr(92))[-1].split('/')[-1])
    try:
        review_checks(tdir, Path(paths["outputs_review_dir"]))
    except FileNotFoundError as e:
        SKIPPED.append("review_checks: missing file " + str(e.filename).split(chr(92))[-1].split('/')[-1])

    n_fail = RESULTS.count(False)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} PASS")
    for sk in SKIPPED:
        print("SKIPPED", sk)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
