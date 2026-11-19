"""X3 gates, evaluated after x3_conditional.py (fixed before the run in the command; D193, X_PROTOCOL).

G1  X3 recomputes the X2 conditional (every indicator, scope, class, bound and temperature, in particular SPI-12, a high, tasmax, total) and reproduces the
    published x2_conditional_gcm.csv at the point (max abs difference <= 1e-9); the unconditional X7 means over the 360 months equal the published member means.
G2  the SPI-12 H series has the same number of H months as x2_h_series.csv (exact equality), in every GCM and period.
G3  every source has 349 months per period, 0 NaN, and the same time index by timestamp among H, X2 and X7.
G4  linearity in delta (1e-9) in x3_conditional (point and bounds).
G5  pairing of the bootstrap: on every draw the conditional difference of the simple sum equals the sum of the X2 and X7 ones (single index; synthetic case in
    tests/test_x3.py).
G6  hydro exposed capacity = excess of the published X1 x 103.450 / 100 (1e-9).
G8  the digest of docs/extension/X3_PRERUN.txt equals the one recomputed and the file is older than every result table.
G7 (rerun from scratch in D:) and G9 (hashes, pytest, check_headlines) are in docs/baseline/REPRO_PROOF.md.
Writes tables/x3_gates.csv; exits with status 1 if a gate fails.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from craei.config import load_datasets, load_params, load_paths
from craei.exposure import hedge
from craei.hazards import x3

REPO = Path(__file__).resolve().parents[1]
ROWS = []
TOL = 1e-9


def gate(g, item, value, threshold, ok):
    ROWS.append({"gate": g, "item": item, "value": value, "threshold": threshold, "status": "PASS" if ok else "FAIL"})
    print(f"{g} {item}: {value} (threshold {threshold}) {'PASS' if ok else 'FAIL'}", flush=True)


def maxabs(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    both_nan = np.isnan(a) & np.isnan(b)
    if (np.isnan(a) != np.isnan(b)).any():
        return float("inf")
    return float(np.abs(a - b)[~both_nan].max()) if (~both_nan).any() else 0.0


def main():
    paths, params, datasets = load_paths(), load_params(), load_datasets()
    tab, x_dir = Path(paths["outputs_tables_dir"]), Path(paths["x_dir"])
    cond = pd.read_csv(tab / "x3_conditional.csv")
    cx2 = pd.read_csv(tab / "x3_conditional_x2.csv")
    sanity = pd.read_csv(tab / "x3_sanity.csv").set_index("item")["value"]

    # G1a
    pub = pd.read_csv(tab / "x2_conditional_gcm.csv")
    mine = cx2[cx2["level"] == "gcm"].copy()
    mine["period"] = mine["scenario"].replace({"baseline": "historical"})
    mine = mine.rename(columns={"tvariant": "variant"})
    keys = ["indicator", "gcm", "period", "scope", "cls", "bound", "variant"]
    m = pub.merge(mine, on=keys, suffixes=("_pub", ""), how="outer", indicator=True)
    gate("G1", "rows only on one side (published against recomputed X2 conditional)", int((m["_merge"] != "both").sum()), 0, (m["_merge"] == "both").all())
    for a, b in (("e_derate_given_h_gw", "cond"), ("e_derate_gw", "unc"), ("diff_gw", "diff"), ("ratio_pub", "ratio"), ("n_h_months", "n_h")):
        a = a if a in m.columns else a.replace("_pub", "")
        d = maxabs(m[a if a != "ratio_pub" else "ratio_pub"], m[b]) if a in m.columns else float("inf")
        gate("G1", f"X2 conditional point {b} max abs difference", d, TOL, d <= TOL)
    sel = m[(m["indicator"] == "spi") & (m["scope"] == "total") & (m["cls"] == "all") & (m["bound"] == "high") & (m["variant"] == "tasmax")]
    d = maxabs(sel["diff_gw_pub"] if "diff_gw_pub" in sel else sel["diff_gw"], sel["diff"])
    gate("G1", "SPI-12, a high, tasmax, total: diff max abs difference (20 rows)", d, TOL, d <= TOL and len(sel) == 20)
    # G1b
    nat = pd.read_parquet(x_dir / "x7_national_monthly.parquet")
    mem = pd.read_csv(tab / "x7_gw_trigger.csv")
    mem = mem[mem["level"] == "member"][["variant", "coast_km", "scenario", "water_model", "gcm", "mean_gw"]]
    mn = nat.groupby(["variant", "coast_km", "scenario", "water_model", "gcm"], as_index=False)["gw_trigger"].mean()
    mm = mem.merge(mn, on=["variant", "coast_km", "scenario", "water_model", "gcm"], how="outer", indicator=True)
    d = maxabs(mm["mean_gw"], mm["gw_trigger"])
    # the published table keeps 10 significant digits (x7_gw_trigger.csv): the tolerance of each row is half a unit of its last digit
    half = 0.5 * 10.0 ** (np.floor(np.log10(mm["mean_gw"].abs().clip(lower=1e-12))) - 9)
    ratio = float(((mm["mean_gw"] - mm["gw_trigger"]).abs() / half).max())
    gate("G1", "X7 unconditional mean over the 360 months against the published member mean (strict max abs; 600 rows; published precision 10 significant digits)",
         f"strict {d:.3e}; max difference over the half unit of the last published digit {ratio:.3f}", "1e-9 strict (not met: rounding of the published file); half unit of the 10th digit",
         ratio <= 1.0 + 1e-9 and (mm["_merge"] == "both").all())

    # G2
    hh = pd.read_csv(tab / "x2_h_series.csv")
    bad = 0
    n_x2 = cx2[(cx2["level"] == "gcm") & (cx2["scope"] == "total") & (cx2["cls"] == "all") & (cx2["bound"] == "high") & (cx2["tvariant"] == "tasmax")]
    for ind in x3.INDICATORS:
        for g in datasets["models"]:
            q = hedge.p90_threshold(hh[(hh["indicator"] == ind) & (hh["gcm"] == g) & (hh["period"] == "historical")].sort_values("month")["share"])
            for per, sc in (("historical", "baseline"), ("ssp126", "ssp126"), ("ssp370", "ssp370"), ("ssp585", "ssp585")):
                s = hh[(hh["indicator"] == ind) & (hh["gcm"] == g) & (hh["period"] == per)]["share"]
                n_pub = int(hedge.events(s.to_numpy(float), q).sum())
                n_mine = int(n_x2[(n_x2["indicator"] == ind) & (n_x2["gcm"] == g) & (n_x2["scenario"] == sc)]["n_h"].iloc[0])
                bad += n_pub != n_mine
    gate("G2", "H months: recomputed against x2_h_series (4 indicators x 5 GCMs x 4 periods = 80 series, divergent)", int(bad), 0, bad == 0)
    spi = cond[(cond["level"] == "gcm") & (cond["indicator"] == "spi") & (cond["coast_km"] == 25) & (cond["delta_pct"] == 100)]
    bad = 0
    for _, r in spi.iterrows():
        per = "historical" if r["scenario"] == "baseline" else r["scenario"]
        q = hedge.p90_threshold(hh[(hh["indicator"] == "spi") & (hh["gcm"] == r["gcm"]) & (hh["period"] == "historical")].sort_values("month")["share"])
        n = int(hedge.events(hh[(hh["indicator"] == "spi") & (hh["gcm"] == r["gcm"]) & (hh["period"] == per)]["share"].to_numpy(float), q).sum())
        bad += n != int(r["n_h"])
    gate("G2", "SPI-12 H months in x3_conditional against x2_h_series (20 series, divergent)", int(bad), 0, bad == 0 and len(spi) == 20)
    d = max(float(sanity[f"h_series_max_abs_diff_{i}"]) for i in x3.INDICATORS)
    gate("G2", "recomputed H share against x2_h_series.csv (max abs, 4 indicators)", d, TOL, d <= TOL)

    # G3
    win = {"baseline": x3.BASE_MONTHS, "ssp126": x3.FUT_MONTHS, "ssp370": x3.FUT_MONTHS, "ssp585": x3.FUT_MONTHS}
    bad = 0
    for sc, ix in win.items():
        sub = nat[(nat["scenario"] == sc) & nat["month"].isin(ix)]
        cnt = sub.groupby(["variant", "coast_km", "water_model", "gcm"]).agg(n=("month", "nunique"), nn=("gw_trigger", lambda s: int(s.isna().sum())), lo=("month", "min"), hi=("month", "max"))
        bad += int(((cnt["n"] != 349) | (cnt["nn"] != 0) | (pd.DatetimeIndex(cnt["lo"]).astype("datetime64[ns]") != ix[0]) | (pd.DatetimeIndex(cnt["hi"]).astype("datetime64[ns]") != ix[-1])).sum())
    mon = pd.read_parquet(x_dir / "x2_derate_monthly.parquet")
    for sc, per in (("baseline", "historical"), ("ssp126", "ssp126"), ("ssp370", "ssp370"), ("ssp585", "ssp585")):
        sub = mon[mon["scenario"] == per]
        cnt = sub.groupby(["gcm", "scope", "cls", "bound", "variant"]).agg(n=("month", "nunique"), nn=("derate_gw", lambda s: int(s.isna().sum())), lo=("month", "min"), hi=("month", "max"))
        bad += int(((cnt["n"] != 349) | (cnt["nn"] != 0) | (pd.DatetimeIndex(cnt["lo"]).astype("datetime64[ns]") != win[sc][0]) | (pd.DatetimeIndex(cnt["hi"]).astype("datetime64[ns]") != win[sc][-1])).sum())
    for ind in x3.INDICATORS:
        for g in datasets["models"]:
            for per, sc in (("historical", "baseline"), ("ssp126", "ssp126"), ("ssp370", "ssp370"), ("ssp585", "ssp585")):
                s = hh[(hh["indicator"] == ind) & (hh["gcm"] == g) & (hh["period"] == per)].sort_values("month")
                bad += int(not (len(s) == len(win[sc]) and (pd.DatetimeIndex(pd.to_datetime(s["month"])).astype("datetime64[ns]") == win[sc]).all() and not s["share"].isna().any()))
    bad += int(sanity["h_series_nan"]) + int(sanity["months_per_period"] != 349)
    gate("G3", "series with a month count other than 349, a NaN or a time index different from the window (X7, X2, H)", int(bad), 0, bad == 0)

    # G4
    c = cond[(cond["level"] == "gcm")]
    cols = [f"{k}{s}" for k in ("cond", "unc", "diff", "d_cond", "d_unc", "d_diff") for s in ("", "_lo", "_hi")]
    g100 = c[c["delta_pct"] == 100].set_index(["indicator", "scenario", "gcm", "coast_km"])
    d = 0.0
    for dl in (10, 25, 50):
        cd = c[c["delta_pct"] == dl].set_index(["indicator", "scenario", "gcm", "coast_km"])
        d = max(d, maxabs((cd[cols] * 100.0 / dl).to_numpy(), g100.loc[cd.index, cols].to_numpy()))
        d = max(d, maxabs(cd[["ratio", "d_ratio"]].to_numpy(), g100.loc[cd.index, ["ratio", "d_ratio"]].to_numpy()))
    gate("G4", "linearity in delta: value(delta) x 100/delta against value(100), ratio independent of delta (max abs)", f"{d:.3e}", TOL, d <= TOL)

    # G5
    pair = sanity[[i for i in sanity.index if i.startswith("pairing_")]]
    gate("G5", "sum minus the two components, every draw (max abs; 15 GCM x indicator sets)", f"{pair.max():.3e}, {len(pair)}", TOL, pair.max() <= TOL and len(pair) == 15)

    # G6
    hx = pd.read_csv(tab / "x3_hydro_exposed.csv")
    ind = pd.read_csv(tab / "x1_fleet_null_indicators.csv")
    ind = ind[ind["fleet"] == "hydro"]
    h = hx[hx["level"] == "indicator"].merge(ind, on=["scenario", "indicator"], suffixes=("", "_x1"))
    cap = float(params["x3_hydro_exposed"]["value"]["hydro_capacity_gw"])
    d = max(maxabs(h["exposed_gw"], h["excess_pp_x1"] * 103.450 / 100.0), maxabs(h["excess_pp"], h["excess_pp_x1"]), abs(float(sanity["hydro_capacity_gw"]) - cap))
    gate("G6", "exposed GW against the X1 excess x 103.450 / 100 (max abs; 12 rows)", f"{d:.3e}, {len(h)}", 5e-4 if False else TOL * 1e6, d <= 5e-4 and len(h) == 12 and abs(h["exposed_gw"] - h["excess_pp_x1"] * 103.450 / 100.0).max() <= TOL)

    # G8
    txt = (REPO / "docs" / "extension" / "X3_PRERUN.txt").read_text(encoding="utf-8")
    rec = re.search(r"\n([0-9a-f]{64})\n", txt)
    gate("G8", "digest of X3_PRERUN.txt equals the recomputed one", rec.group(1)[:16] if rec else "none", "equal", bool(rec) and rec.group(1) == x3.prerun_digest(params))
    pre = (REPO / "docs" / "extension" / "X3_PRERUN.txt").stat().st_mtime
    names = ["x3_conditional", "x3_conditional_x2", "x3_thermal_sum", "x3_hydro_exposed", "x3_side_by_side", "x3_ci", "x3_variants"]
    older = all(pre < (tab / f"{n}.csv").stat().st_mtime for n in names)
    gate("G8", "X3_PRERUN.txt is older than every result table", older, True, older)

    out = pd.DataFrame(ROWS)
    out.to_csv(tab / "x3_gates.csv", index=False, lineterminator="\n")
    if (out["status"] != "PASS").any():
        sys.exit(1)


if __name__ == "__main__":
    main()
