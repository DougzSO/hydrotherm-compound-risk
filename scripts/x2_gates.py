"""X2 gates G1-G4, evaluated after x2_excess.py, x2_derate.py and x2_conditional.py (fixed before the run; D182, X_PROTOCOL).

G1  loss function: T = 15 gives 0, T = 25 with a = 1 %/C gives 10%, T below 15 gives 0, cap of 100% (tests/test_x2.py).
G2  the capacity summed over classes and over scopes is 47.893 GW (39.635 water-dependent + 8.258 air-only) in every output.
G3  the cap never acts (a_high x the largest daily max(0, T - 15) over all cells and days is below 1, tasmax and Tmean) and,
    with the cap inactive, derating at a_high over derating at a_low equals a_high / a_low per class, tolerance 1e-9.
G4  the H series of the main indicator (SPI-12) reproduces the E1 series exactly on the months both cover (also SPEI-HS).
G5 (rerun from scratch in D:, 0 divergent files) and G6 (pytest, check_headlines) are outside this script (REPRO_PROOF).
Writes tables/x2_gates.csv; exits with status 1 if any gate fails.
"""

import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

from craei.config import load_params, load_paths

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x2_common as common  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
EXPECT_WATER, EXPECT_AIR, EXPECT_TOTAL = 39.635, 8.258, 47.893
CAP_TOL = 5e-4  # the expected values are quoted to 3 decimals
RATIO_TOL = 1e-9
ROWS = []


def gate(g, item, value, threshold, ok):
    ROWS.append({"gate": g, "item": item, "value": value, "threshold": threshold, "status": "PASS" if ok else "FAIL"})
    print(f"{g} {item}: {value} (threshold {threshold}) {'PASS' if ok else 'FAIL'}", flush=True)


def main():
    paths, params = load_paths(), load_params()
    x_dir, tab = Path(paths["x_dir"]), Path(paths["outputs_tables_dir"])
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/test_x2.py"], cwd=REPO, capture_output=True, text=True)
    m = re.search(r"(\d+) passed", r.stdout)
    gate("G1", "loss function tests (15 C -> 0; 25 C, a = 1 -> 10%; below 15 C -> 0; cap 100%)",
         f"{m.group(1) if m else 0} passed", "all pass", r.returncode == 0)

    cap = pd.read_csv(tab / "x2_capacity.csv")
    for scope, exp in (("water", EXPECT_WATER), ("air", EXPECT_AIR), ("total", EXPECT_TOTAL)):
        tot = cap[(cap["scope"] == scope) & (cap["cls"] == "all")]["capacity_gw"].iloc[0]
        by_cls = cap[(cap["scope"] == scope) & cap["cls"].isin(common.CLASS_ORDER)]["capacity_gw"].sum()
        gate("G2", f"capacity {scope}: all classes and sum of the 4 classes", f"{tot:.4f} / {by_cls:.4f} GW", f"{exp} +- {CAP_TOL}",
             abs(tot - exp) < CAP_TOL and abs(by_cls - exp) < CAP_TOL)
    key = ["scope", "cls"]
    for name, df in (("x2_derate_mean.csv", pd.read_csv(tab / "x2_derate_mean.csv")),
                     ("x2_incremental.csv", pd.read_csv(tab / "x2_incremental.csv")),
                     ("x2_derate_monthly.parquet", pd.read_parquet(x_dir / "x2_derate_monthly.parquet", columns=[*key, "capacity_gw"]))):
        d = df.groupby(key)["capacity_gw"].agg(["min", "max"]).reset_index().merge(cap, on=key)
        ok = bool(((d["min"] - d["capacity_gw"]).abs().max() < 1e-9) and ((d["max"] - d["capacity_gw"]).abs().max() < 1e-9))
        t = d[(d["scope"] == "total") & (d["cls"] == "all")]["max"].iloc[0]
        gate("G2", f"capacity column of {name} equals x2_capacity.csv for every scope x class", f"total {t:.4f} GW", "equal to 1e-9", ok)

    mx = pd.read_parquet(x_dir / "x2_excess_max_daily.parquet")
    a_high = max(v for k in ("x2_a_gas_pct_per_c", "x2_a_steam_pct_per_c", "x2_a_union_pct_per_c", "x2_a_engine_pct_per_c")
                 for v in params[k]["value"])
    for var in ("tasmax", "tmean"):
        top = float(mx[f"max_daily_excess_{var}_c"].max())
        gate("G3", f"cap inactive ({var}): a_high x max daily excess over all cells, days, GCMs and scenarios",
             f"{a_high / 100 * top:.4f} (excess {top:.2f} C)", "< 1", a_high / 100 * top < 1.0)
    ap = common.class_params(params)
    mon = pd.read_parquet(x_dir / "x2_derate_monthly.parquet")
    one = mon[mon["cls"].isin(common.CLASS_ORDER)]
    wide = one.pivot_table(index=["gcm", "scenario", "month", "scope", "cls", "variant"], columns="bound", values="derate_gw").reset_index()
    for c in common.CLASS_ORDER:
        w = wide[wide["cls"] == c]
        lo, hi = ap[c]
        if lo == 0:
            gate("G3", f"{c}: a_low = 0, derating at the low bound is identically 0", f"max {w['low'].abs().max():.3e} GW", "= 0", bool(w["low"].abs().max() == 0))
            continue
        dev = float(((w["high"] / w["low"]) / (hi / lo) - 1).abs().max())
        gate("G3", f"{c}: derating(a_high) / derating(a_low) against a_high / a_low = {hi / lo:.6f}", f"max rel. deviation {dev:.2e} over {len(w)} rows", f"<= {RATIO_TOL}", dev <= RATIO_TOL)

    mine = pd.read_csv(tab / "x2_h_series.csv")
    e1 = pd.read_csv(tab / "e1_hedge_series.csv")
    e1 = e1[e1["series"] == "H"].rename(columns={"model": "gcm", "value": "e1"})
    e1["period"] = e1["period"].replace({"baseline": "historical"})
    for ind, ch in (("spi", "spi"), ("spei_hs", "spei")):
        a = mine[mine["indicator"] == ind].merge(e1[e1["channel"] == ch][["gcm", "period", "month", "e1"]], on=["gcm", "period", "month"], how="inner")
        n_mine = int((mine["indicator"] == ind).sum())
        dev = float((a["share"] - a["e1"]).abs().max())
        gate("G4", f"H series {ind} equals the E1 series ({ch}) on the shared months", f"{len(a)} of {n_mine} months, max |diff| {dev:.1e}",
             "= 0 (shared months: 349 baseline + 348 per SSP, x 5 GCMs)", dev == 0.0 and len(a) == 5 * (349 + 3 * 348))
    pd.DataFrame(ROWS).to_csv(tab / "x2_gates.csv", index=False, lineterminator="\n")
    bad = [r for r in ROWS if r["status"] != "PASS"]
    print(f"{len(ROWS) - len(bad)}/{len(ROWS)} gate rows PASS")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
