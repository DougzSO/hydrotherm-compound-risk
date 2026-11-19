"""X8 gates, evaluated after x8_sensitivities.py (fixed before the run in the command; D195, X_PROTOCOL).

G1  with q = 0.10, the strict comparison, the 3 x 3 snap and the 1985-2014 window, x7_trigger.py (parametrized) reproduces the published X7 tables and
    parquet with an identical sha256 (run into a scratch directory of tmp_dir); the primary recomputed by the X8 code reproduces the published monthly
    series (max abs difference 1e-9) and the published median increment of the CI table (read at the precision of the published file, D194 M1).
G2  the baseline months under the trigger of every cell-member-calendar-month equal the expected number of each sensitivity (S1 2 of 30, S2 6 of 30, S3 and
    S4 3 of 30, S5 2 of 15), except ties, zero P10 and cells without discharge, which are counted; any other exception fails.
G3  the decomposition of E[G_sum | H] of the X3 into the X7 term and the X2 term reproduces the published sum at 1e-9 (every GCM and period).
G8  the digest of docs/extension/X8_PRERUN.txt equals the one recomputed from params.yaml and the file is older than every result table.
G4 (rerun from scratch in D:, 0 divergent files) and G5 (hashes of the phases, pytest, check_headlines) are in docs/baseline/REPRO_PROOF.md.
Writes tables/x8_gates.csv; exits with status 1 if a gate fails.
"""

import hashlib
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

from craei.config import load_params, load_paths
from craei.hazards import x8

REPO = Path(__file__).resolve().parents[1]
ROWS = []
X7_TABLES = ["x7_gw_trigger.csv", "x7_derate.csv", "x7_ci.csv", "x7_soc_contrast.csv", "x7_p10_zero.csv", "x7_snap.csv"]
X8_TABLES = ["x8_gw_trigger", "x8_derate", "x8_ci", "x8_materiality", "x8_p10_zero", "x8_nosnap", "x8_x3_c1"]


def gate(g, item, value, threshold, ok):
    ROWS.append({"gate": g, "item": item, "value": value, "threshold": threshold, "status": "PASS" if ok else "FAIL"})
    print(f"{g} {item}: {value} (threshold {threshold}) {'PASS' if ok else 'FAIL'}", flush=True)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    paths, params = load_paths(), load_params()
    tab, x_dir, tmp = Path(paths["outputs_tables_dir"]), Path(paths["x_dir"]), Path(paths["tmp_dir"])
    san = pd.read_csv(tab / "x8_sanity.csv")

    # G1
    scratch = tmp / "x8_g1"
    if scratch.exists():
        for f in scratch.iterdir():
            f.unlink()
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "x7_trigger.py"), "--out-tables", str(scratch), "--out-x", str(scratch)], cwd=REPO, capture_output=True, text=True)
    pairs = [(scratch / n, tab / n) for n in X7_TABLES] + [(scratch / "x7_national_monthly.parquet", x_dir / "x7_national_monthly.parquet")]
    div = sum(sha(a) != sha(b) for a, b in pairs if a.exists() and b.exists()) + sum(not a.exists() for a, _ in pairs)
    gate("G1", "x7_trigger.py with the defaults against the published X7 outputs (7 files, divergent sha256)", int(div) if r.returncode == 0 else f"run failed: {r.stderr[-200:]}", 0, r.returncode == 0 and div == 0)
    s = san.set_index("item")["value"]
    d = float(s["primary_vs_published_monthly_series_max_abs"])
    gate("G1", "the primary recomputed by the X8 code against the published monthly series (max abs)", d, 1e-9, d <= 1e-9)
    d = float(s["primary_increment_pp_vs_published_ratio_to_half_unit"])
    gate("G1", "median increment of the primary against x7_ci.csv (max ratio to half a unit of the last published digit, 10 significant digits; D194 M1)", f"{d:.3f}", "1.0 (half unit)", d <= 1.0 + 1e-9)
    d = float(s["primary_c1_point_vs_x3_conditional_max_abs"])
    gate("G1", "the C1 of the primary under the X8 seeds has the point of x3_conditional (max abs, GW)", d, 1e-9, d <= 1e-9)

    # G2
    rows = san[san["item"].str.startswith("baseline_months_under_trigger_")]
    for _, rr in rows.iterrows():
        gate("G2", f"{rr['item']}: cell-member-calendar-months with another count ({rr['detail'][:150]})", int(rr["value"]), 0, int(rr["value"]) == 0)

    # G3
    ts = pd.read_csv(tab / "x3_thermal_sum.csv")
    ts = ts[(ts["level"] == "gcm") & (ts["indicator"] == "spi") & (ts["coast_km"] == 25) & (ts["delta_pct"] == 100)]
    x2 = pd.read_csv(tab / "x3_conditional_x2.csv")
    x2 = x2[(x2["level"] == "gcm") & (x2["indicator"] == "spi") & (x2["scope"] == "total") & (x2["cls"] == "all") & (x2["bound"] == "high") & (x2["tvariant"] == "tasmax")]
    x7 = pd.read_csv(tab / "x3_conditional.csv")
    x7 = x7[(x7["level"] == "gcm") & (x7["indicator"] == "spi") & (x7["coast_km"] == 25) & (x7["delta_pct"] == 100)]
    m = ts.merge(x2[["gcm", "scenario", "cond"]].rename(columns={"cond": "t2"}), on=["gcm", "scenario"]).merge(x7[["gcm", "scenario", "cond"]].rename(columns={"cond": "t7"}), on=["gcm", "scenario"], suffixes=("_s", ""))
    d = float((m["cond"] - (m["t2"] + m["t7"])).abs().max())
    gate("G3", "E[G_sum | H] minus (X2 term + X7 term), every GCM and period (max abs, GW; rows)", f"{d:.3e}, {len(m)}", 1e-9, d <= 1e-9 and len(m) == 20)

    # G8
    txt = (REPO / "docs" / "extension" / "X8_PRERUN.txt").read_text(encoding="utf-8")
    rec = re.search(r"\n([0-9a-f]{64})\n", txt)
    gate("G8", "digest of X8_PRERUN.txt equals the recomputed one", rec.group(1)[:16] if rec else "none", "equal", bool(rec) and rec.group(1) == x8.prerun_digest(params))
    pre = (REPO / "docs" / "extension" / "X8_PRERUN.txt").stat().st_mtime
    older = all(pre < (tab / f"{n}.csv").stat().st_mtime for n in X8_TABLES)
    gate("G8", "X8_PRERUN.txt is older than every result table", older, True, older)

    out = pd.DataFrame(ROWS)
    out.to_csv(tab / "x8_gates.csv", index=False, lineterminator="\n")
    if (out["status"] != "PASS").any():
        sys.exit(1)


if __name__ == "__main__":
    main()
