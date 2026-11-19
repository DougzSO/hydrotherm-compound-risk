"""X9 gates, evaluated after x9_season.py, x9_fleet_validation.py and x9_variance.py (fixed before the run in the command; D198).

G1  the ANEEL tables of the B4 are reproduced with the same values (counts exactly, MW to 1e-6) before the EPE and the ONS are added; the numbers
    of the EPE are found in the text of their PDF pages.
G2  the calendar-month means weighted by the number of months of each calendar month reproduce the published annual means of the X7 (members,
    x7_gw_trigger.csv) and of the X2 (x2_derate_mean.csv); the CSVs keep 10 significant digits, so the tolerance is half a unit of the last published
    digit (D194 M1) and the largest difference in units of 1e-9 is reported.
G3  the joint events of the calendar months add up exactly to the total count of the E1 (P_HT x months of e1_hedge_metrics.csv, variant A, block 12).
G4  partition: 60 values per quantity, the shares add up to 1 and the sums of squares close on the total (1e-9).
G6  the digest of docs/extension/X9_PRERUN.txt equals the one recomputed from params.yaml and the file is older than every result table.
G5 (rerun from scratch in D:, 0 divergent files) and the hashes of the phases, pytest and check_headlines are in docs/baseline/REPRO_PROOF.md.
Writes tables/x9_gates.csv; exits with status 1 if a gate fails.
"""

import re
import sys
from pathlib import Path

import pandas as pd

from craei.config import load_params, load_paths
from craei.hazards import x9

REPO = Path(__file__).resolve().parents[1]
ROWS = []
TABLES = ["x9_season_profiles", "x9_season_events", "x9_season_conditional", "x9_fleet_validation", "x9_variance_x1", "x9_variance_x7"]


def gate(g, item, value, threshold, ok):
    ROWS.append({"gate": g, "item": item, "value": value, "threshold": threshold, "status": "PASS" if ok else "FAIL"})
    print(f"{g} {item}: {value} (threshold {threshold}) {'PASS' if ok else 'FAIL'}", flush=True)


def main():
    paths, params = load_paths(), load_params()
    tab = Path(paths["outputs_tables_dir"])
    vs, ss, vr = (pd.read_csv(tab / f) for f in ("x9_validation_sanity.csv", "x9_season_sanity.csv", "x9_variance_sanity.csv"))

    # G1
    g1 = vs[vs["item"].str.startswith("g1_")]
    for _, r in g1.iterrows():
        gate("G1", f"{r['item']} ({r['detail'][:90]})", float(r["value"]), 0, float(r["value"]) == 0)
    epe = vs[vs["item"].str.startswith("epe_numbers_in_pdf")]
    gate("G1", "EPE numbers of params.yaml missing in the PDF text (2 sources)", int(epe["value"].sum()), 0, int(epe["value"].sum()) == 0 and len(epe) == 2)

    # G2
    x7 = pd.read_csv(tab / "x7_gw_trigger.csv")
    x7 = x7[(x7["variant"] == 0) & (x7["coast_km"] == 25) & (x7["level"] == "member")].set_index(["water_model", "gcm", "scenario"])["mean_gw"]
    worst, worst_u, n7 = 0.0, 0.0, 0
    for _, r in ss[ss["item"].str.startswith("g2_x7_member|")].iterrows():
        _, wm, g, per = r["item"].split("|")
        pub = float(x7[(wm, g, per)])
        d = abs(float(r["value"]) - pub)
        worst, worst_u, n7 = max(worst, d), max(worst_u, d / x9.half_unit_tolerance(pub)), n7 + 1
    gate("G2", f"X7 members: weighted calendar means against the published annual means ({n7} members x periods; max abs, GW; ratio to half a unit of the 10th digit)",
         f"{worst:.3e}; {worst_u:.3f}", "ratio <= 1", worst_u <= 1.0 and n7 == 80)
    x2 = pd.read_csv(tab / "x2_derate_mean.csv")
    x2 = x2[(x2["scope"] == "total") & (x2["cls"] == "all") & (x2["bound"] == "high") & (x2["variant"] == "tasmax")].set_index(["gcm", "scenario"])["derate_gw"]
    per_x2 = {"baseline": "historical"}
    worst, worst_u, n2 = 0.0, 0.0, 0
    for _, r in ss[ss["item"].str.startswith("g2_x2|")].iterrows():
        _, g, per = r["item"].split("|")
        pub = float(x2[(g, per_x2.get(per, per))])
        d = abs(float(r["value"]) - pub)
        worst, worst_u, n2 = max(worst, d), max(worst_u, d / x9.half_unit_tolerance(pub)), n2 + 1
    gate("G2", f"X2: weighted calendar means against the published annual means ({n2} GCMs x periods; max abs, GW; ratio to half a unit of the 10th digit)",
         f"{worst:.3e}; {worst_u:.3f}", "ratio <= 1", worst_u <= 1.0 and n2 == 20)

    # G3
    e = ss[ss["item"].str.startswith("g3_events|")]
    d = float(e["value"].abs().max())
    gate("G3", f"joint events by calendar month minus the E1 total count ({len(e)} pair x GCM x period comparisons; max abs)", d, 1e-9, d <= 1e-9 and len(e) == 8 * 5 * 3 * 2)

    # G4
    for q in ("x1", "x7"):
        c = int(vr[vr["item"] == f"g4_{q}_cells"]["value"].iloc[0])
        s1 = float(vr[vr["item"] == f"g4_{q}_share_sum_minus_1"]["value"].iloc[0])
        s2 = float(vr[vr["item"] == f"g4_{q}_ss_sum_minus_total"]["value"].iloc[0])
        gate("G4", f"{q}: cells (balanced design), shares sum minus 1 and relative closure of the sums of squares", f"{c}; {s1:.2e}; {s2:.2e}", "60; 1e-9; 1e-9", c == 60 and s1 <= 1e-9 and s2 <= 1e-9)

    # G6
    txt = (REPO / "docs" / "extension" / "X9_PRERUN.txt").read_text(encoding="utf-8")
    rec = re.search(r"\n([0-9a-f]{64})\n", txt)
    gate("G6", "digest of X9_PRERUN.txt equals the recomputed one", rec.group(1)[:16] if rec else "none", "equal", bool(rec) and rec.group(1) == x9.prerun_digest(params))
    pre = (REPO / "docs" / "extension" / "X9_PRERUN.txt").stat().st_mtime
    older = all(pre < (tab / f"{n}.csv").stat().st_mtime for n in TABLES)
    gate("G6", "X9_PRERUN.txt is older than every result table", older, True, older)

    out = pd.DataFrame(ROWS)
    out.to_csv(tab / "x9_gates.csv", index=False, lineterminator="\n")
    if (out["status"] != "PASS").any():
        sys.exit(1)


if __name__ == "__main__":
    main()
