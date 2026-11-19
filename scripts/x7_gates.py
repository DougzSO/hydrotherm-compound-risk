"""X7 construction gates, evaluated after x7_coast.py and x7_trigger.py (fixed before the run; D189, X_PROTOCOL).

G1  strict trigger and P10 of zero: tests/test_x7.py (equal to the P10 does not fire, below fires, a zero P10 never fires).
G2  baseline fraction of each cell-member-calendar-month is exactly 3 of 30 (0.10), except ties and a zero P10, which are listed
    in x7_p10_zero.csv; any other exception fails.
G3  fleet: 39.635 GW water-dependent; the fleet that remains after the coastal exit is 24.089 (25 km), 25.889 (10 km) and 22.041 GW
    (50 km), as in the audit (plants within the coast bands 71, 38, 103).
G4  snap: one cell per plant and member, 0 plants without a valid cell, 160 plants (10.135 GW) with a different cell among the 20 members.
G5  linearity in delta (tolerance 1e-9) and delta = 100% equals the GW under the trigger.
G7  default soc_variant reads the 80 dis files of the isimip3b_water tree (one per water model, GCM and scenario) and reproduces the GW of
    the plants with a zero P10 of the audit; the consistent variant is read only with COMPLETE.json and the sha256 of its 15 files verified.
G8  the digest of docs/extension/X7_PRERUN.txt equals the one recomputed from params.yaml and the file is older than every result table.
G6 (rerun from scratch in D:, 0 divergent files) and G9 (hashes, pytest, check_headlines) are in docs/baseline/REPRO_PROOF.md.
Writes tables/x7_gates.csv; exits with status 1 if a gate fails.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from craei.config import load_datasets, load_params, load_paths
from craei.hazards import x7

REPO = Path(__file__).resolve().parents[1]
ROWS = []
EXPECT = {"total": 39.635, 25: 24.089, 10: 25.889, 50: 22.041}
PLANTS_COAST = {25: 71, 10: 38, 50: 103}
ZERO_GW = {"cwatm": 0.0, "h08": 1.803, "miroc-integ-land": 0.771, "watergap2-2e": 0.124}
TOL = 5e-4  # the audit values are quoted to 3 decimals


def gate(g, item, value, threshold, ok):
    ROWS.append({"gate": g, "item": item, "value": value, "threshold": threshold, "status": "PASS" if ok else "FAIL"})
    print(f"{g} {item}: {value} (threshold {threshold}) {'PASS' if ok else 'FAIL'}", flush=True)


def main():
    paths, params, datasets = load_paths(), load_params(), load_datasets()
    tab, raw = Path(paths["outputs_tables_dir"]), Path(paths["raw_dir"])
    root = Path(paths["isimip_sets_dir"])
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_x7.py"], cwd=REPO, capture_output=True, text=True)
    m = re.search(r"(\d+) passed", r.stdout)
    gate("G1", "tests/test_x7.py", m.group(0) if m else r.stdout[-80:], "all pass", r.returncode == 0)

    z = pd.read_csv(tab / "x7_p10_zero.csv")
    exc = z[z["kind"].str.startswith("exception_")]
    kinds = exc["kind"].value_counts().to_dict()
    n_cm = 20 * 313 * 12
    gate("G2", f"cell-member-calendar-months with other than 3 of 30 below the P10 (of {n_cm} in the primary), by kind",
         str({k: int(v) for k, v in kinds.items()}), "only exception_zero_p10 and exception_tie", set(kinds) <= {"exception_zero_p10", "exception_tie"})

    co = pd.read_csv(tab / "x7_coast.csv")
    gt = pd.read_csv(tab / "x7_gw_trigger.csv")
    fl = gt[gt["level"] == "summary"].groupby("coast_km")["fleet_gw"].first()
    gate("G3", "water-dependent fleet (GW)", round(float(co["capacity_gw"].sum()), 4), EXPECT["total"], abs(co["capacity_gw"].sum() - EXPECT["total"]) <= TOL)
    for km in (25, 10, 50):
        n = int((co["dist_km"] < km).sum())
        gate("G3", f"fleet after the coastal exit at {km} km (GW) and plants inside the band", f"{float(fl[km]):.4f} GW, {n} plants", f"{EXPECT[km]} GW, {PLANTS_COAST[km]} plants",
             abs(float(fl[km]) - EXPECT[km]) <= TOL and n == PLANTS_COAST[km])

    sn = pd.read_csv(tab / "x7_snap.csv")
    mem = sn[sn["kind"] == "member"]
    across = sn[(sn["kind"] == "across_members") & (sn["variant"] == 0)].iloc[0]
    gate("G4", "members with the snap (one cell per plant and member) and plants without a valid cell", f"{len(mem)} members, {int(mem['plants_without_valid_cell'].sum())}", "35 members, 0",
         len(mem) == 35 and int(mem["plants_without_valid_cell"].sum()) == 0 and (mem["plants"] == 620).all())
    gate("G4", "plants with a different snapped cell among the 20 members (count, GW)", f"{int(across['plants_snapped_cell_differs_from_own_cell'])}, {across['gw']:.4f}", "160, 10.135",
         int(across["plants_snapped_cell_differs_from_own_cell"]) == 160 and abs(across["gw"] - 10.135) <= TOL)

    d = pd.read_csv(tab / "x7_derate.csv")
    g = d.groupby(["variant", "coast_km", "scenario", "measure"])
    lin = max(float(((s["derate_gw_median"] / s["delta_pct"]) - (s["derate_gw_median"] / s["delta_pct"]).iloc[0]).abs().max()) for _, s in g)
    full = float((d[d["delta_pct"] == 100]["derate_gw_median"] - d[d["delta_pct"] == 100]["gw_median"]).abs().max())
    gate("G5", "linearity in delta (max deviation of derate / delta) and delta = 100% against the GW", f"{lin:.2e}, {full:.2e}", "1e-9", lin <= 1e-9 and full <= 1e-9)

    files = []
    for wm in ["cwatm", "h08", "miroc-integ-land", "watergap2-2e"]:
        for gcm in datasets["models"]:
            for sc in datasets["scenarios"]:
                files.append(x7.dis_path(raw, root, wm, gcm, sc, "default"))
    tree = sorted((raw / "climate" / "isimip3b_water").glob("*/*/*/dis/*.nc"))
    gate("G7", "default soc_variant reads the 80 dis files of the isimip3b_water tree", f"{len(files)} read, {len(tree)} in the tree", "80, equal sets", len(files) == 80 and sorted(files) == tree)
    zs = z[(z["kind"] == "summary") & (z["variant"] == 0)].set_index("water_model")["gw_whole_fleet_mean_over_gcms"]
    gate("G7", "GW of the plants with a zero P10 in some month, mean over GCMs, against the audit (cwatm, h08, miroc, watergap)", str([round(float(zs[k]), 3) for k in ZERO_GW]),
         str(list(ZERO_GW.values())), all(abs(float(zs[k]) - v) <= TOL for k, v in ZERO_GW.items()))
    comp = json.loads((root / "_sets" / x7.SET_NAME / "COMPLETE.json").read_text(encoding="utf-8"))["files"]
    ok = True
    cons = params["x7_soc_consistent_models"]["value"]
    n_ok = 0
    for wm in cons:
        for gcm in datasets["models"]:
            p = x7.consistent_historical_path(root, wm, gcm, "dis")
            rel = p.relative_to(root).as_posix()
            ok &= x7._sha256(p) == comp[rel]["sha256"]
            n_ok += 1
    gate("G7", "consistent variant: COMPLETE.json present, sha256 verified for the dis files of the 3 models", f"{n_ok} files", "15 files, 0 divergent", ok and n_ok == 15)

    txt = (REPO / "docs" / "extension" / "X7_PRERUN.txt").read_text(encoding="utf-8")
    rec = re.search(r"\n([0-9a-f]{64})\n", txt).group(1)
    t_pre = (REPO / "docs" / "extension" / "X7_PRERUN.txt").stat().st_mtime
    results = ["x7_gw_trigger.csv", "x7_derate.csv", "x7_ci.csv", "x7_soc_contrast.csv", "x7_p10_zero.csv", "x7_snap.csv"]
    t_min = min((tab / n).stat().st_mtime for n in results)
    gate("G8", "digest in X7_PRERUN.txt equals params.yaml and predates the result tables", rec[:16], "equal and older", rec == x7.prerun_digest(params) and t_pre < t_min)

    out = pd.DataFrame(ROWS)
    out.to_csv(tab / "x7_gates.csv", index=False, lineterminator="\n")
    return 0 if (out["status"] == "PASS").all() else 1


if __name__ == "__main__":
    sys.exit(main())
