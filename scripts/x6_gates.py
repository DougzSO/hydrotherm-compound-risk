"""X6 construction gates, evaluated after x6_emulator.py (fixed before the run; D187, X_PROTOCOL).

G1  conversion of qtot to m3 s-1 and the sum by area: tests/test_x6.py (known synthetic values).
G2  each cell counts once per subsystem (independent recount from the map and the catchment weights) and the overlap
    between subsystems is reported and compared with the 486 cells of the audit (macro-region map).
G3  the ENA has 240 months per subsystem, 120 per half, 0 NaN, complete days.
G5  the sensitivity grid at the central values (r 0.70, |PBIAS| 15%, NSE 0.50) reproduces the primary verdict exactly.
G6  the digest of docs/extension/X6_PRERUN.txt equals the one recomputed from params.yaml, and the file is older than every x6 table.
G4 (deterministic fit, tolerance 1e-12), G7 (rerun from scratch in D:) and G8 (hashes, pytest, check_headlines) are in docs/baseline/REPRO_PROOF.md.
Writes tables/x6_construction_gates.csv; exits with status 1 if a gate fails.
"""

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from craei.config import load_params, load_paths
from craei.hazards import x6

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x6_emulator as emu  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
ROWS = []


def gate(g, item, value, threshold, ok):
    ROWS.append({"gate": g, "item": item, "value": value, "threshold": threshold, "status": "PASS" if ok else "FAIL"})
    print(f"{g} {item}: {value} (threshold {threshold}) {'PASS' if ok else 'FAIL'}", flush=True)


def main():
    paths, params = load_paths(), load_params()
    tab, raw, proc = Path(paths["outputs_tables_dir"]), Path(paths["raw_dir"]), Path(paths["processed_dir"])
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_x6.py"], cwd=REPO, capture_output=True, text=True)
    m = re.search(r"(\d+) passed", r.stdout)
    gate("G1", "tests/test_x6.py", m.group(0) if m else r.stdout[-80:], "all pass", r.returncode == 0)

    mp = pd.read_csv(tab / "x6_subsystem_map.csv")
    w = pd.read_parquet(proc / "catchment_weights.parquet")
    w = w[w["plant_uid"].isin(set(mp["plant_uid"]))]
    cells = pd.read_csv(tab / "x6_cells.csv")
    cellsets = {s: set() for s in x6.SUBSYSTEMS}
    sid = dict(zip(mp["plant_uid"], mp["id_subsistema"]))
    for p, a, b in zip(w["plant_uid"], w["cell_lat"], w["cell_lon"]):
        cellsets[sid[p]].add((a, b))
    prim = cells[cells["variant"] == 0].set_index("subsystem")
    same = all(len(cellsets[s]) == int(prim.loc[s, "n_cells"]) for s in x6.SUBSYSTEMS)
    allc = set().union(*cellsets.values())
    overlap = sum(1 for c in allc if sum(c in cellsets[s] for s in x6.SUBSYSTEMS) > 1)
    gate("G2", "each cell once per subsystem (recount of the table, primary map)", f"{[len(cellsets[s]) for s in x6.SUBSYSTEMS]}", "equals x6_cells", same)
    gate("G2", "overlap recount equals the table (primary)", overlap, int(prim.loc["ALL", "cells_in_more_than_one_subsystem"]), overlap == int(prim.loc["ALL", "cells_in_more_than_one_subsystem"]))
    mac = cells[(cells["variant"] == 3) & (cells["subsystem"] == "ALL")].iloc[0]
    gate("G2", "overlap, macro-region map, against the audit", f"{int(mac['cells_in_more_than_one_subsystem'])} of {int(mac['n_cells'])} cells",
         "audit 486 of 1654 (reported, not a pass condition)", True)
    gate("G2", "overlap, primary map (ONS), reported", f"{overlap} of {len(allc)} cells", "reported", True)

    ena = emu.ena_monthly(raw)
    yrs = np.asarray(emu.MONTHS.year)
    ok = all(len(v) == 240 and not np.isnan(v).any() and (yrs[:120] <= 2009).all() and (yrs[120:] >= 2010).all() for v in ena.values())
    gate("G3", "ENA months per subsystem (240 = 120 + 120), NaN", f"{[len(v) for v in ena.values()]}, NaN {int(sum(np.isnan(v).sum() for v in ena.values()))}", "120 per half, 0 NaN", ok)

    wst = emu.worst(pd.read_csv(tab / "x6_gates.csv").query("scope == 'direction'").assign(
        pass_direction=lambda d: d["pass_direction"].astype(bool)))
    grid = pd.read_csv(tab / "x6_grid.csv")
    thr = (float(params["x6_r_min"]["value"]), float(params["x6_pbias_max_pct"]["value"]), float(params["x6_nse_min"]["value"]))
    gp = grid[grid["is_gate_point"]].iloc[0]
    cnt = {s: int(wst[wst["subsystem"] == s]["passes"].sum()) for s in x6.SUBSYSTEMS}
    same5 = (int(gp["n_pass_of_16"]) == sum(cnt.values()) and all(int(gp[f"n_pass_{s}"]) == cnt[s] for s in x6.SUBSYSTEMS)
             and bool(gp["validated"]) == (cnt["SE"] >= int(params["x6_min_models_secoc"]["value"])) and (gp["r_min"], gp["pbias_max_pct"], gp["nse_min"]) == thr)
    gate("G5", "grid at the central values reproduces the primary verdict", f"{int(gp['n_pass_of_16'])} of 16 pass, SE {int(gp['n_pass_SE'])}, validated {bool(gp['validated'])}", f"primary {sum(cnt.values())} of 16", same5)

    txt = (REPO / "docs" / "extension" / "X6_PRERUN.txt").read_text(encoding="utf-8")
    rec = re.search(r"\n([0-9a-f]{64})\n", txt).group(1)
    t_pre = (REPO / "docs" / "extension" / "X6_PRERUN.txt").stat().st_mtime
    metric_tables = ["x6_gates.csv", "x6_params.csv", "x6_grid.csv", "x6_ci.csv", "x6_dist_check.csv", "x6_ena_summary.csv"]
    t_min = min((tab / n).stat().st_mtime for n in metric_tables)
    gate("G6", "digest in X6_PRERUN.txt equals params.yaml and predates the tables", rec[:16], "equal and older", rec == x6.prerun_digest(params) and t_pre < t_min)

    out = pd.DataFrame(ROWS)
    out.to_csv(tab / "x6_construction_gates.csv", index=False, lineterminator="\n")
    return 0 if (out["status"] == "PASS").all() else 1


if __name__ == "__main__":
    sys.exit(main())
