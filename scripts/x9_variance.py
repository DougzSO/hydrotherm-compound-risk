"""X9 S3: partition of the variance among the factors of a balanced design (D198, docs/extension/X9_PRERUN.txt; HAWKINS2009).

(i) Excess of the hydro exposure of the X1 (pp, hydro fleet): GCM (5) x SSP (3) x indicator (4: SPI-12, SPEI-HS, SPEI-PM, SRI-12; the SRI of each GCM
is the median of the 4 water models, as in the X1), from w4_fleet_null_cells.csv and x1_fleet_null_cells.csv.
(ii) Increment of GW under the trigger of the X7 (future minus baseline mean, primary, 25 km): GCM (5) x SSP (3) x water model (4), from
x7_gw_trigger.csv (members). One value per cell: main effects, the three two-way interactions and the three-way interaction (the residual) as
shares of the total sum of squares. Writes x9_variance_x1, x9_variance_x7 and x9_variance_sanity (G4).
"""

import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from craei.config import load_datasets, load_params, load_paths
from craei.hazards import x9

REPO = Path(__file__).resolve().parents[1]
IND = {"spi": "SPI-12", "spei": "SPEI-HS", "spei_pm": "SPEI-PM", "sri": "SRI-12"}


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def check_prerun(params):
    txt = (REPO / "docs" / "extension" / "X9_PRERUN.txt").read_text(encoding="utf-8")
    rec = re.search(r"\n([0-9a-f]{64})\n", txt)
    if rec is None or rec.group(1) != x9.prerun_digest(params):
        raise SystemExit("X9_PRERUN.txt digest differs from the x9_* settings in params.yaml: stop (G6)")
    log(f"G6 digest {rec.group(1)[:16]}... equals the recomputed one")


def table(y, names, levels, quantity, source, seed_note=""):
    part = x9.variance_partition(y, names)
    a, b, c = y.shape
    df = {names[0]: a - 1, names[1]: b - 1, names[2]: c - 1, f"{names[0]}:{names[1]}": (a - 1) * (b - 1), f"{names[0]}:{names[2]}": (a - 1) * (c - 1),
          f"{names[1]}:{names[2]}": (b - 1) * (c - 1), f"{names[0]}:{names[1]}:{names[2]}": (a - 1) * (b - 1) * (c - 1)}
    rows = [{"term": t, "df": d, "ss": part[f"ss_{t}"], "share": part[f"share_{t}"], "levels": levels.get(t, "")} for t, d in df.items()]
    out = pd.DataFrame(rows)
    out["ss_total"], out["n_cells"], out["mean"] = part["ss_total"], int(y.size), float(y.mean())
    out["quantity"], out["source"] = quantity, source
    return out, part


def main():
    paths, params, datasets = load_paths(), load_params(), load_datasets()
    check_prerun(params)
    tab = Path(paths["outputs_tables_dir"])
    cfg = params["x9_variance"]["value"]
    gcms = datasets["models"]
    ssp = ["ssp126", "ssp370", "ssp585"]
    san = []

    # (i) X1
    w4 = pd.read_csv(tab / "w4_fleet_null_cells.csv")
    x1 = pd.read_csv(tab / "x1_fleet_null_cells.csv")
    d = pd.concat([w4[w4["hazard"].isin(["spi", "spei"])], x1[x1["hazard"].isin(["spei_pm", "sri"])]], ignore_index=True)
    d = d[(d["fleet"] == "hydro") & (d["variant"] == "own") & (d["block"] == 12) & (d["scope"] == "cell") & (d["gcm_set"] == "all5")]
    inds = cfg["x1"]["indicators"]
    names_i = [IND[h] for h in ["spi", "spei", "spei_pm", "sri"]]
    if sorted(names_i) != sorted(inds):
        raise SystemExit("indicators of params.yaml differ from the X1 tables")
    y = np.full((5, 3, 4), np.nan)
    for gi, g in enumerate(gcms):
        for si, s in enumerate(ssp):
            for ii, h in enumerate(["spi", "spei", "spei_pm", "sri"]):
                r = d[(d["gcm"] == g) & (d["scenario"] == s) & (d["hazard"] == h)]
                if len(r) != 1:
                    raise SystemExit(f"X1 cell {g}/{s}/{h}: {len(r)} rows, expected 1")
                y[gi, si, ii] = float(r["excess_pp"].iloc[0])
    t1, p1 = table(y, ("GCM", "SSP", "indicator"), {"GCM": ",".join(gcms), "SSP": ",".join(ssp), "indicator": ",".join(names_i)},
                   cfg["x1"]["quantity"], "w4_fleet_null_cells.csv, x1_fleet_null_cells.csv")
    t1.to_csv(tab / "x9_variance_x1.csv", index=False, lineterminator="\n", float_format="%.10g")
    san.append({"item": "g4_x1_cells", "value": int(y.size), "detail": "60 expected; balanced: 5 GCM x 3 SSP x 4 indicators, no NaN"})
    san.append({"item": "g4_x1_share_sum_minus_1", "value": abs(sum(p1[k] for k in p1 if k.startswith("share_")) - 1.0), "detail": "sum of the shares"})
    san.append({"item": "g4_x1_ss_sum_minus_total", "value": abs(sum(p1[k] for k in p1 if k.startswith("ss_") and k != "ss_total") - p1["ss_total"]) / p1["ss_total"],
                "detail": "relative difference between the sum of the sums of squares and the total"})

    # (ii) X7
    g7 = pd.read_csv(tab / "x7_gw_trigger.csv")
    g7 = g7[(g7["variant"] == 0) & (g7["coast_km"] == 25) & (g7["level"] == "member")]
    wms = sorted(g7["water_model"].unique())
    y7 = np.full((5, 3, len(wms)), np.nan)
    for gi, g in enumerate(gcms):
        for si, s in enumerate(ssp):
            for wi, wm in enumerate(wms):
                a = g7[(g7["gcm"] == g) & (g7["water_model"] == wm)].set_index("scenario")["mean_gw"]
                y7[gi, si, wi] = float(a[s] - a["baseline"])
    t7, p7 = table(y7, ("GCM", "SSP", "water_model"), {"GCM": ",".join(gcms), "SSP": ",".join(ssp), "water_model": ",".join(wms)},
                   cfg["x7"]["quantity"], "x7_gw_trigger.csv (members, variant 0, 25 km)")
    t7.to_csv(tab / "x9_variance_x7.csv", index=False, lineterminator="\n", float_format="%.10g")
    san.append({"item": "g4_x7_cells", "value": int(y7.size), "detail": "60 expected; balanced: 5 GCM x 3 SSP x 4 water models, no NaN"})
    san.append({"item": "g4_x7_share_sum_minus_1", "value": abs(sum(p7[k] for k in p7 if k.startswith("share_")) - 1.0), "detail": "sum of the shares"})
    san.append({"item": "g4_x7_ss_sum_minus_total", "value": abs(sum(p7[k] for k in p7 if k.startswith("ss_") and k != "ss_total") - p7["ss_total"]) / p7["ss_total"],
                "detail": "relative difference between the sum of the sums of squares and the total"})
    pd.DataFrame(san).to_csv(tab / "x9_variance_sanity.csv", index=False, lineterminator="\n", float_format="%.12g")
    log("x9_variance_x1 and x9_variance_x7 written")


if __name__ == "__main__":
    main()
