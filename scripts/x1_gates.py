"""X1 gates G1-G5, evaluated after x1_pm.py and x1_sri.py (fixed before the run; D176, X_PROTOCOL).

G1  every Penman-Monteith equation against values computed independently (tests/test_hazards_pm.py) and the FAO-56
    Example 18 ETo (tests/test_hazards_pm_fao56_example18.py; D178 W1, O62).
G2  PM/HS ratio by month and region (1985-2014, 5 GCMs, z = 500) within 0.01 of the X1_AUDIT table, and the monthly PM and HS
    of x1_pm_hs_ratio.py (x_dir/x1_pm_hs_<gcm>.pkl, same phase) within 1e-4 relative.
G3  SPEI-PM-12 and SRI-12 standardized on the baseline per series: |mean| <= 0.05 and |sd - 1| <= 0.10 in at least 95% of the
    series; the Pearson III fallback share of SPEI-PM is recorded; no NaN index outside the accumulation start.
G4  the Brazil rows of spei.parquet (SPI-12 and SPEI-12) have the content digest of the reference frozen before the build
    (config/reference_digests.yaml, D200 E28: the file of a Brazil-only run cannot equal the 3-country file byte for byte).
G5  qtot conversion with the seconds of the month of each calendar (28 and 29 February, 365_day) and the period filter by integer
    year and month (tests/test_x1.py).
Writes tables/x1_gates.csv; exits with status 1 if any gate fails.
"""

import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from craei.config import load_datasets, load_paths
from craei.digest import spei_bra_digest

REPO = Path(__file__).resolve().parents[1]
REFERENCE_DIGESTS = REPO / "config" / "reference_digests.yaml"
RATIO_TOL, REL_TOL = 0.01, 1e-4
MEAN_TOL, SD_TOL, PCT_MIN = 0.05, 0.10, 95.0
REGIONS = ["Centro-Oeste", "Nordeste", "Norte", "Sudeste", "Sul", "Brasil"]
ROWS = []


def gate(g, item, value, threshold, ok):
    ROWS.append({"gate": g, "item": item, "value": value, "threshold": threshold, "status": "PASS" if ok else "FAIL"})
    print(f"{g} {item}: {value} (threshold {threshold}) {'PASS' if ok else 'FAIL'}", flush=True)


def run_pytest(files):
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", *files], cwd=REPO, capture_output=True, text=True)
    m = re.search(r"(\d+) passed", r.stdout)
    return r.returncode == 0, int(m.group(1)) if m else 0


def audit_ratio_table():
    text = (REPO / "docs/extension/X1_AUDIT.md").read_text(encoding="utf-8")
    sec = text.split("## 4.")[1].split("## 5.")[0]
    out = {}
    for line in sec.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 7 and (cells[0].isdigit() or cells[0] == "Ano"):
            out[cells[0]] = [float(c.replace(",", ".")) for c in cells[1:]]
    return out


def scratch_cells(proc):
    """Cell order of the scratch script (union of plant cells and catchment cells) with its region labels."""
    plants = pd.read_parquet(proc / "plants.parquet")
    pc = pd.read_parquet(proc / "plant_cell.parquet")
    cw = pd.read_parquet(proc / "catchment_weights.parquet")
    bra = plants[plants.country == "BRA"]
    c1 = pc[pc.plant_uid.isin(bra.plant_uid)][["cell_lat", "cell_lon"]].drop_duplicates()
    c2 = cw[cw.plant_uid.isin(bra.plant_uid)][["cell_lat", "cell_lon"]].drop_duplicates()
    return pd.concat([c1, c2]).drop_duplicates().reset_index(drop=True)


def g2(proc, x_dir, models):
    cells = scratch_cells(proc)
    files = sorted(x_dir.glob("x1_pm_hs_*.pkl"))
    if len(files) != len(models):
        raise SystemExit(f"G2: {len(files)} x1_pm_hs_*.pkl in {x_dir}, expected {len(models)} (written by x1_pm_hs_ratio.py before this gate)")
    scr = pd.concat([pd.read_pickle(f) for f in files])
    scr = scr[scr["z"] == 500]
    region = scr[["cell", "macro_region"]].drop_duplicates().set_index("cell")["macro_region"]
    frames = []
    for model in models:
        d = pd.read_parquet(x_dir / f"x1_wb_cell_pm_{model}.parquet", columns=[
            "cell_lat", "cell_lon", "scenario", "month", "PET_PM", "PET_HS"], filters=[("scenario", "=", "historical")])
        d = d[(d["month"] >= "1985-01-01") & (d["month"] <= "2014-12-31")]
        d["cal_month"] = d["month"].dt.month
        g = d.groupby(["cell_lat", "cell_lon", "cal_month"], as_index=False).agg(pm=("PET_PM", "sum"), hs=("PET_HS", "sum"))
        g["pm"], g["hs"] = g["pm"] / 30.0, g["hs"] / 30.0
        g["gcm"] = model
        frames.append(g.merge(cells.reset_index().rename(columns={"index": "cell"}), on=["cell_lat", "cell_lon"]))
    prod = pd.concat(frames).rename(columns={"cal_month": "month"})
    m = prod.merge(scr[["gcm", "month", "cell", "pm", "hs"]], on=["gcm", "month", "cell"], suffixes=("", "_scr"))
    gate("G2", "rows compared with the scratch output (5 GCMs x 12 months x cells)", len(m), len(scr), len(m) == len(scr))
    rel_pm = float((np.abs(m["pm"] - m["pm_scr"]) / m["pm_scr"]).max())
    rel_hs = float((np.abs(m["hs"] - m["hs_scr"]) / m["hs_scr"]).max())
    gate("G2", "max relative difference PM against scratch", f"{rel_pm:.2e}", f"<= {REL_TOL:.0e}", rel_pm <= REL_TOL)
    gate("G2", "max relative difference HS against scratch", f"{rel_hs:.2e}", f"<= {REL_TOL:.0e}", rel_hs <= REL_TOL)
    m["region"] = m["cell"].map(region)
    tab = audit_ratio_table()
    worst = 0.0
    for scope in REGIONS:
        sel = m if scope == "Brasil" else m[m["region"] == scope]
        by = sel.groupby(["gcm", "month"])[["pm", "hs"]].sum()
        ratio_m = (by["pm"] / by["hs"]).groupby("month").mean()
        ann = sel.groupby("gcm")[["pm", "hs"]].sum()
        ratio_a = float((ann["pm"] / ann["hs"]).mean())
        col = REGIONS.index(scope)
        for mo in range(1, 13):
            worst = max(worst, abs(round(float(ratio_m[mo]), 2) - tab[str(mo)][col]))
        worst = max(worst, abs(round(ratio_a, 2) - tab["Ano"][col]))
    gate("G2", "max |ratio - X1_AUDIT table| over 12 months + year x 6 scopes", f"{worst:.3f}", f"<= {RATIO_TOL}", worst <= RATIO_TOL + 1e-9)


def baseline_stats(df, col, keys):
    b = df[(df["month"] >= "1985-01-01") & (df["month"] <= "2014-12-31") & (df["period"] == "baseline")].dropna(subset=[col])
    return b.groupby(keys)[col].agg(["mean", "std", "size"]).reset_index()


def burn_in(df):
    y, mo = df["month"].dt.year, df["month"].dt.month
    return ((y == 1984) | (y == 2041)) & (mo <= 11)


def g3_block(label, df, col, keys, ids_scale):
    for scale, part in df.groupby("scale"):
        st = baseline_stats(part, col, keys)
        ok = (st["mean"].abs() <= MEAN_TOL) & ((st["std"] - 1).abs() <= SD_TOL)
        pct = 100.0 * ok.mean()
        gate("G3", f"{label} {scale}: series with |mean| <= {MEAN_TOL} and |sd - 1| <= {SD_TOL}",
             f"{pct:.2f}% of {len(st)}", f">= {PCT_MIN}%", pct >= PCT_MIN)
        nan_out = int(part[col].isna().sum() - part.loc[burn_in(part), col].isna().sum())
        gate("G3", f"{label} {scale}: NaN index outside the accumulation start", nan_out, "0", nan_out == 0)
        if "distribution" in part:
            b = part[part["period"] == "baseline"].dropna(subset=[col])
            fb = float((b["distribution"] == "pearson3").mean())
            sr = b.groupby(keys)["distribution"].agg(lambda s: (s == "pearson3").any()).mean()
            gate("G3", f"{label} {scale}: Pearson III fallback share (recorded, not gated)",
                 f"{100 * fb:.2f}% of baseline rows; {100 * sr:.2f}% of series with one", "record", True)


def main():
    paths, datasets = load_paths(), load_datasets()
    proc, x_dir, tab = Path(paths["processed_dir"]), Path(paths["x_dir"]), Path(paths["outputs_tables_dir"])
    models = datasets["models"]
    ok, n = run_pytest(["tests/test_hazards_pm.py"])
    gate("G1", "tests of es, delta, gamma by z, Rnl (Eq. 39), u2 (Eq. 47) and PM against independent values", f"{n} passed", "all pass", ok)
    ok18, n18 = run_pytest(["tests/test_hazards_pm_fao56_example18.py"])
    gate("G1", "FAO-56 Example 18 (Uccle, July) ETo within the tolerance of tests/test_hazards_pm_fao56_example18.py", f"{n18} passed", "all pass", ok18)
    g2(proc, x_dir, models)

    spei_pm = pd.read_parquet(x_dir / "x1_spei_pm.parquet")
    g3_block("SPEI-PM-12", spei_pm, "SPEI_PM_12", ["id", "model"], None)
    del spei_pm
    parts = [pd.read_parquet(f) for f in sorted(x_dir.glob("x1_sri_*.parquet"))]
    sri = pd.concat(parts, ignore_index=True)
    del parts
    gate("G3", "SRI-12 members present (GCM x water model)", sri.groupby(["model", "water_model"]).ngroups, "20", sri.groupby(["model", "water_model"]).ngroups == 20)
    g3_block("SRI-12", sri, "SRI_12", ["id", "model", "water_model"], None)
    del sri

    ref = yaml.safe_load(REFERENCE_DIGESTS.read_text(encoding="utf-8"))["spei_bra"]
    got = spei_bra_digest(proc / "spei.parquet", proc)
    gate("G4", "content digest of the Brazil rows of spei.parquet (SPI-12 and SPEI-12) against the reference frozen before the build",
         f"{got['digest'][:16]}... ({got['rows']} rows)", f"{ref['digest'][:16]}... ({ref['rows']} rows)", got["digest"] == ref["digest"] and got["rows"] == ref["rows"])

    ok, n = run_pytest(["tests/test_x1.py"])
    gate("G5", "month seconds (Feb 28/29, 365_day), qtot conversion and year/month filter tests", f"{n} passed", "all pass", ok)

    tab.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(ROWS).to_csv(tab / "x1_gates.csv", index=False)
    bad = [r for r in ROWS if r["status"] == "FAIL"]
    print(f"\n{len(ROWS) - len(bad)}/{len(ROWS)} gate rows PASS")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    t0 = time.time()
    main()
