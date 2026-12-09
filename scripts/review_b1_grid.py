"""Review block B1 (command 68, D223): D of the control pair over SPI window x drought threshold x event percentile.

Grid (config/params.yaml review_b1_grid): SPI-3, SPI-6, SPI-12 (same window for hydro and thermal) x threshold -1.0, -1.5,
-2.0 x event percentile P80, P90, P95. Control pair SPI x SPI, operating thermal fleet and operating hydro (Itaipu b), as in
E1 (scripts/e1_hedge.py). GCMs: baseline 1985-2014, SSP 2042-2070, variants A (baseline percentile of the same GCM) and B
(own percentile); W5E5 1986-2014, variant B. SPI-3 and SPI-6 are computed here from the monthly P tables with the production
functions; SPI-12 is recomputed too and must equal the stored one (gate), and the cell (SPI-12, -1.5, P90) must reproduce
e1_hedge_metrics.csv and e1_hedge_observed.csv (gate); a mismatch aborts the script.
Writes b1_grid.csv to outputs_review_dir.
"""

import gc
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_hedge as eh  # noqa: E402
import e1_populations as pops  # noqa: E402

from craei.config import load_datasets, load_params, load_paths  # noqa: E402
from craei.countries import iso as country_iso  # noqa: E402
from craei.exposure import hedge  # noqa: E402
from craei.review import robustness as rb  # noqa: E402
from craei.review.spi import spi_from_precip  # noqa: E402
from craei.review.tables import write_review_table  # noqa: E402

w5i = importlib.import_module("e1_w5e5_inputs")
w5 = w5i.w5
GATE_TOL = 1e-6


def _pivot_nan_ok(df, ids, months, col):
    """(len(ids), len(months)) matrix; a missing id or month raises, an undefined (NaN) index stays NaN (never a drought)."""
    m = df.pivot(index="id", columns="month", values=col).reindex(index=list(ids), columns=list(months))
    if m.isna().all(axis=1).any() or m.isna().all(axis=0).any():
        raise ValueError(f"series or months absent from the {col} matrix")
    return m.to_numpy(dtype=float)


def matrices(spi_h, spi_c, col, hy, cells, scen, months):
    hh = spi_h[spi_h["scenario"] == scen]
    cc = spi_c[spi_c["scenario"] == scen]
    return _pivot_nan_ok(hh, hy["plant_uid"], months, col), _pivot_nan_ok(cc, cells, months, col)


def grid_rows(dataset, period, k, hm, cm, base, hcap, tcap, row, grid, variants):
    """Rows for every (threshold, percentile, variant); `base` = {thr: (h_share, t_share)} of the baseline, or None."""
    out, shares = [], {}
    und_h, und_t = float(np.isnan(hm).mean()), float(np.isnan(cm[row]).mean())
    for thr in grid["thresholds"]:
        h = hedge.weighted_share(hm <= thr, hcap)
        t = hedge.weighted_share((cm <= thr)[row], tcap)
        shares[thr] = (h, t)
        for pct in grid["event_percentiles"]:
            q = pct / 100
            for variant in variants:
                bh, bt = (base[thr] if base is not None else (h, t)) if variant == "A" else (h, t)
                met = rb.grid_metrics(h, t, hedge.p90_threshold(bh, q), hedge.p90_threshold(bt, q))
                out.append({"dataset": dataset, "period": period, "variant": variant, "spi_scale": k, "threshold": thr,
                            "event_pct": pct, "undefined_share_H": und_h, "undefined_share_T": und_t, **met})
    return out, shares


def read_gcm_inputs(proc, m, hy_ids, cells):
    hyd = pd.read_parquet(proc / "water_balance_catchment.parquet", columns=["id", "model", "scenario", "period", "month", "P"],
                          filters=[("model", "==", m)])
    hyd = hyd[hyd["id"].isin(set(hy_ids))]
    cel = pd.read_parquet(proc / "water_balance_cell.parquet", columns=["cell_lat", "cell_lon", "model", "scenario", "period", "month", "P"],
                          filters=[("model", "==", m)])
    cel["id"] = cel["cell_lat"].astype(str) + "_" + cel["cell_lon"].astype(str)
    cel = cel[cel["id"].isin(set(cells))].drop(columns=["cell_lat", "cell_lon"])
    return hyd, cel


def w5e5_inputs(paths, proc, hy_ids, cells_df):
    wb = pd.read_parquet(proc / "water_balance_catchment_w5e5.parquet")
    wb = wb[wb["id"].isin(set(hy_ids))][["id", "model", "scenario", "period", "month", "P"]]
    wb = w5i.label_period(wb.drop(columns="period"))
    ds = load_datasets()
    bbox = ds["bboxes"][country_iso()]
    pr = w5.load_cell_series_multi(w5.find_files(Path(paths["raw_dir"]), "pr", bbox), cells_df, "pr_mm",
                                   int(ds["w5e5"]["years"]["start"]), int(ds["w5e5"]["years"]["end"]))
    pr["P"] = pr["pr_mm"] * w5i.PR_TO_MM
    pr["month"] = pr["date"].values.astype("datetime64[M]")
    cel = pr.groupby(["cell_lat", "cell_lon", "month"], as_index=False)["P"].sum()
    cel["id"] = cel["cell_lat"].astype(str) + "_" + cel["cell_lon"].astype(str)
    cel["model"], cel["scenario"] = "w5e5", "w5e5"
    cel = w5i.label_period(cel)[["id", "model", "scenario", "period", "month", "P"]]
    return wb, cel


def main():
    paths = load_paths()
    proc = Path(paths["processed_dir"])
    prm = load_params()
    clip = float(prm["spei_clip_bound"]["value"])
    grid = prm["review_b1_grid"]["value"]
    p = pops.load_populations(proc)
    hy, th = p["hydro"], p["operating"]
    cells = list(th["cell_id"].drop_duplicates())
    cells_df = th[["cell_lat", "cell_lon"]].drop_duplicates().reset_index(drop=True)
    row = np.array([cells.index(c) for c in th["cell_id"]])
    hcap, tcap = hy["capacity_mw"].to_numpy(), th["capacity_mw"].to_numpy()
    models = sorted(pd.read_parquet(proc / "spei.parquet", columns=["model"], filters=[("scale", "==", "catchment")])["model"].unique())
    rows, gate_msgs = [], []
    for m in models:
        hyd, cel = read_gcm_inputs(proc, m, hy["plant_uid"], cells)
        stored_h = eh.read_spei(proc, "catchment", hy["plant_uid"], [m], ["SPI_12"])
        stored_c = eh.read_spei(proc, "cell", cells, [m], ["SPI_12"])
        for k in grid["spi_scales"]:
            kind = grid["fit_kind"][k]
            sh, sc = spi_from_precip(hyd, k, clip, kind), spi_from_precip(cel, k, clip, kind)
            col = f"SPI_{k}"
            if k == 12:
                for new, old, tag in ((sh, stored_h, "hydro"), (sc, stored_c, "cell")):
                    mg = new.merge(old, on=["id", "scenario", "period", "month"], suffixes=("", "_old")).dropna(subset=[col, "SPI_12_old"])
                    gate_msgs.append(f"{m} {tag} SPI-12 recomputed vs stored: n={len(mg)}, max|diff|={(mg[col] - mg['SPI_12_old']).abs().max():.2e}")
                    assert (mg[col] - mg["SPI_12_old"]).abs().max() < GATE_TOL, gate_msgs[-1]
            hm, cm = matrices(sh, sc, col, hy, cells, "historical", eh.BASE_MONTHS)
            r0, base = grid_rows(m, "baseline", k, hm, cm, None, hcap, tcap, row, grid, ("A", "B"))
            rows += r0
            for s in eh.SCEN:
                hm, cm = matrices(sh, sc, col, hy, cells, s, eh.FUT_MONTHS)
                r1, _ = grid_rows(m, s, k, hm, cm, base, hcap, tcap, row, grid, ("A", "B"))
                rows += r1
            del sh, sc
            gc.collect()
        del hyd, cel, stored_h, stored_c
        gc.collect()
        print("done", m, flush=True)
    wh, wc = w5e5_inputs(paths, proc, hy["plant_uid"], cells_df)
    stored_h = pd.read_parquet(proc / "w5e5_hydro_spi12.parquet")
    stored_c = pd.read_parquet(proc / "w5e5_thermal_cells_monthly.parquet", columns=["id", "month", "SPI_12"])
    for k in grid["spi_scales"]:
        kind = grid["fit_kind"][k]
        sh, sc = spi_from_precip(wh, k, clip, kind), spi_from_precip(wc, k, clip, kind)
        col = f"SPI_{k}"
        if k == 12:
            for new, old, tag in ((sh, stored_h, "hydro"), (sc, stored_c, "cell")):
                mg = new.merge(old, on=["id", "month"], suffixes=("", "_old")).dropna(subset=[col, "SPI_12_old"])
                gate_msgs.append(f"w5e5 {tag} SPI-12 recomputed vs stored: n={len(mg)}, max|diff|={(mg[col] - mg['SPI_12_old']).abs().max():.2e}")
                assert (mg[col] - mg["SPI_12_old"]).abs().max() < GATE_TOL, gate_msgs[-1]
        hm, cm = matrices(sh, sc, col, hy, cells, "w5e5", eh.OBS_MONTHS)
        r2, _ = grid_rows("w5e5", "observed", k, hm, cm, None, hcap, tcap, row, grid, ("B",))
        rows += r2
    out = pd.DataFrame(rows)
    # gate: the V0 cell of the grid reproduces the stored E1 tables
    tab = Path(paths["outputs_tables_dir"])
    v0 = pd.read_csv(tab / "e1_hedge_metrics.csv")
    v0 = v0[(v0.h_channel == "spi") & (v0.t_channel == "spi") & (v0.fleet == "operating") & (v0.block == 12)]
    ctl = out[(out.spi_scale == 12) & (out.threshold == -1.5) & (out.event_pct == 90) & (out.dataset != "w5e5")]
    mg = ctl.merge(v0, left_on=["dataset", "period", "variant"], right_on=["model", "period", "variant"], suffixes=("", "_v0"))
    assert len(mg) == len(ctl) == 40, (len(mg), len(ctl))
    bad = mg[~np.isclose(mg["D"], mg["D_v0"], atol=1e-9, equal_nan=True) | ~np.isclose(mg["P_HT"], mg["P_HT_v0"], atol=1e-12)]
    assert bad.empty, bad[["dataset", "period", "variant", "D", "D_v0"]]
    obs = pd.read_csv(tab / "e1_hedge_observed.csv")
    obs = obs[(obs.h_channel == "spi") & (obs.t_channel == "spi") & (obs.fleet == "operating")]["D"].iloc[0]
    wd = out[(out.dataset == "w5e5") & (out.spi_scale == 12) & (out.threshold == -1.5) & (out.event_pct == 90)]["D"].iloc[0]
    assert abs(wd - obs) < 1e-9, (wd, obs)
    print("\n".join(gate_msgs))
    print(f"gate OK: 40 GCM cells and W5E5 (D={wd:.4f}) reproduce the V0")
    write_review_table(out, "b1_grid", paths)
    print("b1_grid", out.shape)


if __name__ == "__main__":
    main()
