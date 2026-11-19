"""X2, step 2: derated GW by scope, class, bound, variant, GCM, scenario and month, and the incremental table (D179, D182).

Derated GW = sum over units of capacity x a/100 x monthly mean of max(0, T - T_ref) at the unit's cell (x2_excess.parquet);
a is the low or the high end of the class range in params.yaml (x2_a_*). Windows (D182 Y7): 349 months, baseline
1985-12 to 2014-12 and future 2041-12 to 2070-12 (the months with a valid SPEI-12), the same in every table. Main output
(Y8): future minus baseline with the same fleet and coefficients; the absolute derating against T_ref is context.
Scopes: water (water-dependent), air (air-only), total. Classes: gas, steam, union, engine (reported apart), all, all_ex_engine.
Heavy: x_dir/x2_derate_monthly.parquet. Tables: x2_unit_class.csv, x2_capacity.csv, x2_derate_mean.csv, x2_incremental.csv.
No random numbers are drawn.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from craei import storage
from craei.config import load_params, load_paths

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x2_common as common  # noqa: E402

BASE_MONTHS = pd.date_range("1985-12-01", "2014-12-01", freq="MS")
FUT_MONTHS = pd.date_range("2041-12-01", "2070-12-01", freq="MS")
VARIANTS = {"tasmax": "excess_tasmax_c", "tmean": "excess_tmean_c"}
SCEN = ["ssp126", "ssp370", "ssp585"]
CLS_ALL = [*common.CLASS_ORDER, "all", "all_ex_engine"]


def masks(u):
    """{(scope, cls): boolean mask over the units}."""
    out = {}
    for scope in ("water", "air", "total"):
        ms = np.ones(len(u), bool) if scope == "total" else (u["scope"] == scope).to_numpy()
        for c in CLS_ALL:
            mc = {"all": np.ones(len(u), bool), "all_ex_engine": (u["cls"] != "engine").to_numpy()}.get(c, (u["cls"] == c).to_numpy())
            m = ms & mc
            if m.any():
                out[(scope, c)] = m
    return out


def window(scenario):
    return BASE_MONTHS if scenario == "historical" else FUT_MONTHS


def main():
    paths, params = load_paths(), load_params()
    x_dir, tab = Path(paths["x_dir"]), Path(paths["outputs_tables_dir"])
    u = common.load_units()
    ap = common.class_params(params)
    mk = masks(u)
    tab.mkdir(parents=True, exist_ok=True)
    u[["plant_uid", "gem_row", "scope", "fuel_class", "technology", "cls", "capacity_mw", "cell_id"]].assign(
        technology=lambda d: d["technology"].fillna("")).to_csv(tab / "x2_unit_class.csv", index=False, lineterminator="\n")
    cap = (pd.DataFrame([{"scope": s, "cls": c, "units": int(m.sum()), "plants": int(u.loc[m, "plant_uid"].nunique()),
                          "capacity_gw": float(u.loc[m, "capacity_gw"].sum())} for (s, c), m in mk.items()]))
    cap.to_csv(tab / "x2_capacity.csv", index=False, lineterminator="\n")

    ex = pd.read_parquet(x_dir / "x2_excess.parquet")
    cell_ix = {c: i for i, c in enumerate(sorted(u["cell_id"].unique()))}
    unit_cell = u["cell_id"].map(cell_ix).to_numpy()
    a_unit = {b: np.array([ap[c][k] for c in u["cls"]]) for k, b in enumerate(("low", "high"))}
    rows = []
    for (gcm, scn), g in ex.groupby(["gcm", "scenario"], sort=True):
        g = g[g["month"].isin(window(scn))]
        if g["month"].nunique() != 349:
            raise ValueError(f"{gcm}/{scn}: {g['month'].nunique()} months in the window, expected 349")
        for var, col in VARIANTS.items():
            piv = g.pivot(index="month", columns="cell_id", values=col).sort_index()
            if list(piv.columns) != sorted(cell_ix):
                raise ValueError("cell columns differ from the unit cells")
            e_unit = piv.to_numpy()[:, unit_cell]  # (349, units)
            for bound in ("low", "high"):
                w = u["capacity_gw"].to_numpy() * a_unit[bound] / 100.0
                for (scope, c), m in mk.items():
                    d = (e_unit[:, m] * w[m]).sum(axis=1)
                    rows.append(pd.DataFrame({"gcm": gcm, "scenario": scn, "month": piv.index.values, "scope": scope, "cls": c,
                                              "bound": bound, "variant": var, "derate_gw": d,
                                              "capacity_gw": float(u.loc[m, "capacity_gw"].sum())}))
    mon = pd.concat(rows, ignore_index=True)
    mon["month"] = mon["month"].astype("datetime64[ms]")
    mon.to_parquet(storage.assert_heavy_path(x_dir / "x2_derate_monthly.parquet"), index=False)
    key = ["gcm", "scenario", "scope", "cls", "bound", "variant"]
    mean = mon.groupby(key, as_index=False).agg(derate_gw=("derate_gw", "mean"), capacity_gw=("capacity_gw", "first"))
    mean["fraction_pct"] = 100 * mean["derate_gw"] / mean["capacity_gw"]
    mean.to_csv(tab / "x2_derate_mean.csv", index=False, lineterminator="\n")

    k2 = ["scope", "cls", "bound", "variant"]
    b = mean[mean["scenario"] == "historical"].set_index(["gcm", *k2])["derate_gw"]
    out = []
    for s in SCEN:
        f = mean[mean["scenario"] == s].set_index(["gcm", *k2])["derate_gw"]
        d = (f - b).rename("delta_gw").reset_index()
        for kk, gg in d.groupby(k2):
            bb, ff = b.xs(kk, level=k2), f.xs(kk, level=k2)
            out.append({"scenario": s, **dict(zip(k2, kk)), "capacity_gw": float(cap[(cap.scope == kk[0]) & (cap.cls == kk[1])]["capacity_gw"].iloc[0]),
                        "baseline_gw_median": float(bb.median()), "future_gw_median": float(ff.median()),
                        "delta_gw_median": float(gg["delta_gw"].median()), "delta_gw_min": float(gg["delta_gw"].min()),
                        "delta_gw_max": float(gg["delta_gw"].max()), "k_gcm_delta_positive": int((gg["delta_gw"] > 0).sum()),
                        "n_gcm": int(len(gg))})
    pd.DataFrame(out).to_csv(tab / "x2_incremental.csv", index=False, lineterminator="\n")
    print(f"monthly rows {len(mon)}; incremental rows {len(out)}")


if __name__ == "__main__":
    main()
