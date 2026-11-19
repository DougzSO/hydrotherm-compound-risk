"""Paired benchmark of the Pearson III fallback against the log-logistic PWM fit, Brazil (COMANDO B3).

Phase x5 of config/pipeline.yaml. Reads processed/; writes outputs/tables/x5_*.csv
(x5_timing.csv and the seconds column of x5_decision.csv are wall-clock measurements). Fits both families on the SAME baseline series
(1985-2014, one fit per (id, model) series, D54), records each family's convergence, and
standardizes with: PWM log-logistic only, Pearson III MLE only, and the production hybrid.

Decision criterion, fixed before the run: keep the fallback and document it if (i) the
median of the F_D difference (Pearson III minus log-logistic, series where both converge)
is <= 1 pp in absolute value, in the baseline and in every SSP future, for each scale, and
(ii) the headline excess (observed capacity-weighted share, median over 5 GCMs, minus the
pooled null) recomputed with Pearson III in every series moves by less than 1 pp in every
one of the 6 cells (hydro, thermal water x SSP). Otherwise report to the author and change
nothing.

Seeds: [23, 200, 30, ...] (paired null: the hybrid and the Pearson-III-everywhere nulls use
the same draws).
"""

import gc
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from craei.config import load_params, load_paths
from craei.exposure.heat_levels import with_itaipu_versions
from craei.hazards import drought_levels as dl
from craei.hazards import null_model as nm
from craei.hazards import spei

sys.path.insert(0, str(Path(__file__).parent))
from craei.nulls import fleet_null_core as nc  # noqa: E402

TH, RD = -1.5, 2.0
SCEN = ("ssp126", "ssp370", "ssp585")
GCMS = ["gfdl-esm4", "ipsl-cm6a-lr", "mpi-esm1-2-hr", "mri-esm2-0", "ukesm1-0-ll"]
N_SIM = 20000
THRESH_PP = 1.0
NOMINAL = 6.68
GC = ["id", "model"]
GROUPS = ("hydro", "thermal_water_dependent")


def fleets(proc):
    units = pd.read_parquet(proc / "plant_units.parquet")
    units = units[(units["country"] == nc.COUNTRY)
                  & units["tech_class"].isin(["hydro", "thermal_water_dependent"])].reset_index(drop=True)
    plants = pd.read_parquet(proc / "plants.parquet", columns=["plant_uid", "plant_name", "country", "capacity_mw"])
    uv = with_itaipu_versions(units, dl.find_plant(plants, nc.COUNTRY, "itaipu", 14000.0))
    valid_tw = set(pd.read_parquet(proc / "plant_hazards.parquet", columns=["plant_uid", "bucket"])
                   .loc[lambda x: x["bucket"] == "thermal_water_dependent", "plant_uid"])
    pc = pd.read_parquet(proc / "plant_cell.parquet", columns=["plant_uid", "cell_lat", "cell_lon"])
    pc["cell_id"] = pc["cell_lat"].astype(str) + "_" + pc["cell_lon"].astype(str)
    out = {}
    for group, spec in nc.GROUPS.items():
        subset = uv[uv["tech_class"] == spec["tech_class"]]
        subset = subset[subset["itaipu"] == ("b" if group == "hydro" else "na")]
        if group == "thermal_water_dependent":
            subset = subset[subset["plant_uid"].isin(valid_tw)]
        oper = subset[subset["fleet"] == "operating"]
        site = oper.groupby("plant_uid")["capacity_mw"].sum()
        if group == "thermal_water_dependent":
            cc = site.rename("cap").reset_index().merge(pc, on="plant_uid")
            ids = set(pc[pc["plant_uid"].isin(subset["plant_uid"])]["cell_id"])
            site = cc.groupby("cell_id")["cap"].sum()
        else:
            ids = set(subset["plant_uid"])
        out[group] = {"ids": ids, "site": site}
    return out


def fit_frames(acc, acc_col, clip):
    """Fit PWM and Pearson III on each series' baseline; return per-series records and 3 standardized frames."""
    base = acc[(acc["period"] == "baseline") & (acc["month"] >= f"{spei.BASELINE_START_YEAR}-01-01")].dropna(subset=[acc_col])
    rec, fr = [], {"ll": [], "p3": [], "hy": []}
    for key, g in base.groupby(GC, sort=False):
        v = g[acc_col].to_numpy(float)
        t0 = time.perf_counter()
        pp, st = spei._fit_loglogistic_pwm(v)
        t_pwm = time.perf_counter() - t0
        t0 = time.perf_counter()
        qp, qs = spei._fit_pearson3_mle(v)
        t_p3 = time.perf_counter() - t0
        rec.append({"id": key[0], "model": key[1], "n": len(v), "pwm_status": st, "p3_status": qs,
                    "t_pwm_s": t_pwm, "t_p3_s": t_p3})
        hy = (pp, "loglogistic") if pp is not None else ((qp, "pearson3") if qp is not None else (None, None))
        for tag, (par, dist) in (("ll", (pp, "loglogistic")), ("p3", (qp, "pearson3")), ("hy", hy)):
            fr[tag].append({"id": key[0], "model": key[1], "fit_ok": par is not None, "fit_params": par,
                            "distribution": dist if par is not None else None})
    months = pd.DataFrame({"cal_month": range(1, 13)})
    std = {}
    for tag, rows in fr.items():
        fitted = pd.DataFrame(rows).merge(months, how="cross")
        std[tag] = spei.standardize(acc, acc_col, fitted, GC, clip, "S")[[*GC, "scenario", "period", "month", "S", "distribution"]]
    return pd.DataFrame(rec), std


def fd_table(s):
    """Per (id, model) F_D (in %) for the baseline and each SSP future; NaN months dropped (disk convention)."""
    d = s.dropna(subset=["S"]).copy()
    d["lab"] = np.where(d["period"] == "baseline", "base", d["scenario"])
    d["hit"] = d["S"] <= TH
    g = d.groupby(GC + ["lab"])["hit"].agg(["mean", "size"]).reset_index()
    g["F"] = 100 * g["mean"]
    return g.pivot(index=GC, columns="lab", values="F"), g.pivot(index=GC, columns="lab", values="size")


def shares(fd, site, slots):
    """{scenario: (5,) capacity-weighted share of defined sites with R_D >= 2, one per GCM}."""
    cap = np.array([site.get(s, 0.0) for s in slots])
    out = {}
    for sc in SCEN:
        row = []
        for gcm in GCMS:
            f = fd.xs(gcm, level="model").reindex(slots)
            b, ft = f["base"].to_numpy(float), f[sc].to_numpy(float)
            ok = np.isfinite(b) & np.isfinite(ft) & (b > 0)
            num = (cap * (ok & (ft / np.where(b > 0, b, 1) >= RD))).sum()
            row.append(100 * num / (cap * ok).sum())
        out[sc] = np.array(row)
    return out


def null_rate(std, ids, group, site, seed, mode):
    base = std[std["period"] == "baseline"][[*GC, "month", "S"]].rename(columns={"S": "V"})
    base = base[base["month"] >= f"{spei.BASELINE_START_YEAR}-01-01"].assign(period="baseline", scale="x")
    pool, keys = nm.build_series_pool(base, set(ids), 360, value_col="V")
    pa = np.vstack(pool)
    w = np.ones(len(keys)) if mode == "equal" else np.array([site.get(k[0], 0.0) for k in keys], float)
    cdf = np.cumsum(w / w.sum())
    rng = np.random.default_rng(seed)
    b = nc.draw(pa, cdf, N_SIM, rng)
    f = nc.draw(pa, cdf, N_SIM, rng)
    cb, cf = (b <= TH).sum(1), (f <= TH).sum(1)
    de = cb > 0
    return 100 * (de & (cf >= RD * cb)).sum() / de.sum(), len(keys)


def main():
    t_all = time.time()
    paths = load_paths()
    proc, tab = Path(paths["processed_dir"]), Path(paths["outputs_tables_dir"])
    clip = float(load_params()["spei_clip_bound"]["value"])
    fl = fleets(proc)
    recs, fds, stds = [], {}, {}

    for group in GROUPS:
        ids = fl[group]["ids"]
        parts_rec, parts_std = [], {"ll": [], "p3": [], "hy": []}
        for model in GCMS:
            if group == "hydro":
                wb = pd.read_parquet(proc / "water_balance_catchment.parquet", filters=[("model", "=", model)])
                wb = wb[wb["id"].isin(ids)]
            else:
                wb = pd.read_parquet(proc / "water_balance_cell.parquet", filters=[("model", "=", model)])
                wb["id"] = wb["cell_lat"].astype(str) + "_" + wb["cell_lon"].astype(str)
                wb = wb[wb["id"].isin(ids)]
            acc = spei.accumulate(wb[[*GC, "scenario", "period", "month", "D"]], window=12, value_col="D")
            rec, std = fit_frames(acc, "D_acc12", clip)
            parts_rec.append(rec.assign(group=group))
            for k in std:
                parts_std[k].append(std[k])
            print(group, model, len(rec), "series", round(time.time() - t_all), "s", flush=True)
            del wb, acc
            gc.collect()
        recs.append(pd.concat(parts_rec, ignore_index=True))
        stds[group] = {k: pd.concat(v, ignore_index=True) for k, v in parts_std.items()}
    rec = pd.concat(recs, ignore_index=True)
    rec["both_ok"] = (rec["pwm_status"] == "success") & (rec["p3_status"] == "success")

    # (e) PWM failures, real n
    rows = []
    for (grp, gm), g in rec.groupby(["group", "model"]):
        rows.append({"group": grp, "model": gm, "n_series": len(g),
                     "pwm_fail": int((g["pwm_status"] != "success").sum()),
                     "pwm_beta_nonpositive": int((g["pwm_status"] == "beta_nonpositive").sum()),
                     "pwm_loc_violation": int((g["pwm_status"] == "loc_violation").sum()),
                     "p3_fail": int((g["p3_status"] != "success").sum()),
                     "both_fail": int(((g["pwm_status"] != "success") & (g["p3_status"] != "success")).sum()),
                     "p3_used_in_hybrid": int((g["pwm_status"] != "success").sum() - ((g["pwm_status"] != "success") & (g["p3_status"] != "success")).sum())})
    conv = pd.DataFrame(rows)
    tot = conv.groupby("group").sum(numeric_only=True).reset_index().assign(model="ALL")
    conv = pd.concat([conv, tot], ignore_index=True)
    conv["pwm_fail_pct"] = 100 * conv["pwm_fail"] / conv["n_series"]
    conv["p3_share_pct"] = 100 * conv["p3_used_in_hybrid"] / conv["n_series"]
    conv.to_csv(tab / "x5_convergence.csv", index=False)

    # timing
    trow = []
    for grp, g in rec.groupby("group"):
        for lab, m in (("all", g.index == g.index), ("pwm_ok", g["pwm_status"] == "success"), ("pwm_failed", g["pwm_status"] != "success")):
            h = g[m]
            trow.append({"group": grp, "subset": lab, "n": len(h), "pwm_total_s": h["t_pwm_s"].sum(), "p3_total_s": h["t_p3_s"].sum(),
                         "pwm_median_ms": 1e3 * h["t_pwm_s"].median(), "p3_median_ms": 1e3 * h["t_p3_s"].median(),
                         "ratio_of_totals": h["t_p3_s"].sum() / h["t_pwm_s"].sum(),
                         "ratio_of_medians": h["t_p3_s"].median() / h["t_pwm_s"].median(),
                         "ratio_of_per_series_p5": (h["t_p3_s"] / h["t_pwm_s"]).quantile(0.05),
                         "ratio_of_per_series_p95": (h["t_p3_s"] / h["t_pwm_s"]).quantile(0.95)})
    pd.DataFrame(trow).to_csv(tab / "x5_timing.csv", index=False)

    # F_D tables, (a)(b)(c)
    diff_rows, base_rows, share_rows = [], [], []
    fdtab = {}
    for group in GROUPS:
        r = rec[rec["group"] == group].set_index(GC)
        fdtab[group] = {k: fd_table(stds[group][k])[0] for k in ("ll", "p3", "hy")}
        n_ll = {k: fd_table(stds[group][k])[1] for k in ("ll",)}
        ok = r.index[r["both_ok"]]
        for lab in ("base", *SCEN):
            d = (fdtab[group]["p3"].loc[ok, lab] - fdtab[group]["ll"].loc[ok, lab]).dropna()
            a = d.abs()
            diff_rows.append({"group": group, "period": lab, "n_both": len(d), "median_pp": d.median(), "p5_pp": d.quantile(.05),
                              "p95_pp": d.quantile(.95), "abs_p95_pp": a.quantile(.95), "mean_pp": d.mean(),
                              "frac_abs_gt_1pp": float((a > THRESH_PP).mean()), "n_abs_gt_1pp": int((a > THRESH_PP).sum())})
        # (c) baseline share of months <= -1.5 by family
        for tag, sub in (("loglogistic (PWM ok)", ("ll", r.index[r["pwm_status"] == "success"])),
                         ("pearson3 (P3 ok, all series)", ("p3", r.index[r["p3_status"] == "success"])),
                         ("pearson3 (series where PWM ok)", ("p3", r.index[(r["pwm_status"] == "success") & (r["p3_status"] == "success")])),
                         ("pearson3 (series where PWM failed)", ("p3", r.index[(r["pwm_status"] != "success") & (r["p3_status"] == "success")])),
                         ("hybrid (production)", ("hy", r.index[(r["pwm_status"] == "success") | (r["p3_status"] == "success")]))):
            k, idx = sub
            s = stds[group][k]
            s = s[(s["period"] == "baseline")].dropna(subset=["S"])
            s = s.set_index(GC).loc[s.set_index(GC).index.isin(idx)]
            pooled = 100 * (s["S"] <= TH).mean()
            per = fdtab[group][k]["base"].loc[idx]
            base_rows.append({"group": group, "family": tag, "n_series": len(idx), "n_months": len(s),
                              "pct_months_le_-1.5": pooled, "mean_series_FD_pct": per.mean(),
                              "median_series_FD_pct": per.median(), "nominal_pct": NOMINAL,
                              "gap_vs_nominal_pp": pooled - NOMINAL})
    pd.DataFrame(diff_rows).to_csv(tab / "x5_fd_diff.csv", index=False)
    pd.DataFrame(base_rows).to_csv(tab / "x5_baseline_share.csv", index=False)

    # (3) P3 share by scale and GCM, from the production hybrid fit of THIS run and from the stored table
    stored = pd.read_parquet(proc / "spei.parquet", columns=["id", "model", "scale", "scenario", "period", "month", "SPEI_12", "distribution"],
                             filters=[("period", "==", "baseline")])
    srow = []
    for group, scale in (("hydro", "catchment"), ("thermal_water_dependent", "cell")):
        s = stored[(stored["scale"] == scale) & stored["id"].isin(fl[group]["ids"])]
        d = s.groupby(GC)["distribution"].agg(lambda x: x.dropna().iloc[0] if x.notna().any() else None).reset_index()
        for gm, g in list(d.groupby("model")) + [("ALL", d)]:
            srow.append({"group": group, "model": gm, "n_series": len(g), "n_pearson3_stored": int((g["distribution"] == "pearson3").sum()),
                         "n_loglogistic_stored": int((g["distribution"] == "loglogistic").sum()),
                         "n_no_fit_stored": int(g["distribution"].isna().sum()),
                         "p3_share_stored_pct": 100 * (g["distribution"] == "pearson3").mean()})
    pd.DataFrame(srow).to_csv(tab / "x5_p3_share_stored.csv", index=False)

    # sanity: hybrid reproduces the stored SPEI_12
    san = {}
    for group, scale in (("hydro", "catchment"), ("thermal_water_dependent", "cell")):
        full = pd.read_parquet(proc / "spei.parquet", columns=[*GC, "scenario", "period", "month", "SPEI_12"],
                               filters=[("scale", "==", scale)])
        full = full[full["id"].isin(fl[group]["ids"])]
        m = stds[group]["hy"].merge(full, on=[*GC, "scenario", "period", "month"])
        both = m["S"].notna() & m["SPEI_12"].notna()
        san[group] = {"rows": len(m), "max_abs_diff": float((m.loc[both, "S"] - m.loc[both, "SPEI_12"]).abs().max()),
                      "nan_mismatch": int((m["S"].isna() != m["SPEI_12"].isna()).sum())}
    print("sanity hybrid vs stored:", san, flush=True)

    # (d) headline excess: hybrid vs Pearson III in every series, paired null
    ex_rows = []
    for gi, group in enumerate(GROUPS):
        site = fl[group]["site"]
        ids = fl[group]["ids"]
        slots = sorted(set(fdtab[group]["hy"].index.get_level_values("id")))
        obs = {k: shares(fdtab[group][k], site, slots) for k in ("hy", "p3", "ll")}
        for mode_i, mode in enumerate(("equal", "mw")):
            seed = [23, 200, 30, gi, mode_i]
            nul = {k: null_rate(stds[group][k], ids, group, site, seed, mode) for k in ("hy", "p3")}
            for sc in SCEN:
                o_h, o_p = float(np.median(obs["hy"][sc])), float(np.median(obs["p3"][sc]))
                ex_rows.append({"group": group, "null_weights": mode, "scenario": sc,
                                "obs_hybrid_pct": o_h, "obs_p3_pct": o_p, "obs_ll_only_pct": float(np.median(obs["ll"][sc])),
                                "null_hybrid_pct": nul["hy"][0], "null_p3_pct": nul["p3"][0],
                                "excess_hybrid_pp": o_h - nul["hy"][0], "excess_p3_pp": o_p - nul["p3"][0],
                                "delta_excess_pp": (o_p - nul["p3"][0]) - (o_h - nul["hy"][0]),
                                "delta_obs_pp": o_p - o_h, "delta_null_pp": nul["p3"][0] - nul["hy"][0],
                                "n_pool_hybrid": nul["hy"][1], "n_pool_p3": nul["p3"][1],
                                "gcm_obs_hybrid": ";".join(f"{x:.2f}" for x in obs["hy"][sc]),
                                "gcm_obs_p3": ";".join(f"{x:.2f}" for x in obs["p3"][sc])})
    ex = pd.DataFrame(ex_rows)
    ex.to_csv(tab / "x5_headline_excess.csv", index=False)

    # decision criterion
    d_ = pd.DataFrame(diff_rows)
    crit_i = bool((d_["median_pp"].abs() <= THRESH_PP).all())
    crit_ii = bool((ex["delta_excess_pp"].abs() < THRESH_PP).all())
    print("criterion (i) all |median diff| <= 1 pp:", crit_i, "; (ii) all |delta excess| < 1 pp:", crit_ii, flush=True)
    pd.DataFrame([{"crit_i_median_le_1pp": crit_i, "crit_ii_excess_lt_1pp": crit_ii, "keep_fallback": crit_i and crit_ii,
                   "max_abs_median_pp": float(d_["median_pp"].abs().max()), "max_abs_delta_excess_pp": float(ex["delta_excess_pp"].abs().max()),
                   "sanity": str(san), "seconds": round(time.time() - t_all)}]).to_csv(tab / "x5_decision.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    for n in ("x5_convergence", "x5_timing", "x5_fd_diff", "x5_baseline_share", "x5_p3_share_stored", "x5_headline_excess", "x5_decision"):
        print("\n==", n)
        print(pd.read_csv(tab / f"{n}.csv").round(3).to_string(index=False))
    print("TOTAL", round(time.time() - t_all), "s")


if __name__ == "__main__":
    main()
