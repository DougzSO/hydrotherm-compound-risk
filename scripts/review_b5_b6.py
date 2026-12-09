"""Review blocks B5 and B6 (command 71, D226).

B5 (stored tables only, nothing recomputed): by GCM and SSP, the control pair (hydro SPI-12 x thermal SPI-12) and the heat pair (hydro
SPI-12 x thermal heat), operating fleet, variant A, block 12: P(H), P(T), P(H and T), D (= P(H and T) / (P(H) P(T))), the Shapley parts of
the change of P(H and T) over the factors P(H), P(T) and D, the bootstrap interval of the change (e1_hedge_delta.csv) and, for the control
pair, E[G|H] - E[G] with its change and interval (x3_thermal_sum.csv, X2 + X7 sum of the headline). Plus the interval over the GCMs.
B6: GCM historical SPI-12 against W5E5 on the common window 1986-2014 (348 months) for the operating fleet: unit-level drought frequency,
episode duration and intensity; fleet-level event frequency, duration, intensity and D; spatial structure of SPI-12 by distance band
(thermal-thermal, hydro-thermal, hydro-hydro) with an exponential decay length. Gates: W5E5 D = 4.8294 and the GCM D of the full 360
months equal e1_hedge_metrics.csv.
Writes b5_by_gcm_ssp.csv, b5_summary.csv, b6_gcm_w5e5.csv and b6_spatial.csv to outputs_review_dir.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_hedge as eh  # noqa: E402
import e1_populations as pops  # noqa: E402
import review_a4_correlogram as a4  # noqa: E402

from craei.config import load_params, load_paths  # noqa: E402
from craei.exposure import hedge  # noqa: E402
from craei.review import attribution as at  # noqa: E402
from craei.review import correlogram as cg  # noqa: E402
from craei.review import robustness as rb  # noqa: E402
from craei.review.tables import write_review_table  # noqa: E402


def b5(tab, cfg):
    met = pd.read_csv(tab / "e1_hedge_metrics.csv")
    dl = pd.read_csv(tab / "e1_hedge_delta.csv")
    met = met[(met["variant"] == cfg["b5_variant"]) & (met["block"] == cfg["b5_block"]) & (met["fleet"] == cfg["b5_fleet"])]
    dl = dl[(dl["block"] == cfg["b5_block"]) & (dl["fleet"] == cfg["b5_fleet"])]
    g = pd.read_csv(tab / "x3_thermal_sum.csv")
    g = g[(g["level"] == "gcm") & (g["indicator"] == "spi") & (g["coast_km"] == 25) & (g["delta_pct"] == 100)]
    rows = []
    for hc, tc in cfg["b5_pairs"]:
        mm = met[(met["h_channel"] == hc) & (met["t_channel"] == tc)].set_index(["model", "period"])
        dd = dl[(dl["h_channel"] == hc) & (dl["t_channel"] == tc)].set_index(["model", "scenario"])
        for (m, s), r in dd.iterrows():
            b, f = mm.loc[(m, "baseline")], mm.loc[(m, s)]
            fb = [b["P_H"], b["P_T"], b["P_HT"] / (b["P_H"] * b["P_T"])]
            ff = [f["P_H"], f["P_T"], f["P_HT"] / (f["P_H"] * f["P_T"])]
            sh = at.shapley_product(fb, ff)
            assert abs(sh.sum() - r["dP_HT_A"]) < 1e-12, (hc, tc, m, s)
            row = {"h_channel": hc, "t_channel": tc, "model": m, "scenario": s,
                   "P_H_base": b["P_H"], "P_H_fut": f["P_H"], "P_T_base": b["P_T"], "P_T_fut": f["P_T"],
                   "P_HT_base": b["P_HT"], "P_HT_fut": f["P_HT"], "D_A_base": fb[2], "D_A_fut": ff[2],
                   "dD_A": ff[2] - fb[2], "dP_marginal_2f": r["dP_HT_marginal"], "dP_dependence_2f": r["dP_HT_dependence"],
                   "dP_HT": r["dP_HT_A"], "dP_HT_lo": r["dP_HT_A_lo"], "dP_HT_hi": r["dP_HT_A_hi"],
                   "shapley_P_H": sh[0], "shapley_P_T": sh[1], "shapley_D": sh[2],
                   "D_B_base": r["D_B_base"], "D_B_fut": r["D_B_fut"], "dD_B": r["dD_B"], "dD_B_lo": r["dD_B_lo"], "dD_B_hi": r["dD_B_hi"]}
            if (hc, tc) == ("spi", "spi"):
                gb = g[(g["gcm"] == m) & (g["scenario"] == "baseline")].iloc[0]
                gf = g[(g["gcm"] == m) & (g["scenario"] == s)].iloc[0]
                row.update({"G_diff_base_gw": gb["diff"], "G_diff_fut_gw": gf["diff"], "dG_diff_gw": gf["d_diff"],
                            "dG_diff_lo_gw": gf["d_diff_lo"], "dG_diff_hi_gw": gf["d_diff_hi"]})
            rows.append(row)
    by = pd.DataFrame(rows)
    # reconciliation (author's verdict, command 76): the 2-factor split is the one of e1_hedge_summary (article numbers) and the Shapley
    # part of D has the sign of the change of D of variant A (the D inside the same decomposition) in every GCM x SSP.
    assert (np.sign(by["shapley_D"]) == np.sign(by["dD_A"])).all(), "Shapley part of D and change of D (variant A) disagree in sign"
    assert np.allclose(by["dP_marginal_2f"] + by["dP_dependence_2f"], by["dP_HT"], atol=1e-12)
    by["sign_shapley_D_eq_dD_A"] = (np.sign(by["shapley_D"]) == np.sign(by["dD_A"])).astype(int)
    by["sign_dep2f_eq_dD_A"] = (np.sign(by["dP_dependence_2f"]) == np.sign(by["dD_A"])).astype(int)
    by["sign_dep2f_eq_dD_B"] = (np.sign(by["dP_dependence_2f"]) == np.sign(by["dD_B"])).astype(int)
    num = [c for c in by.columns if c not in ("h_channel", "t_channel", "model", "scenario")]
    keys = ["h_channel", "t_channel", "scenario"]
    s = by.groupby(keys)[num].agg(["median", "min", "max"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s = s.reset_index()
    s["n_gcm"] = by.groupby(keys)["model"].nunique().to_numpy()
    for col in ("dP_HT", "dD_B", "dG_diff_gw"):
        s["k_" + col + "_same_sign_as_median"] = by.groupby(keys)[col].apply(
            lambda x: int((np.sign(x.dropna()) == np.sign(x.median())).sum()) if x.median() != 0 else 0).to_numpy()
    s["k_dP_HT_ci_excludes_zero"] = by.groupby(keys).apply(lambda x: int(((x["dP_HT_lo"] > 0) | (x["dP_HT_hi"] < 0)).sum()),
                                                           include_groups=False).to_numpy()
    ref = pd.read_csv(tab / "e1_hedge_summary.csv").set_index(["h_channel", "t_channel", "fleet", "scenario"])
    for _, r in s.iterrows():
        e = ref.loc[(r["h_channel"], r["t_channel"], cfg["b5_fleet"], r["scenario"])]
        assert abs(r["dP_HT_median"] - e["median_dP_HT_A"]) < 1e-12 and abs(r["dP_marginal_2f_median"] - e["median_dP_marginal"]) < 1e-12 \
            and abs(r["dP_dependence_2f_median"] - e["median_dP_dependence"]) < 1e-12, (r["h_channel"], r["t_channel"], r["scenario"])
    return by, s


def fleet_stats(hser, tser):
    out = {}
    for name, ser in (("H", hser), ("T", tser)):
        ev = hedge.events(ser, hedge.p90_threshold(ser))
        rs = rb.runs(ev)
        out[f"P_{name}_event"] = float(ev.mean())
        out[f"{name}_event_duration"] = float(np.mean([e - s + 1 for s, e in rs])) if rs else np.nan
        out[f"{name}_event_intensity"] = float(ser[ev].mean()) if ev.any() else np.nan
    m = hedge.joint_metrics(hedge.events(hser, hedge.p90_threshold(hser)), hedge.events(tser, hedge.p90_threshold(tser)))
    out.update({"P_HT_event": float(m["P_HT"]), "P_T_given_H": float(m["P_T_given_H"]), "D": float(m["D"])})
    return out


def spatial_rows(source, sh, sc, cen, cells, bands):
    d_hc = cg.haversine_km(cen["lat"].to_numpy()[:, None], cen["lon"].to_numpy()[:, None],
                           cells["lat"].to_numpy()[None, :], cells["lon"].to_numpy()[None, :])
    d_cc = cg.haversine_km(cells["lat"].to_numpy()[:, None], cells["lon"].to_numpy()[:, None],
                           cells["lat"].to_numpy()[None, :], cells["lon"].to_numpy()[None, :])
    d_hh = cg.haversine_km(cen["lat"].to_numpy()[:, None], cen["lon"].to_numpy()[:, None],
                           cen["lat"].to_numpy()[None, :], cen["lon"].to_numpy()[None, :])
    out = []
    for pair, a, b, dist, tri in (("thermal-thermal", sc, sc, d_cc, True), ("hydro-thermal", sh, sc, d_hc, False),
                                  ("hydro-hydro", sh, sh, d_hh, True)):
        r = cg.pair_correlation(a, b)
        sel = np.triu(np.ones_like(r, dtype=bool), k=1) if tri else np.ones_like(r, dtype=bool)
        band = cg.band_index(dist, bands)
        L = at.decay_length(dist[sel], r[sel])
        for k in range(len(bands)):
            m = sel & (band == k) & ~np.isnan(r)
            out.append({"source": source, "pair": pair, "band_lo_km": bands[k], "band_hi_km": bands[k + 1] if k + 1 < len(bands) else np.inf,
                        "n_pairs": int(m.sum()), "r_mean": float(r[m].mean()) if m.any() else np.nan, "decay_length_km": L})
    return out


def b6(proc, tab, thr, cfg, p):
    hy, th = p["hydro"], p["operating"]
    cells = pd.DataFrame({"cell_id": sorted(set(th["cell_id"]))})
    ll = cells["cell_id"].str.split("_", expand=True).astype(float)
    cells["lat"], cells["lon"] = ll[0], ll[1]
    cix = {c: i for i, c in enumerate(cells["cell_id"])}
    row = np.array([cix[c] for c in th["cell_id"]])
    cen, _ = a4.basin_centroids(proc, hy)
    wh, wt = hy["capacity_mw"].to_numpy(), th["capacity_mw"].to_numpy()
    models = sorted(pd.read_parquet(proc / "spei.parquet", columns=["model"], filters=[("scale", "==", "catchment")])["model"].unique())
    hs = eh.read_spei(proc, "catchment", hy["plant_uid"], models, ["SPI_12"])
    ts = eh.read_spei(proc, "cell", list(cells["cell_id"]), models, ["SPI_12"])
    src = {}
    for m in models:
        h = hs[(hs["model"] == m) & (hs["scenario"] == "historical")]
        t = ts[(ts["model"] == m) & (ts["scenario"] == "historical")]
        src[m] = (eh.pivot(h, hy["plant_uid"], eh.BASE_MONTHS, "SPI_12"), eh.pivot(t, list(cells["cell_id"]), eh.BASE_MONTHS, "SPI_12"))
    w = pd.read_parquet(proc / "w5e5_hydro_spi12.parquet")
    wt_ = pd.read_parquet(proc / "w5e5_thermal_cells_monthly.parquet", columns=["id", "month", "SPI_12"])
    src["w5e5"] = (eh.pivot(w[w["month"].isin(eh.OBS_MONTHS)], hy["plant_uid"], eh.OBS_MONTHS, "SPI_12"),
                   eh.pivot(wt_[wt_["month"].isin(eh.OBS_MONTHS)], list(cells["cell_id"]), eh.OBS_MONTHS, "SPI_12"))
    # gates
    ref = pd.read_csv(tab / "e1_hedge_metrics.csv").query(
        "h_channel == 'spi' and t_channel == 'spi' and fleet == 'operating' and variant == 'B' and period == 'baseline' and block == 12")
    for m in models:
        f = fleet_stats(hedge.weighted_share(src[m][0] <= thr, wh), hedge.weighted_share((src[m][1] <= thr)[row], wt))
        assert abs(f["D"] - float(ref[ref["model"] == m]["D"].iloc[0])) < 1e-9, m
    fo = fleet_stats(hedge.weighted_share(src["w5e5"][0] <= thr, wh), hedge.weighted_share((src["w5e5"][1] <= thr)[row], wt))
    assert abs(fo["D"] - 4.8294) < 5e-5, fo["D"]
    print(f"gate OK: W5E5 D = {fo['D']:.4f}; the {len(models)} GCM baseline D (360 months) equal e1_hedge_metrics.csv")

    keep = np.array([m in set(eh.OBS_MONTHS) for m in eh.BASE_MONTHS])
    rows, spat = [], []
    bands = list(cfg["b6_bands_km"])
    for name, (sh_, sc_) in src.items():
        if name != "w5e5":
            sh_, sc_ = sh_[:, keep], sc_[:, keep]
        fh_, fc_ = sh_ <= thr, sc_ <= thr
        row_ = {"source": name, "window": "1986-2014"}
        for tag, fl, vals, cap, rw in (("hydro", fh_, sh_, wh, None), ("thermal", fc_, sc_, wt, row)):
            fr, du, it = at.drought_stats(fl if rw is None else fl[rw], vals if rw is None else vals[rw])
            ok = ~np.isnan(du)
            row_.update({f"{tag}_unit_drought_freq": float((fr * cap).sum() / cap.sum()),
                         f"{tag}_unit_episode_duration": float((du[ok] * cap[ok]).sum() / cap[ok].sum()),
                         f"{tag}_unit_intensity_spi": float((it[~np.isnan(it)] * cap[~np.isnan(it)]).sum() / cap[~np.isnan(it)].sum())})
        row_.update(fleet_stats(hedge.weighted_share(fh_, wh), hedge.weighted_share(fc_[row], wt)))
        rows.append(row_)
        spat += spatial_rows(name, sh_, sc_, cen, cells, bands)
    df = pd.DataFrame(rows)
    gcm = df[df["source"] != "w5e5"]
    num = [c for c in df.columns if c not in ("source", "window")]
    summ = pd.DataFrame([{"source": "gcm_median", "window": "1986-2014", **gcm[num].median().to_dict()},
                         {"source": "gcm_min", "window": "1986-2014", **gcm[num].min().to_dict()},
                         {"source": "gcm_max", "window": "1986-2014", **gcm[num].max().to_dict()}])
    w5 = df[df["source"] == "w5e5"].iloc[0]
    diff = {"source": "w5e5_minus_gcm_median", "window": "1986-2014", **{c: w5[c] - gcm[c].median() for c in num}}
    inside = {"source": "w5e5_inside_gcm_range", "window": "1986-2014",
              **{c: float(gcm[c].min() <= w5[c] <= gcm[c].max()) for c in num}}
    out = pd.concat([df, summ, pd.DataFrame([diff, inside])], ignore_index=True)
    sp = pd.DataFrame(spat)
    med = sp[sp["source"] != "w5e5"].groupby(["pair", "band_lo_km", "band_hi_km"], as_index=False)[["n_pairs", "r_mean", "decay_length_km"]].median()
    med.insert(0, "source", "gcm_median")
    return out, pd.concat([sp, med], ignore_index=True)


def main():
    paths = load_paths()
    proc, tab = Path(paths["processed_dir"]), Path(paths["outputs_tables_dir"])
    prm = load_params()
    thr = float(prm["drought_spei_threshold"]["value"])
    cfg = prm["review_b5_b6"]["value"]
    by, summ = b5(tab, cfg)
    p = pops.load_populations(proc)
    b6t, b6s = b6(proc, tab, thr, cfg, p)
    write_review_table(by, "b5_by_gcm_ssp", paths)
    write_review_table(summ, "b5_summary", paths)
    write_review_table(b6t, "b6_gcm_w5e5", paths)
    write_review_table(b6s, "b6_spatial", paths)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(summ[(summ["h_channel"] == "spi") & (summ["t_channel"] == "spi")][
        ["scenario", "dP_HT_median", "dP_HT_min", "dP_HT_max", "shapley_P_H_median", "shapley_P_T_median", "shapley_D_median",
         "dG_diff_gw_median", "dG_diff_gw_min", "dG_diff_gw_max"]].round(4).to_string(index=False))
    print(b6t[["source", "hydro_unit_drought_freq", "thermal_unit_drought_freq", "hydro_unit_episode_duration", "H_event_duration", "T_event_duration",
               "P_T_given_H", "D"]].round(3).to_string(index=False))
    print(b6s[(b6s["pair"] == "hydro-thermal") & (b6s["band_lo_km"] == 0)][["source", "r_mean", "decay_length_km"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
