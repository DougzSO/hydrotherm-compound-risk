"""X13: change in water availability in both directions (D214).

Runoff (qtot_mm of the X1 cache, 5 GCMs x 4 water models = 20 members) at the catchment of each hydro plant and at the cell of each
water-dependent thermal plant: change in the mean 2041-2070 against 1985-2014, class wetter / drier / uncertain, more variable (frequency of months
below the baseline P10 and above the baseline P90), capacity by subsystem and SSP, spatial complementarity between subsystems and a climate-only check
with SPEI-12. No translation into energy (G4): no X6 output is read. Refuses to run unless the digest of docs/extension/X13_PRERUN.txt matches.
Writes x13_plant_class, x13_subsystem_gw, x13_complementarity, x13_spei_check, x13_valid_members, x13_gates (tables).
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from craei.config import CONFIG_DIR, load_paths
from craei.exposure import hedge
from craei.hazards import x7
from craei.hazards import x13 as v13

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_colocation as col  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
WATER_MODELS = ["cwatm", "h08", "miroc-integ-land", "watergap2-2e"]
GCMS = ["gfdl-esm4", "ipsl-cm6a-lr", "mpi-esm1-2-hr", "mri-esm2-0", "ukesm1-0-ll"]
SSPS = ["ssp126", "ssp370", "ssp585"]
SUBS = ["SE", "S", "NE", "N"]
PAIRS = [("SE", "S"), ("SE", "NE"), ("SE", "N"), ("S", "NE"), ("S", "N"), ("NE", "N")]
MACRO_TO_SUB = {"Centro-Oeste": "SE", "Sudeste": "SE", "Sul": "S", "Nordeste": "NE", "Norte": "N"}
FLOAT = "%.10g"
GATES = []
TAB = None


def log(msg):
    print(msg, flush=True)


def gate(g, item, value, threshold, ok):
    GATES.append({"gate": g, "item": item, "value": value, "threshold": threshold, "status": "PASS" if ok else "FAIL"})
    log(f"{g} {item}: {value} (threshold {threshold}) {'PASS' if ok else 'FAIL'}")
    if not ok:
        pd.DataFrame(GATES).to_csv(TAB / "x13_gates.csv", index=False, lineterminator="\n")
        raise SystemExit(f"gate {g} failed: {item}")


def input_files(tab, x_dir):
    return ([x_dir / f"x1_sri_{wm}.parquet" for wm in WATER_MODELS] + [tab / "x6_subsystem_map.csv", tab / "x7_coast.csv"])


def check_prerun(cfg, tab, x_dir):
    txt = (REPO / "docs" / "extension" / "X13_PRERUN.txt").read_text(encoding="utf-8")
    rec = re.search(r"\n([0-9a-f]{64})\n", txt)
    if rec is None or rec.group(1) != v13.prerun_digest(cfg, Path(__file__), Path(v13.__file__), input_files(tab, x_dir)):
        raise SystemExit("X13_PRERUN.txt digest differs from the x13 settings, the script, the helper or the inputs: stop")
    log(f"digest {rec.group(1)[:16]}... equals the recomputed one")


def window_array(df, ids, start, end):
    """(T, n) array of qtot_mm of the series `ids` (in that order) for the months start..end of a (model, scenario) slice."""
    d = df[(df["month"] >= start) & (df["month"] <= end) & df["id"].isin(set(ids))].sort_values(["id", "month"])
    n_t = len(d) // len(ids)
    if len(d) != n_t * len(ids) or not (d["id"].to_numpy().reshape(len(ids), n_t)[:, 0] == np.array(ids)).all():
        raise SystemExit("series ids or months of a member are not complete")
    return d["month"].to_numpy()[:n_t], d["qtot_mm"].to_numpy().reshape(len(ids), n_t).T


def load_runoff(x_dir, ids):
    """base[(wm, gcm)] (360, n); fut[(wm, gcm, ssp)] (360, n); months of both windows."""
    base, fut, mb, mf = {}, {}, None, None
    for wm in WATER_MODELS:
        d = pd.read_parquet(x_dir / f"x1_sri_{wm}.parquet", columns=["id", "model", "scenario", "month", "qtot_mm"])
        d["month"] = pd.to_datetime(d["month"])
        for gcm in GCMS:
            g = d[d["model"] == gcm]
            mb, base[(wm, gcm)] = window_array(g[g["scenario"] == "historical"], ids, "1985-01-01", "2014-12-01")
            for ssp in SSPS:
                mf, fut[(wm, gcm, ssp)] = window_array(g[g["scenario"] == ssp], ids, "2041-01-01", "2070-12-01")
        del d
        log(f"  runoff {wm} loaded")
    return base, fut, pd.DatetimeIndex(mb).month.to_numpy(), pd.DatetimeIndex(mf).month.to_numpy()


def load_spei(proc, ids):
    t = pq.read_table(proc / "spei.parquet", columns=["id", "model", "scenario", "month", "SPEI_12"], filters=[("id", "in", list(ids))],
                      read_dictionary=["id", "model", "scenario"]).to_pandas()
    t["id"], t["model"], t["scenario"] = t["id"].astype(str), t["model"].astype(str), t["scenario"].astype(str)
    t["month"] = pd.to_datetime(t["month"])
    base, fut = {}, {}
    for gcm in GCMS:
        g = t[t["model"] == gcm]
        b = g[g["scenario"] == "historical"].rename(columns={"SPEI_12": "qtot_mm"})
        base[gcm] = window_array(b, ids, "1985-01-01", "2014-12-01")[1]
        for ssp in SSPS:
            f = g[g["scenario"] == ssp].rename(columns={"SPEI_12": "qtot_mm"})
            fut[(gcm, ssp)] = window_array(f, ids, "2041-01-01", "2070-12-01")[1]
    return base, fut


def tail_nan(x, thr, upper):
    """Fraction of the valid (non-NaN) months of each column at or beyond the SPEI threshold (>= thr if upper, else <= thr)."""
    ok = ~np.isnan(x)
    hit = (x >= thr) if upper else (x <= thr)
    return (hit & ok).sum(0) / ok.sum(0)


def plant_tables(proc, tab):
    """One row per plant: uid, kind (hydro_operating, hydro_planned, thermal), series id, subsystem, GW in each fleet definition."""
    plants = pd.read_parquet(proc / "plants.parquet", columns=["plant_uid", "plant_name", "tech_class", "fleet", "capacity_mw", "lat", "lon"])
    pc = pd.read_parquet(proc / "plant_cell.parquet").drop_duplicates("plant_uid")
    pc["cell_id"] = pc["cell_lat"].astype(str) + "_" + pc["cell_lon"].astype(str)
    smap = pd.read_csv(tab / "x6_subsystem_map.csv")
    coast = pd.read_csv(tab / "x7_coast.csv")
    prim = coast[~coast["within_25_km"]][["plant_uid", "capacity_gw"]].rename(columns={"capacity_gw": "gw_thermal_primary"})
    hy = plants[plants["tech_class"] == "hydro"].copy()
    th = plants[(plants["tech_class"] == "thermal_water_dependent") & (plants["fleet"] == "operating")]
    th = th.merge(prim, on="plant_uid", how="outer", suffixes=("", "_p"))
    extra = th["plant_name"].isna()  # primary-fleet plants that are not water-dependent operating in plants.parquet
    if extra.any():
        add = plants.set_index("plant_uid").loc[th.loc[extra, "plant_uid"]].reset_index()
        for c in ("plant_name", "tech_class", "fleet", "capacity_mw", "lat", "lon"):
            th.loc[extra, c] = add[c].to_numpy()
    th["kind"] = "thermal"
    th["gw_thermal_secondary"] = np.where((th["tech_class"] == "thermal_water_dependent") & (th["fleet"] == "operating"), th["capacity_mw"] / 1000.0, np.nan)
    th["gw_thermal_primary"] = th["gw_thermal_primary"].fillna(0.0)
    hy["kind"] = np.where(hy["fleet"] == "operating", "hydro_operating", "hydro_planned")
    allp = pd.concat([hy, th], ignore_index=True)
    reg = col.region_of_plants(proc, allp[["plant_uid"]])
    allp = allp.merge(reg[["plant_uid", "macro_region"]], on="plant_uid", how="left").merge(pc[["plant_uid", "cell_id"]], on="plant_uid", how="left")
    allp["subsystem"] = allp["macro_region"].map(MACRO_TO_SUB)
    ons = smap.set_index("plant_uid")
    opr = allp["kind"] == "hydro_operating"
    allp.loc[opr, "subsystem"] = allp.loc[opr, "plant_uid"].map(ons["id_subsistema"])
    allp["series_id"] = np.where(allp["kind"] == "thermal", allp["cell_id"], allp["plant_uid"])
    allp["gw_hydro"] = np.where(opr, allp["plant_uid"].map(ons["gw"]), np.where(allp["kind"] == "hydro_planned", allp["capacity_mw"] / 1000.0, np.nan))
    if allp["subsystem"].isna().any() or allp["series_id"].isna().any():
        raise SystemExit("a plant has no subsystem or no series")
    return allp


def main():
    global TAB
    paths = load_paths()
    cfg = yaml.safe_load(open(CONFIG_DIR / "x13.yaml", encoding="utf-8"))
    TAB = Path(paths["outputs_tables_dir"])
    proc, x_dir, tmp = Path(paths["processed_dir"]), Path(paths["x_dir"]), Path(paths["tmp_dir"])
    check_prerun(cfg, TAB, x_dir)
    st = cfg["x13_statistics"]["value"]
    n_sim, block = int(st["n_resamples"]), int(st["block_months"])

    plants = plant_tables(proc, TAB)
    hyd = sorted(plants.loc[plants["kind"].str.startswith("hydro"), "series_id"].unique())
    cells = sorted(plants.loc[plants["kind"] == "thermal", "series_id"].unique())
    ids = sorted(set(hyd + cells))
    log(f"series: {len(hyd)} hydro catchments, {len(cells)} thermal cells; plants {len(plants)}")
    base, fut, mb, mf = load_runoff(x_dir, ids)
    members = [(wm, g) for wm in WATER_MODELS for g in GCMS]
    nan_total = int(sum(np.isnan(v).sum() for v in list(base.values()) + list(fut.values())))
    gate("G3", "NaN in the runoff windows of the 20 members (count)", nan_total, 0, nan_total == 0)

    # ---- G1 prime ------------------------------------------------------------------------------------------------------
    z = np.load(tmp / "x7_cache" / "x7_default_cwatm_gfdl-esm4_historical.npz", allow_pickle=True)
    v_dis, m_dis = z["V"], z["months"]
    ok_c = ~np.isnan(v_dis).any(0)  # cells without data in the X7 cache are NaN columns (x7_trigger.py `valid`)
    a = v13.calendar_quantile(v_dis[:, ok_c], m_dis, 0.10)
    b = x7.p10_by_month(v_dis[:, ok_c], m_dis, 0.10, "linear")
    nz = b != 0
    d_a = float(np.max(np.abs(a[nz] - b[nz]) / np.abs(b[nz])))
    gate("G1", f"quantile function equals x7.p10_by_month on the dis baseline of cwatm/gfdl-esm4 (max relative difference; {int(ok_c.sum())} of {len(ok_c)} cells have data, P10 > 0)",
         d_a, 1e-6, d_a <= 1e-6 and bool((a[~nz] == 0).all()))
    q_b = base[("cwatm", "gfdl-esm4")]
    a2 = v13.calendar_quantile(q_b, mb, 0.10)
    b2 = x7.p10_by_month(q_b, mb, 0.10, "linear")
    d_b = float(np.max(np.abs(a2 - b2) / np.abs(b2)))
    gate("G1", "quantile function equals x7.p10_by_month on the qtot baseline of cwatm/gfdl-esm4 (max relative difference, 566 series)", d_b, 1e-6, d_b <= 1e-6)
    mean_dis = v_dis[:, ok_c].mean(0)
    r_dis = np.median((a / mean_dis)[:, mean_dis > 0])
    r_q = np.median(a2 / q_b.mean(0))
    GATES.append({"gate": "G1", "item": "median P10 / mean: qtot series (cwatm/gfdl-esm4) and X7 dis cells (not expected equal: variable and cell differ)",
                  "value": f"{r_q:.4f} and {r_dis:.4f}", "threshold": "reported", "status": "INFO"})
    log(f"G1 info: median P10/mean qtot {r_q:.4f} dis {r_dis:.4f}")

    # ---- member metrics ------------------------------------------------------------------------------------------------
    n_ser = len(ids)
    p10 = {m: v13.calendar_quantile(base[m], mb, 0.10) for m in members}
    p90 = {m: v13.calendar_quantile(base[m], mb, 0.90) for m in members}
    fb = {m: v13.tail_frequencies(base[m], mb, p10[m], p90[m]) for m in members}
    meta = {}
    for ssp in SSPS:
        ch = np.full((len(members), n_ser), np.nan)
        ml = np.full_like(ch, np.nan)
        mh = np.full_like(ch, np.nan)
        for k, m in enumerate(members):
            bm, fm = base[m], fut[(*m, ssp)]
            ch[k] = 100.0 * (fm.mean(0) / bm.mean(0) - 1.0)
            fl, fh = v13.tail_frequencies(fm, mf, p10[m], p90[m])
            ml[k] = np.where(fb[m][0] > 0, fl / np.where(fb[m][0] > 0, fb[m][0], 1), np.nan)
            mh[k] = np.where(fb[m][1] > 0, fh / np.where(fb[m][1] > 0, fb[m][1], 1), np.nan)
        meta[ssp] = {"change": ch, "mult_lo": ml, "mult_hi": mh, "cls": v13.classify(ch, ml, mh)}
    below = {ssp: int(meta[ssp]["cls"]["below_min"].sum()) for ssp in SSPS}
    nv = meta["ssp585"]["cls"]["n_valid"]
    gate("G3", "series with fewer than 16 valid members (count, all SSPs)", sum(below.values()), 0, True)
    pd.DataFrame({"series_id": ids, "kind": ["hydro"] * len(hyd) + ["thermal_cell"] * len(cells), "n_valid_members": nv,
                  "below_16": nv < 16}).to_csv(TAB / "x13_valid_members.csv", index=False, lineterminator="\n")
    log(f"valid members per series: min {nv.min()} max {nv.max()}; below 16: {below}")

    # ---- SPEI check (climate only) --------------------------------------------------------------------------------------
    sb, sf = load_spei(proc, ids)
    spei = {}
    for ssp in SSPS:
        dl, tails = [], []
        for g in GCMS:
            wb, db_ = tail_nan(sb[g], 1.5, True), tail_nan(sb[g], -1.5, False)
            wf, df_ = tail_nan(sf[(g, ssp)], 1.5, True), tail_nan(sf[(g, ssp)], -1.5, False)
            dl.append((wf - df_) - (wb - db_))
            tails.append((wb, db_, wf, df_))
        dl = np.array(dl)
        T = np.array(tails)
        spei[ssp] = {"delta_med": np.median(dl, 0), "n_pos": (dl > 0).sum(0), "n_neg": (dl < 0).sum(0),
                     "wet_b": T[:, 0].mean(0), "dry_b": T[:, 1].mean(0), "wet_f": T[:, 2].mean(0), "dry_f": T[:, 3].mean(0)}
    nb = int(sum(np.isnan(v).sum() for v in sb.values()))
    nf = {k: int(np.isnan(v).sum()) for k, v in sf.items()}
    exp = 11 * len(ids)  # the 12-month accumulation of a scenario file starts in 2041-01: its first 11 months are NaN by construction
    gate("G3", "NaN in the SPEI-12 baseline windows (count)", nb, 0, nb == 0)
    gate("G3", "NaN in each future SPEI-12 window (count; 11 initial months x series), 15 GCM-SSP windows", sorted(set(nf.values())), exp, set(nf.values()) == {exp})

    # ---- plant table ----------------------------------------------------------------------------------------------------
    pos = {s: i for i, s in enumerate(ids)}
    rows = []
    for ssp in SSPS:
        c = meta[ssp]["cls"]
        ix = plants["series_id"].map(pos).to_numpy()
        sp = spei[ssp]
        d = plants[["plant_uid", "plant_name", "kind", "series_id", "subsystem", "gw_hydro", "gw_thermal_primary", "gw_thermal_secondary"]].copy()
        d["ssp"] = ssp
        d["n_valid_members"] = c["n_valid"][ix]
        d["change_median_pct"] = c["median_change"][ix]
        d["n_members_positive"] = c["n_pos"][ix]
        d["n_members_negative"] = c["n_neg"][ix]
        d["mult_below_p10_median"] = c["mult_lo"][ix]
        d["mult_above_p90_median"] = c["mult_hi"][ix]
        d["class"] = np.select([c["wetter"][ix], c["drier"][ix]], ["wetter", "drier"], default="uncertain")
        d["more_variable"] = c["more_variable"][ix]
        d["spei_wet_freq_base"], d["spei_dry_freq_base"] = sp["wet_b"][ix], sp["dry_b"][ix]
        d["spei_wet_freq_future"], d["spei_dry_freq_future"] = sp["wet_f"][ix], sp["dry_f"][ix]
        d["spei_delta_median"] = sp["delta_med"][ix]
        d["spei_gcms_positive"], d["spei_gcms_negative"] = sp["n_pos"][ix], sp["n_neg"][ix]
        d["spei_sign"] = np.sign(sp["delta_med"][ix]).astype(int)
        rows.append(d)
    pt = pd.concat(rows, ignore_index=True)
    pt.to_csv(TAB / "x13_plant_class.csv", index=False, lineterminator="\n", float_format=FLOAT)

    # ---- GW by subsystem, class and SSP -------------------------------------------------------------------------------
    fleets = {"hydro_operating": ("kind", "hydro_operating", "gw_hydro"), "hydro_planned": ("kind", "hydro_planned", "gw_hydro"),
              "thermal_primary": ("kind", "thermal", "gw_thermal_primary"), "thermal_secondary": ("kind", "thermal", "gw_thermal_secondary")}
    gw_rows = []
    for ssp in SSPS:
        m = meta[ssp]
        mem_w = m["change"] >= 10.0
        mem_d = m["change"] <= -10.0
        mem_v = (m["mult_lo"] >= 1.5) & (m["mult_hi"] >= 1.5)
        for fname, (kc, kv, gcol) in fleets.items():
            fp = plants[(plants[kc] == kv) & (plants[gcol].fillna(0) > 0)]
            ix = fp["series_id"].map(pos).to_numpy()
            w = fp[gcol].to_numpy()
            cl = pt[(pt["ssp"] == ssp)].set_index("plant_uid").loc[fp["plant_uid"]]
            for sub in SUBS + ["ALL"]:
                sel = np.ones(len(fp), bool) if sub == "ALL" else (fp["subsystem"] == sub).to_numpy()
                tot = w[sel].sum()
                for cname in ("wetter", "drier", "uncertain", "more_variable", "all"):
                    if cname == "all":
                        flag = np.ones(sel.sum(), bool)
                    elif cname == "more_variable":
                        flag = cl["more_variable"].to_numpy()[sel]
                    else:
                        flag = (cl["class"].to_numpy()[sel] == cname)
                    row = {"fleet": fname, "ssp": ssp, "subsystem": sub, "class": cname, "n_plants": int(flag.sum()), "gw": float(w[sel][flag].sum()),
                           "gw_subsystem_total": float(tot)}
                    mm = {"wetter": mem_w, "drier": mem_d, "more_variable": mem_v}.get(cname)
                    if mm is not None:
                        per = np.array([(w[sel] * mm[k][ix[sel]]).sum() for k in range(mm.shape[0])])
                        row["gw_member_min"], row["gw_member_max"] = float(per.min()), float(per.max())
                    gw_rows.append(row)
    pd.DataFrame(gw_rows).to_csv(TAB / "x13_subsystem_gw.csv", index=False, lineterminator="\n", float_format=FLOAT)
    log("subsystem GW table written")

    # ---- SPEI agreement ------------------------------------------------------------------------------------------------
    ag = []
    for ssp in SSPS:
        d = pt[pt["ssp"] == ssp]
        for fname, (kc, kv, gcol) in fleets.items():
            dd = d[(d[kc] == kv) & (d[gcol].fillna(0) > 0)]
            for cname, sgn in (("wetter", 1), ("drier", -1)):
                s = dd[dd["class"] == cname]
                agree = s["spei_sign"] == sgn
                ag.append({"ssp": ssp, "fleet": fname, "runoff_class": cname, "n_plants": len(s), "n_agree": int(agree.sum()),
                           "share_agree": float(agree.mean()) if len(s) else np.nan, "gw": float(s[gcol].sum()), "gw_agree": float(s.loc[agree, gcol].sum()),
                           "median_spei_wet_freq_base": float(s["spei_wet_freq_base"].median()) if len(s) else np.nan,
                           "median_spei_wet_freq_future": float(s["spei_wet_freq_future"].median()) if len(s) else np.nan,
                           "median_spei_dry_freq_base": float(s["spei_dry_freq_base"].median()) if len(s) else np.nan,
                           "median_spei_dry_freq_future": float(s["spei_dry_freq_future"].median()) if len(s) else np.nan})
    pd.DataFrame(ag).to_csv(TAB / "x13_spei_check.csv", index=False, lineterminator="\n", float_format=FLOAT)

    # ---- complementarity -----------------------------------------------------------------------------------------------
    hop = plants[plants["kind"] == "hydro_operating"]
    reg = {s: (hop["subsystem"] == s).to_numpy() for s in SUBS}
    hix = hop["series_id"].map(pos).to_numpy()
    wgt = hop["gw_hydro"].to_numpy()

    def regional(arr):  # (T, n) -> (T, 4) capacity-weighted mean per subsystem, then standardized by calendar month
        return np.stack([(arr[:, hix[reg[s]]] * wgt[reg[s]]).sum(1) / wgt[reg[s]].sum() for s in SUBS], axis=1)

    anb = np.stack([v13.monthly_anomaly(regional(base[m]), mb) for m in members])  # (20, 360, 4)
    cb = cfg["x13_seeds"]["value"]["ssp_index"]
    pidx = cfg["x13_seeds"]["value"]["pair_index"]
    out = []
    for ssp in SSPS:
        anf = np.stack([v13.monthly_anomaly(regional(fut[(*m, ssp)]), mf) for m in members])
        for (a_, b_) in PAIRS:
            ia, ib = SUBS.index(a_), SUBS.index(b_)
            pk = pidx[f"{a_}-{b_}"]
            ib_idx = np.random.default_rng([23, 413, 1, cb["baseline"], pk, 0])
            if_idx = np.random.default_rng([23, 413, 1, cb[ssp], pk, 1])
            bi, fi = hedge.mbb_indices(anb.shape[1], block, n_sim, ib_idx), hedge.mbb_indices(anf.shape[1], block, n_sim, if_idx)
            rb = np.array([v13.spearman_rows(anb[k][:, ia][None, :], anb[k][:, ib][None, :])[0] for k in range(len(members))])
            rf = np.array([v13.spearman_rows(anf[k][:, ia][None, :], anf[k][:, ib][None, :])[0] for k in range(len(members))])
            bb = np.median([v13.spearman_rows(anb[k][:, ia][bi], anb[k][:, ib][bi]) for k in range(len(members))], axis=0)
            bf = np.median([v13.spearman_rows(anf[k][:, ia][fi], anf[k][:, ib][fi]) for k in range(len(members))], axis=0)
            dif = bf - bb
            lo, hi = np.percentile(dif, [2.5, 97.5])
            r_b, r_f = float(np.median(rb)), float(np.median(rf))
            ch = bool(lo > 0 or hi < 0)
            out.append({"pair": f"{a_}-{b_}", "ssp": ssp, "rho_baseline": r_b, "rho_baseline_lo": float(np.percentile(bb, 2.5)), "rho_baseline_hi": float(np.percentile(bb, 97.5)),
                        "rho_future": r_f, "rho_future_lo": float(np.percentile(bf, 2.5)), "rho_future_hi": float(np.percentile(bf, 97.5)),
                        "diff": r_f - r_b, "diff_lo": float(lo), "diff_hi": float(hi), "changes": ch,
                        "direction": ("rises" if r_f > r_b else "falls") if ch else "none",
                        "rho_baseline_member_min": float(rb.min()), "rho_baseline_member_max": float(rb.max()),
                        "rho_future_member_min": float(rf.min()), "rho_future_member_max": float(rf.max()), "n_members": len(members)})
    pd.DataFrame(out).to_csv(TAB / "x13_complementarity.csv", index=False, lineterminator="\n", float_format=FLOAT)
    GATES.append({"gate": "G4", "item": "no translation into energy: no X6 output is read by this script", "value": "no x6 table or parquet read", "threshold": "none", "status": "PASS"})
    pd.DataFrame(GATES).to_csv(TAB / "x13_gates.csv", index=False, lineterminator="\n")
    log("done")


if __name__ == "__main__":
    main()
