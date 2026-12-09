"""Review blocks D4 and D5 (command 72, D229): runoff-change classes with limited change separated from model disagreement, agreement among
GCMs (>= 4 of 5) and among water models (>= 3 of 4), threshold grid, and the SPEI against runoff divergence cases.

Members, windows, fleets and plant tables are the X13's (scripts/x13_runoff_change.py, D214): qtot of the 20 members (4 water models x 5
GCMs), change of the 2041-2070 mean against 1985-2014, frequency of months below the baseline P10 and above the P90 of the same calendar
month. Grid: change threshold 5/10/20%, members with the sign 12/14/16 (rule 'members'), variability factor 1.25/1.5/2; rules members, gcm
and ghm. Gate: the default cell (members, 10, 14, 1.5) reproduces the GW of wetter, drier and more_variable of x13_subsystem_gw.csv.
D5: plants whose SPEI-12 sign (x13_spei_check definition) differs from the runoff class, and the strong SPEI signal (>= 4 of 5 GCMs) on
a series that the runoff leaves limited or in disagreement. Writes d4_runoff_classes.csv, d5_divergence_cases.csv, d5_divergence_summary.csv.
"""

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import x13_runoff_change as x13  # noqa: E402

from craei.config import load_params, load_paths  # noqa: E402
from craei.hazards import x13 as v13  # noqa: E402
from craei.review import runoff_classes as rc  # noqa: E402
from craei.review.tables import write_review_table  # noqa: E402

FLEETS = {"hydro_operating": ("kind", "hydro_operating", "gw_hydro"), "hydro_planned": ("kind", "hydro_planned", "gw_hydro"),
          "thermal_primary": ("kind", "thermal", "gw_thermal_primary"), "thermal_secondary": ("kind", "thermal", "gw_thermal_secondary")}


def main():
    paths, prm = load_paths(), load_params()
    cfg = prm["review_d4_d5_runoff"]["value"]
    proc, x_dir, tab = Path(paths["processed_dir"]), Path(paths["x_dir"]), Path(paths["outputs_tables_dir"])
    plants = x13.plant_tables(proc, tab)
    hyd = sorted(plants.loc[plants["kind"].str.startswith("hydro"), "series_id"].unique())
    cells = sorted(plants.loc[plants["kind"] == "thermal", "series_id"].unique())
    ids = sorted(set(hyd + cells))
    pos = {s: i for i, s in enumerate(ids)}
    base, fut, mb, mf = x13.load_runoff(x_dir, ids)
    members = [(wm, g) for wm in x13.WATER_MODELS for g in x13.GCMS]
    wm_of, gcm_of = rc.member_groups(len(x13.WATER_MODELS), len(x13.GCMS))
    p10 = {m: v13.calendar_quantile(base[m], mb, 0.10) for m in members}
    p90 = {m: v13.calendar_quantile(base[m], mb, 0.90) for m in members}
    fb = {m: v13.tail_frequencies(base[m], mb, p10[m], p90[m]) for m in members}
    meta = {}
    for ssp in x13.SSPS:
        ch = np.full((len(members), len(ids)), np.nan)
        ml, mh = np.full_like(ch, np.nan), np.full_like(ch, np.nan)
        for k, m in enumerate(members):
            bm, fm = base[m], fut[(*m, ssp)]
            ch[k] = 100.0 * (fm.mean(0) / bm.mean(0) - 1.0)
            fl, fh = v13.tail_frequencies(fm, mf, p10[m], p90[m])
            ml[k] = np.where(fb[m][0] > 0, fl / np.where(fb[m][0] > 0, fb[m][0], 1), np.nan)
            mh[k] = np.where(fb[m][1] > 0, fh / np.where(fb[m][1] > 0, fb[m][1], 1), np.nan)
        meta[ssp] = (ch, ml, mh)

    rows = []
    for pct, ms, vf in itertools.product(cfg["change_pct"], cfg["min_sign_members"], cfg["variability_factor"]):
        for ssp in x13.SSPS:
            ch, ml, mh = meta[ssp]
            c = rc.classify_extended(ch, ml, mh, wm_of, gcm_of, float(pct), int(ms), float(vf), int(cfg["gcm_agreement_min"]), int(cfg["ghm_agreement_min"]))
            for rule in cfg["rules"]:
                if rule != "members" and ms != cfg["min_sign_members"][0]:
                    continue  # only the members rule depends on the number of members
                for fname, (kc, kv, gcol) in FLEETS.items():
                    fp = plants[(plants[kc] == kv) & (plants[gcol].fillna(0) > 0)]
                    ix = fp["series_id"].map(pos).to_numpy()
                    w = fp[gcol].to_numpy()
                    for sub in cfg["subsystems"]:
                        sel = np.ones(len(fp), bool) if sub == "ALL" else (fp["subsystem"] == sub).to_numpy()
                        for cname in cfg["classes"]:
                            flag = c["more_variable"][ix][sel] if cname == "more_variable" else c[rule][cname][ix][sel]
                            rows.append({"rule": rule, "change_pct": pct, "min_sign_members": ms if rule == "members" else np.nan, "variability_factor": vf,
                                         "fleet": fname, "ssp": ssp, "subsystem": sub, "class": cname, "n_plants": int(flag.sum()),
                                         "gw": float(w[sel][flag].sum()), "gw_total": float(w[sel].sum())})
    d4 = pd.DataFrame(rows)
    # the rows of `more_variable` do not depend on the rule: keep one copy (rule 'members') and label the rest
    d4 = d4[~((d4["class"] == "more_variable") & (d4["rule"] != "members"))].reset_index(drop=True)

    # gate against x13_subsystem_gw.csv
    ref = pd.read_csv(tab / "x13_subsystem_gw.csv")
    err = 0.0
    dflt = d4[(d4["rule"] == "members") & (d4["change_pct"] == 10) & (d4["min_sign_members"] == 14) & (d4["variability_factor"] == 1.5)]
    for _, r in dflt.iterrows():
        if r["class"] not in ("wetter", "drier", "more_variable"):
            continue
        q = ref[(ref["fleet"] == r["fleet"]) & (ref["ssp"] == r["ssp"]) & (ref["subsystem"] == r["subsystem"]) & (ref["class"] == r["class"])]
        err = max(err, abs(float(q["gw"].iloc[0]) - r["gw"]))
    assert err < 1e-6, err
    print(f"gate OK: the default cell reproduces x13_subsystem_gw.csv (max diff {err:.1e} GW)")

    # D5
    sb, sf = x13.load_spei(proc, ids)
    d5 = []
    for ssp in x13.SSPS:
        dl = []
        for g in x13.GCMS:
            wb, db_ = x13.tail_nan(sb[g], 1.5, True), x13.tail_nan(sb[g], -1.5, False)
            wf, df_ = x13.tail_nan(sf[(g, ssp)], 1.5, True), x13.tail_nan(sf[(g, ssp)], -1.5, False)
            dl.append((wf - df_) - (wb - db_))
        dl = np.array(dl)
        spei_delta, n_pos, n_neg = np.median(dl, 0), (dl > 0).sum(0), (dl < 0).sum(0)
        ch, ml, mh = meta[ssp]
        c = rc.classify_extended(ch, ml, mh, wm_of, gcm_of, 10.0, 14, 1.5, 4, 3)["members"]
        for fname, (kc, kv, gcol) in FLEETS.items():
            fp = plants[(plants[kc] == kv) & (plants[gcol].fillna(0) > 0)]
            ix = fp["series_id"].map(pos).to_numpy()
            rcl = np.select([c["wetter"][ix], c["drier"][ix], c["model_disagreement"][ix], c["limited_change"][ix]],
                            ["wetter", "drier", "model_disagreement", "limited_change"], default="below_min")
            ssign = np.sign(spei_delta[ix]).astype(int)
            strong = np.where(ssign > 0, n_pos[ix] >= 4, np.where(ssign < 0, n_neg[ix] >= 4, False))
            case = np.select([(rcl == "wetter") & (ssign < 0), (rcl == "drier") & (ssign > 0),
                              np.isin(rcl, ["limited_change", "model_disagreement"]) & strong & (ssign < 0),
                              np.isin(rcl, ["limited_change", "model_disagreement"]) & strong & (ssign > 0)],
                             ["runoff_wetter_spei_drier", "runoff_drier_spei_wetter", "runoff_unresolved_spei_drier_strong",
                              "runoff_unresolved_spei_wetter_strong"], default="consistent_or_both_weak")
            d = pd.DataFrame({"fleet": fname, "ssp": ssp, "plant_uid": fp["plant_uid"].to_numpy(), "plant_name": fp["plant_name"].to_numpy(),
                              "subsystem": fp["subsystem"].to_numpy(), "gw": fp[gcol].to_numpy(), "runoff_class": rcl,
                              "runoff_median_change_pct": c_med(ch, ix), "n_members_positive": (ch[:, ix] > 0).sum(0), "spei_delta_median": spei_delta[ix],
                              "spei_gcms_positive": n_pos[ix], "spei_gcms_negative": n_neg[ix], "case": case})
            d5.append(d)
    d5 = pd.concat(d5, ignore_index=True)
    cases = d5[d5["case"] != "consistent_or_both_weak"].reset_index(drop=True)
    summ = d5.groupby(["fleet", "ssp", "case"], as_index=False).agg(n_plants=("plant_uid", "size"), gw=("gw", "sum"))
    tot = d5.groupby(["fleet", "ssp"])["gw"].sum().rename("gw_fleet").reset_index()
    summ = summ.merge(tot, on=["fleet", "ssp"])
    summ["share_gw_pct"] = 100 * summ["gw"] / summ["gw_fleet"]
    write_review_table(d4, "d4_runoff_classes", paths)
    write_review_table(cases, "d5_divergence_cases", paths)
    write_review_table(summ, "d5_divergence_summary", paths)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    show = d4[(d4["fleet"] == "hydro_operating") & (d4["subsystem"] == "ALL") & (d4["ssp"] == "ssp370") & (d4["variability_factor"] == 1.5)
              & (d4["min_sign_members"].fillna(14) == 14) & (d4["class"] != "more_variable")]
    print(show.pivot_table(index=["rule", "change_pct"], columns="class", values="gw").round(1).to_string())
    print(summ[(summ["fleet"] == "hydro_operating") & (summ["ssp"] == "ssp370")].round(2).to_string(index=False))


def c_med(ch, ix):
    return np.nanmedian(ch[:, ix], axis=0)


if __name__ == "__main__":
    main()
