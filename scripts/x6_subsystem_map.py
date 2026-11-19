"""X6 preparation: official plant-to-subsystem map of the hydro pool from the ONS capacity file (D184 A3, A4).

Reads `<raw_dir>/validation/ons_capacidade/CAPACIDADE_GERACAO.parquet` (adopted in D186, with SOURCE.json; identical in sha256
to the manual file of `../data/raw/ons`, `docs/extension/X6_PREP_REPORT.md`) and the 196 operating hydro plants of the E1 population (Itaipu b, 103.450 GW).
Writes to `outputs_tables_dir`: x6_subsystem_map.csv (one row per plant), x6_map_summary.csv, x6_subsystem_totals.csv,
x6_itaipu_a4.csv, x6_uncertain_assignments.csv, x6_ons_unmatched.csv. Stops with exit 1 if the matched capacity is
below 90% of the pool (A3). Not a pipeline phase: the map enters one in the X6 construction command.
"""

import sys
from pathlib import Path

import geopandas as gpd
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_populations as pops  # noqa: E402
from w3h_state_coexposure import load_macro_map  # noqa: E402

from craei.config import geo_gpkg, load_paths  # noqa: E402
from craei.geo.state_assignment import add_macro_region, assign_state  # noqa: E402
from craei.inventory import ons_map as M  # noqa: E402

POOL_GW = 103.450  # pool of E1 (D177), used for the A3 threshold
MIN_SHARE = 0.90
# the four uncertain assignments of docs/extension/X6_X7_AUDIT.md (18.870 GW)
UNCERTAIN = {
    "Itaipu": ["Itaipu hydroelectric plant"],
    "Madeira": ["Jirau hydroelectric plant", "Santo Antônio hydroelectric plant (Rondônia)"],
    "Teles Pires": ["Teles Pires hydroelectric plant"],
    "Tocantins": ["Estreito hydroelectric plant (Rio Tocantins)", "Luís Eduardo Magalhães hydroelectric plant",
                  "Peixe Angical hydroelectric plant", "São Salvador hydroelectric plant"],
}


def load_pool(proc: Path) -> pd.DataFrame:
    p = pops.load_populations(proc)["hydro"]
    pl = pd.read_parquet(proc / "plants.parquet", columns=["plant_uid", "plant_name", "lat", "lon"])
    h = p.merge(pl, on="plant_uid")
    admin1 = gpd.read_file(geo_gpkg(), layer="brazil_admin1")
    a = assign_state(h, admin1)
    return add_macro_region(a, load_macro_map(), postal_col="state_postal")


def main() -> int:
    paths = load_paths()
    tdir = Path(paths["outputs_tables_dir"])
    proc = Path(paths["processed_dir"])
    ons = pd.read_parquet(Path(paths["raw_dir"]) / "validation" / "ons_capacidade" / "CAPACIDADE_GERACAO.parquet")
    op = M.ons_plants(ons)
    pool = load_pool(proc)
    t = M.build_map(pool, op)
    t["changes_vs_macro"] = t["matched"] & (t["id_subsistema"] != t["macro_subsystem"])
    cols = ["plant_uid", "plant_name", "gw", "state_postal", "macro_region", "macro_subsystem", "id_subsistema", "method", "confidence",
            "matched", "sensitivity_exclude", "changes_vs_macro", "ons_plant", "ons_ceg", "ons_uf", "ons_subsystem", "ons_mw", "cap_ratio", "similarity"]
    t = t.sort_values("gw", ascending=False)[cols]
    t.to_csv(tdir / "x6_subsystem_map.csv", index=False, lineterminator="\n", float_format="%.6f")

    tot = float(t["gw"].sum())
    matched = float(t.loc[t["matched"], "gw"].sum())
    ita = t["method"] == "itaipu_ons_60hz_D186"
    rows = [{"kind": "pool", "key": "plants", "n": len(t), "gw": tot}, {"kind": "pool", "key": "gw_threshold_90pct", "n": 0, "gw": MIN_SHARE * POOL_GW},
            {"kind": "matched", "key": "all (Itaipu counted by name)", "n": int(t["matched"].sum()), "gw": matched},
            {"kind": "matched", "key": "without Itaipu", "n": int((t["matched"] & ~ita).sum()), "gw": float(t.loc[t["matched"] & ~ita, "gw"].sum())},
            {"kind": "unmatched", "key": "macro-region fallback", "n": int((~t["matched"]).sum()), "gw": float(t.loc[~t["matched"], "gw"].sum())}]
    for k, g in t.groupby("method"):
        rows.append({"kind": "method", "key": k, "n": len(g), "gw": float(g["gw"].sum())})
    ch = t[t["changes_vs_macro"]]
    rows.append({"kind": "changes_vs_macro", "key": "all", "n": len(ch), "gw": float(ch["gw"].sum())})
    for (a, b), g in ch.groupby(["macro_subsystem", "id_subsistema"]):
        rows.append({"kind": "changes_vs_macro", "key": f"{a}->{b}", "n": len(g), "gw": float(g["gw"].sum())})
    pd.DataFrame(rows).to_csv(tdir / "x6_map_summary.csv", index=False, lineterminator="\n", float_format="%.6f")

    tt = pd.DataFrame({"gw_macro_region": t.groupby("macro_subsystem")["gw"].sum(), "gw_ons_map": t.groupby("id_subsistema")["gw"].sum()}).fillna(0.0)
    tt["diff_gw"] = tt["gw_ons_map"] - tt["gw_macro_region"]
    tt.rename_axis("id_subsistema").reset_index().to_csv(tdir / "x6_subsystem_totals.csv", index=False, lineterminator="\n", float_format="%.6f")

    # Itaipu (A4): pool capacity, ONS rows, difference; nothing decided
    io = ons[ons["nom_usina"].str.contains("ITAIPU", na=False)]
    ir = [{"item": "pool plant (Itaipu b)", "id_subsistema": t.loc[ita, "id_subsistema"].iloc[0], "gw": float(t.loc[ita, "gw"].sum()), "note": "primary: SE from the ONS 60 Hz record (D186, O66, author verdict, tier 3)"}]
    for (sub, usina, est), g in io.groupby(["id_subsistema", "nom_usina", "id_estado"]):
        ir.append({"item": f"ONS {usina.strip()} ({est.strip()})", "id_subsistema": sub.strip(), "gw": float(g["val_potenciaefetiva"].sum()) / 1000, "note": f"{len(g)} units"})
    ons_60 = float(io[io["id_subsistema"].str.strip() == "SE"]["val_potenciaefetiva"].sum()) / 1000
    ons_py = float(io[io["id_subsistema"].str.strip() == "PY"]["val_potenciaefetiva"].sum()) / 1000
    ir += [{"item": "ONS total Itaipu (SE + PY)", "id_subsistema": "SE+PY", "gw": ons_60 + ons_py, "note": "the PY record (Paraguayan half) is outside any subsystem (D186)"},
           {"item": "difference ONS SE (60 Hz) minus pool", "id_subsistema": "SE", "gw": ons_60 - float(t.loc[ita, "gw"].sum()), "note": ""},
           {"item": "sensitivity without Itaipu", "id_subsistema": "", "gw": -float(t.loc[ita, "gw"].sum()), "note": "Itaipu excluded from the pool (D186, O66)"}]
    pd.DataFrame(ir).to_csv(tdir / "x6_itaipu_a4.csv", index=False, lineterminator="\n", float_format="%.6f")

    nm = t.assign(nk=t["plant_name"].map(M.normalise)).set_index("nk")
    ur = []
    for grp, names in UNCERTAIN.items():
        for nme in names:
            r = nm.loc[M.normalise(nme)]
            ur.append({"group": grp, "plant_name": r["plant_name"], "gw": r["gw"], "macro_subsystem": r["macro_subsystem"], "ons_subsystem": r["ons_subsystem"],
                       "id_subsistema": r["id_subsistema"], "method": r["method"], "ons_plant": r["ons_plant"], "changes_vs_macro": bool(r["changes_vs_macro"])})
    u = pd.DataFrame(ur)
    u.to_csv(tdir / "x6_uncertain_assignments.csv", index=False, lineterminator="\n", float_format="%.6f")

    used = set(k for k in ons_pids_used(t, op))
    un = op[~op["pid"].isin(used)][["nom_usina", "ceg", "id_estado", "id_subsistema", "units", "mw"]].sort_values("mw", ascending=False)
    un["gw"] = un["mw"] / 1000
    un.drop(columns="mw").to_csv(tdir / "x6_ons_unmatched.csv", index=False, lineterminator="\n", float_format="%.6f")

    print(f"pool {len(t)} plants, {tot:.3f} GW; matched {matched:.3f} GW ({100 * matched / tot:.1f}%); fallback {tot - matched:.3f} GW; "
          f"changes vs macro-region {ch['gw'].sum():.3f} GW")
    if matched < MIN_SHARE * POOL_GW:
        print(f"STOP: matched {matched:.3f} GW is below {MIN_SHARE:.0%} of {POOL_GW} GW (A3)")
        return 1
    return 0


def ons_pids_used(t, op):
    """ONS plant ids behind the matched rows (by name and capacity as stored in the map)."""
    names = set()
    for s in t["ons_plant"].dropna():
        names.update(s.split(" + "))
    return op[op["nom_usina"].isin(names)]["pid"].tolist()


if __name__ == "__main__":
    sys.exit(main())
