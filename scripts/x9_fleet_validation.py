"""X9 S2: validation of the GEM fleet against ANEEL SIGA, EPE and ONS (D198, docs/extension/X9_PRERUN.txt).

Step 1 (gate G1): the tables of the B4 (AUDIT_GEM_SIGA, `data/processed/validation/gem_siga_*.csv`) are recomputed from the raw GEM tracker and the
ANEEL SIGA snapshot and compared with the published values before any other source is read. Step 2: the fleet of the pipeline (operating, after the
fleet overrides of D172, Itaipu b) and the raw GEM of the B4 are compared with ANEEL, with the EPE (BEN 2026, base year 2025, and BEN 2025, base year
2024; numbers read from the PDFs acquired by code and checked in their text) and with the ONS (CAPACIDADE_GERACAO, units without a deactivation date):
hydro, total thermal, thermal by fuel and, for the ONS, by subsystem. Differences above 5% of the reference are flagged (premise of the author, tier 3,
no power of decision). Writes x9_fleet_validation and x9_validation_sanity.
"""

import json
import re
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from craei.config import load_params, load_paths
from craei.geo.state_assignment import assign_state
from craei.hazards import x9
from craei.inventory import plants as P

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e1_populations as pops  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
GEM_DATE = "2026-08-09"
ITAIPU_BRAZIL_MW = 7000.0
EPE_PAGES = {"ben2026_base2025": ("BEN_Sintese_2026_PT.pdf", 51, ["110.237", "49.252", "260.979", "34.707", "64.793"], "2026-08-03"),
             "ben2025_base2024": ("BEN_2025_Relatorio_Final.pdf", 176, ["109.864", "46.239", "200.202", "29.533", "12.576"], "2025-07-21")}
FUEL_ANEEL = {"Gás Natural": "gas", "Carvão Mineral": "coal", "Óleo Diesel": "oil", "Óleo Combustível": "oil"}
FUEL_ONS = {"GÁS": "gas", "CARVÃO": "coal", "ÓLEO DIESEL": "oil", "ÓLEO COMBUSTÍVEL": "oil", "BIOMASSA": "biomass", "NUCLEAR": "nuclear"}
FUEL_CRAEI = {"gas": "gas", "coal": "coal", "oil": "oil", "bioenergy": "biomass", "nuclear": "nuclear", "multi_fuel": "multi_fuel"}


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def check_prerun(params):
    txt = (REPO / "docs" / "extension" / "X9_PRERUN.txt").read_text(encoding="utf-8")
    rec = re.search(r"\n([0-9a-f]{64})\n", txt)
    if rec is None or rec.group(1) != x9.prerun_digest(params):
        raise SystemExit("X9_PRERUN.txt digest differs from the x9_* settings in params.yaml: stop (G6)")
    log(f"G6 digest {rec.group(1)[:16]}... equals the recomputed one")


def num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", ".", regex=False), errors="coerce")


def load_siga(raw):
    d = pd.read_csv(raw / "validation" / "aneel_siga" / "siga-empreendimentos-geracao-diario.csv", sep=";", encoding="utf-8", dtype=str)
    d["fisc"] = num(d["MdaPotenciaFiscalizadaKw"]) / 1000.0
    d["out"] = num(d["MdaPotenciaOutorgadaKw"]) / 1000.0
    d["fonte"] = [x9.classify_siga(t, o) for t, o in zip(d["SigTipoGeracao"], d["DscOrigemCombustivel"])]
    phase = {"Operação": "operacao", "Construção": "construcao", "Construção não iniciada": "outorgada_nao_iniciada"}
    d["fase"] = d["DscFaseUsina"].map(phase)
    return d


def b4_reproduction(gem, siga, diag, san):
    """Gate G1: the B4 tables recomputed and compared row by row (counts exactly, MW to 1e-6)."""
    g = gem[gem["Country/area"] == "Brazil"].copy()
    g["fonte"] = g["Type"].map(x9.classify_gem)
    g = g[g["fonte"].notna()]
    mine = g.groupby(["fonte", "Status"]).agg(n=("GEM unit/phase ID", "nunique"), mw=("Capacity (MW)", "sum")).reset_index()
    pub = pd.read_csv(diag / "gem_siga_gem_totals_by_source_status.csv").replace({"fonte": {"hydro": "hydro"}})
    m = pub.merge(mine, left_on=["fonte", "Status"], right_on=["fonte", "Status"], how="outer", suffixes=("_pub", "_mine"), indicator=True)
    bad = int((m["_merge"] != "both").sum() + (m["n_pub"] != m["n_mine"]).sum() + ((m["mw_pub"] - m["mw_mine"]).abs() > 1e-6).sum())
    san.append({"item": "g1_b4_gem_by_source_status", "value": bad, "detail": f"rows compared {len(m)}; rows differing from gem_siga_gem_totals_by_source_status.csv"})
    s2 = siga[siga["fonte"].notna() & siga["fase"].notna()]
    mine = s2.groupby(["fonte", "fase"]).agg(n=("CodCEG", "count"), fis=("fisc", "sum"), out=("out", "sum")).reset_index()
    pub = pd.read_csv(diag / "gem_siga_siga_totals_by_source_phase.csv")
    m = pub.merge(mine, left_on=["fonte", "fase"], right_on=["fonte", "fase"], how="outer", suffixes=("_pub", "_mine"), indicator=True)
    bad = int((m["_merge"] != "both").sum() + (m["n_pub"] != m["n_mine"]).sum() + ((m["fiscalizada_mw"] - m["fis"]).abs() > 1e-6).sum()
              + ((m["outorgada_mw"] - m["out"]).abs() > 1e-6).sum())
    san.append({"item": "g1_b4_siga_by_source_phase", "value": bad, "detail": f"rows compared {len(m)}; rows differing from gem_siga_siga_totals_by_source_phase.csv"})
    u = siga[(siga["SigTipoGeracao"] == "UTE") & siga["fase"].notna()]
    mine = u.groupby(["NomFonteCombustivel", "fase"]).agg(n=("CodCEG", "count"), fis=("fisc", "sum"), out=("out", "sum")).reset_index()
    pub = pd.read_csv(diag / "gem_siga_siga_totals_ute_by_fuel_phase.csv")
    m = pub.merge(mine, on=["NomFonteCombustivel", "fase"], how="outer", suffixes=("_pub", "_mine"), indicator=True)
    bad = int((m["_merge"] != "both").sum() + (m["n_pub"] != m["n_mine"]).sum() + ((m["fiscalizada_mw"] - m["fis"]).abs() > 1e-6).sum()
              + ((m["outorgada_mw"] - m["out"]).abs() > 1e-6).sum())
    san.append({"item": "g1_b4_siga_ute_by_fuel_phase", "value": bad, "detail": f"rows compared {len(m)}; rows differing from gem_siga_siga_totals_ute_by_fuel_phase.csv"})
    # B4 section 4: GEM operating (Itaipu at 7,000 MW) against SIGA operation, by type, derived from the published tables and recomputed
    pg = pd.read_csv(diag / "gem_siga_gem_totals_by_source_status.csv")
    ps = pd.read_csv(diag / "gem_siga_siga_totals_by_source_phase.csv")
    rows = {"hydro": (["hydro"], ["UHE", "PCH", "CGH"], -ITAIPU_BRAZIL_MW), "thermal": (["UTE fóssil", "UTE biomassa", "UTN"], ["UTE fóssil", "UTE biomassa", "UTN"], 0.0)}
    for k, (gk, sk, adj) in rows.items():
        a = pg[(pg["Status"] == "operating") & pg["fonte"].isin(gk)]["mw"].sum() + adj
        b = ps[(ps["fase"] == "operacao") & ps["fonte"].isin(sk)]["fiscalizada_mw"].sum()
        gm = g[(g["Status"] == "operating") & g["fonte"].isin(gk)]["Capacity (MW)"].sum() + adj
        sm = s2[(s2["fase"] == "operacao") & s2["fonte"].isin(sk)]["fisc"].sum()
        san.append({"item": f"g1_b4_section4_{k}", "value": float(max(abs(a - gm), abs(b - sm))),
                    "detail": f"GEM {gm:.1f} MW (Itaipu 7,000) against SIGA {sm:.1f} MW; max abs difference between the published and the recomputed values"})
    return g, s2


def epe_reference(epe_dir, ref, san):
    """EPE numbers of params.yaml, each checked in the text of the PDF page it comes from (the source is the PDF, not the YAML)."""
    import pypdf
    out = {}
    for key, (fname, page, tokens, modified) in EPE_PAGES.items():
        text = pypdf.PdfReader(str(epe_dir / fname)).pages[page - 1].extract_text() or ""
        miss = [t for t in tokens if t not in text]
        san.append({"item": f"epe_numbers_in_pdf|{key}", "value": len(miss), "detail": f"{fname} PDF page {page}: numbers not found in the text {miss}"})
        out[key] = {k: float(v) for k, v in ref["epe_reference_mw"][key].items()}
        out[key]["_modified"] = modified
    return out


def ons_capacity(raw, san):
    d = raw / "validation" / "ons_capacidade"
    o = pd.read_parquet(d / "CAPACIDADE_GERACAO.parquet")
    rec = json.loads((d / "SOURCE.json").read_text(encoding="utf-8"))["files"]["CAPACIDADE_GERACAO.parquet"]
    o = o[o["dat_desativacao"].isna() & (o["nom_subsistema"].str.strip() != "PARAGUAI")].copy()
    o["sub"] = o["id_subsistema"].str.strip()
    o["tipo"] = o["nom_tipousina"].str.strip()
    o["fuel"] = o["nom_combustivel"].str.strip().map(FUEL_ONS)
    o.loc[o["nom_combustivel"].str.contains("MULTI", na=False), "fuel"] = "multi_fuel"
    o.loc[o["tipo"].str.startswith("T") & o["fuel"].isna(), "fuel"] = "other_thermal"
    o["mw"] = o["val_potenciaefetiva"].astype(float)
    san.append({"item": "ons_units_in_operation", "value": int(len(o)), "detail": "units without deactivation date, Paraguay side excluded"})
    from email.utils import parsedate_to_datetime
    return o, parsedate_to_datetime(rec["last_modified"]).date().isoformat(), rec["accessed_utc"]


def craei_fleet(proc, san):
    hydro = pops.load_populations(proc)["hydro"]
    pl = pd.read_parquet(proc / "plants.parquet", columns=["plant_uid", "lat", "lon"])
    u = pd.read_parquet(proc / "plant_units.parquet")
    u = u[(u["country"] == "BRA") & (u["fleet"] == "operating") & u["tech_class"].str.startswith("thermal")].copy()
    u["fuel"] = u["fuel_class"].map(FUEL_CRAEI)
    u = u.merge(pl, on="plant_uid", how="left")
    san.append({"item": "craei_thermal_units_without_coordinates", "value": int(u["lat"].isna().sum()), "detail": "operating thermal units of the pipeline"})
    return hydro, u


def main():
    paths, params = load_paths(), load_params()
    check_prerun(params)
    cfg = params["x9_validation"]["value"]
    raw, tab = Path(paths["raw_dir"]), Path(paths["outputs_tables_dir"])
    proc, epe_dir = Path(paths["processed_dir"]), Path(paths["epe_reference_dir"])  # pre-acquired input, declared in pipeline.yaml (D200 E36)
    diag = proc / "validation"  # D200: the three gem_siga_* reference tables (B4), pinned inputs
    san = []
    gem = P.load_gem(next(Path(paths["gem_file"]).parent.glob("gem_global*.xlsx")))
    siga = load_siga(raw)
    gem_b, siga_b = b4_reproduction(gem, siga, diag, san)
    log("G1: B4 tables recomputed")
    flag = float(cfg["flag_pct"])
    recs = []

    def add(kind, fleet_src, ref, sub, cat, fleet_mw, ref_mw, fdate, rdate, note=""):
        d, f = x9.flag_difference(fleet_mw, ref_mw, flag)
        recs.append({"kind": kind, "fleet_source": fleet_src, "reference": ref, "subsystem": sub, "category": cat, "fleet_mw": fleet_mw, "reference_mw": ref_mw,
                     "diff_mw": fleet_mw - ref_mw, "diff_pct": d, "flag_gt_5pct": f, "fleet_date": fdate, "reference_date": rdate, "note": note})

    # fleets
    hydro, units = craei_fleet(proc, san)
    cr = {"hydro": float(hydro["capacity_mw"].sum())}
    cr_f = units.groupby("fuel")["capacity_mw"].sum().to_dict()
    gb = gem_b[gem_b["Status"] == "operating"]
    gm = {"hydro": float(gb[gb["fonte"] == "hydro"]["Capacity (MW)"].sum()) - ITAIPU_BRAZIL_MW}
    gem_th = {"gas_oil_coal": float(gb[gb["fonte"] == "UTE fóssil"]["Capacity (MW)"].sum()), "biomass": float(gb[gb["fonte"] == "UTE biomassa"]["Capacity (MW)"].sum()),
              "nuclear": float(gb[gb["fonte"] == "UTN"]["Capacity (MW)"].sum())}

    def fleet_cats(fuels):
        c = {k: float(fuels.get(k, 0.0)) for k in ("gas", "coal", "oil", "multi_fuel", "biomass", "nuclear")}
        c["fossil_total"] = c["gas"] + c["coal"] + c["oil"] + c["multi_fuel"]
        c["thermal_total"] = c["fossil_total"] + c["biomass"] + c["nuclear"]
        c["thermal_ex_nuclear"] = c["thermal_total"] - c["nuclear"]
        return c

    cr_c = fleet_cats(cr_f)
    gem_c = {"fossil_total": gem_th["gas_oil_coal"], "biomass": gem_th["biomass"], "nuclear": gem_th["nuclear"]}
    gem_c["thermal_total"] = sum(gem_c.values())
    gem_c["thermal_ex_nuclear"] = gem_c["thermal_total"] - gem_c["nuclear"]
    fleets = {"craei_fleet": (cr["hydro"], cr_c, GEM_DATE), "gem_raw_b4": (gm["hydro"], gem_c, GEM_DATE)}

    # ANEEL
    op = siga_b[siga_b["fase"] == "operacao"]
    an = {"hydro": float(op[op["fonte"].isin(["UHE", "PCH", "CGH"])]["fisc"].sum())}
    ute = siga[(siga["SigTipoGeracao"] == "UTE") & (siga["fase"] == "operacao")]
    ute = ute.assign(fuel=np.where(ute["DscOrigemCombustivel"].str.lower().str.startswith("f"), ute["NomFonteCombustivel"].map(FUEL_ANEEL).fillna("other_thermal"), "biomass"))
    af = ute.groupby("fuel")["fisc"].sum().to_dict()
    af["nuclear"] = float(op[op["fonte"] == "UTN"]["fisc"].sum())
    an_c = {k: float(af.get(k, 0.0)) for k in ("gas", "coal", "oil", "other_thermal", "biomass", "nuclear")}
    an_c["fossil_total"] = an_c["gas"] + an_c["coal"] + an_c["oil"] + an_c["other_thermal"]
    an_c["thermal_total"] = an_c["fossil_total"] + an_c["biomass"] + an_c["nuclear"]
    an_c["thermal_ex_nuclear"] = an_c["thermal_total"] - an_c["nuclear"]
    siga_date = str(siga["DatGeracaoConjuntoDados"].iloc[0])

    # EPE
    epe = epe_reference(epe_dir, cfg, san)
    # ONS
    ons, ons_mod, ons_acc = ons_capacity(raw, san)
    on_h = float(ons[ons["tipo"].str.startswith("HIDRO")]["mw"].sum())
    ons_f = ons[ons["tipo"].str.startswith("T") | (ons["tipo"] == "NUCLEAR")].groupby("fuel")["mw"].sum().to_dict()
    on_c = {k: float(ons_f.get(k, 0.0)) for k in ("gas", "coal", "oil", "multi_fuel", "other_thermal", "biomass", "nuclear")}
    on_c["fossil_total"] = on_c["gas"] + on_c["coal"] + on_c["oil"] + on_c["multi_fuel"] + on_c["other_thermal"]
    on_c["thermal_total"] = on_c["fossil_total"] + on_c["biomass"] + on_c["nuclear"]
    on_c["thermal_ex_nuclear"] = on_c["thermal_total"] - on_c["nuclear"]

    cats_th = ["thermal_total", "thermal_ex_nuclear", "fossil_total", "gas", "coal", "oil", "multi_fuel", "biomass", "nuclear"]
    for fs, (fh, fc, fdate) in fleets.items():
        add("national", fs, "aneel_siga", "", "hydro", fh, an["hydro"], fdate, siga_date, "SIGA operation, UHE+PCH+CGH, fiscalized power; Itaipu Brazilian part")
        for c in cats_th:
            if c in fc and c in an_c:
                add("national", fs, "aneel_siga", "", c, fc[c], an_c[c], fdate, siga_date, "SIGA operation, fiscalized power; multi-fuel units sit under their main fuel in SIGA")
        add("national", fs, "ons", "", "hydro", fh, on_h, fdate, ons_mod, "ONS units in operation (SIN, effective power); Paraguay side excluded")
        for c in cats_th:
            if c in fc:
                add("national", fs, "ons", "", c, fc[c], on_c.get(c, 0.0), fdate, ons_mod, "ONS covers the units coordinated by the ONS; isolated and small units are outside")
        for key, e in epe.items():
            add("national", fs, f"epe_{key}", "", "hydro", fh, e["hydro"], fdate, e["_modified"], "EPE; Itaipu counted by the equitable split of the border plants")
            if "thermal_total" in fc:
                add("national", fs, f"epe_{key}", "", "thermal_total", fc["thermal_total"], e["thermal"] + e["nuclear"], fdate, e["_modified"],
                    "EPE thermal plus nuclear; no thermal by fuel in the EPE documents acquired")
                add("national", fs, f"epe_{key}", "", "thermal_ex_nuclear", fc["thermal_ex_nuclear"], e["thermal"], fdate, e["_modified"], "EPE thermal (the BEN 2026 includes distributed generation)")
                add("national", fs, f"epe_{key}", "", "nuclear", fc["nuclear"], e["nuclear"], fdate, e["_modified"], "EPE nuclear")

    # subsystem (ONS)
    mp = pd.read_csv(tab / "x6_subsystem_map.csv")
    ch = mp.groupby("id_subsistema")["gw"].sum() * 1000.0
    oh = ons[ons["tipo"].str.startswith("HIDRO")].groupby("sub")["mw"].sum()
    admin = gpd.read_file(Path(paths["data_root"]) / "external" / "geo" / "gadm_brazil.gpkg", layer="brazil_admin1_gadm").rename(columns={"NAME_1": "name"})
    stt = assign_state(units.drop_duplicates("plant_uid")[["plant_uid", "lat", "lon"]].dropna(), admin, "lat", "lon")
    sub_of = ons.groupby(["id_estado", "sub"])["mw"].sum().reset_index().sort_values("mw").drop_duplicates("id_estado", keep="last").set_index("id_estado")["sub"]
    san.append({"item": "thermal_plants_without_ons_subsystem_of_the_state", "value": int((~stt["state_postal"].isin(sub_of.index)).sum()),
                "detail": "state without an ONS unit; the plant is left out of the subsystem comparison"})
    units2 = units.merge(stt[["plant_uid", "state_postal"]], on="plant_uid", how="left")
    units2["sub"] = units2["state_postal"].map(sub_of)
    ot = ons[ons["tipo"].str.startswith("T") | (ons["tipo"] == "NUCLEAR")].groupby("sub")["mw"].sum()
    for s in ["N", "NE", "S", "SE"]:
        add("subsystem", "craei_fleet", "ons", s, "hydro", float(ch.get(s, 0.0)), float(oh.get(s, 0.0)), GEM_DATE, ons_mod, "plant to subsystem map of the X6 (ONS match or macro-region fallback)")
        add("subsystem", "craei_fleet", "ons", s, "thermal_total", float(units2[units2["sub"] == s]["capacity_mw"].sum()), float(ot.get(s, 0.0)), GEM_DATE, ons_mod,
            "subsystem of the plant by the state of its coordinates and the ONS subsystem of that state (majority of the ONS capacity)")
    out = pd.DataFrame(recs)
    out.to_csv(tab / "x9_fleet_validation.csv", index=False, lineterminator="\n", float_format="%.10g")
    san.append({"item": "validation_rows", "value": int(len(out)), "detail": f"flagged above {flag:g}%: {int(out['flag_gt_5pct'].sum())}"})
    san.append({"item": "subsystem_capacity_sums", "value": float(abs(ch.sum() - cr["hydro"])), "detail": "x6 map hydro GW x 1000 minus the pipeline hydro MW (max abs)"})
    pd.DataFrame(san).to_csv(tab / "x9_validation_sanity.csv", index=False, lineterminator="\n", float_format="%.12g")
    log(f"x9_fleet_validation: {len(out)} rows, {int(out['flag_gt_5pct'].sum())} flagged")


if __name__ == "__main__":
    main()
