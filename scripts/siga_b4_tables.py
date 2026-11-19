"""B4 reference tables of the GEM fleet and the ANEEL SIGA (AUDIT_GEM_SIGA), derived from the stored raw snapshots (D200 E13).

Writes data/processed/validation/gem_siga_{gem_totals_by_source_status, siga_totals_by_source_phase,
siga_totals_ute_by_fuel_phase}.csv from (a) the GEM Integrated Power Tracker file and (b) the ANEEL SIGA snapshot
of 2026-11-12 kept in raw/validation/aneel_siga (sha256 registered in config/sources.yaml, verified before use;
the live SIGA file changes daily and is never re-downloaded here). Independent of x9_fleet_validation.py, which only
compares the fleet against these tables.
"""

import re
from pathlib import Path

import pandas as pd

from craei.acquire.verify import verify_registered
from craei.config import load_paths
from craei.hazards import x9
from craei.inventory import plants as P


def num(s):
    return pd.to_numeric(s.astype(str).str.replace(",", ".", regex=False), errors="coerce")


def snapshot_date(raw: Path) -> str:
    txt = (raw / "validation" / "aneel_siga" / "DOWNLOAD_DATE.txt").read_text(encoding="utf-8")
    return re.search(r"\d{4}-\d{2}-\d{2}", txt).group(0)


def load_siga(csv: Path) -> pd.DataFrame:
    d = pd.read_csv(csv, sep=";", encoding="utf-8", dtype=str)
    d["fisc"] = num(d["MdaPotenciaFiscalizadaKw"]) / 1000.0
    d["out"] = num(d["MdaPotenciaOutorgadaKw"]) / 1000.0
    d["fonte"] = [x9.classify_siga(t, o) for t, o in zip(d["SigTipoGeracao"], d["DscOrigemCombustivel"])]
    phase = {"Operação": "operacao", "Construção": "construcao", "Construção não iniciada": "outorgada_nao_iniciada"}
    d["fase"] = d["DscFaseUsina"].map(phase)
    return d


def tables(gem: pd.DataFrame, siga: pd.DataFrame, gem_date: str, siga_date: str):
    g = gem[gem["Country/area"] == "Brazil"].copy()
    g["fonte"] = g["Type"].map(x9.classify_gem)
    g = g[g["fonte"].notna()]
    t1 = g.groupby(["fonte", "Status"]).agg(n=("GEM unit/phase ID", "nunique"), mw=("Capacity (MW)", "sum")).reset_index()
    t1["snapshot"] = gem_date
    s2 = siga[siga["fonte"].notna() & siga["fase"].notna()]
    t2 = s2.groupby(["fonte", "fase"]).agg(n=("CodCEG", "count"), fiscalizada_mw=("fisc", "sum"), outorgada_mw=("out", "sum")).reset_index()
    t2["snapshot"] = siga_date
    u = siga[(siga["SigTipoGeracao"] == "UTE") & siga["fase"].notna()]
    t3 = u.groupby(["NomFonteCombustivel", "fase"]).agg(n=("CodCEG", "count"), fiscalizada_mw=("fisc", "sum"), outorgada_mw=("out", "sum")).reset_index()
    t3["snapshot"] = siga_date
    return t1, t2, t3


def main():
    paths = load_paths()
    raw, out = Path(paths["raw_dir"]), Path(paths["processed_dir"]) / "validation"
    csv = raw / "validation" / "aneel_siga" / "siga-empreendimentos-geracao-diario.csv"
    verify_registered("aneel_siga", csv)
    gem_file = next(Path(paths["gem_file"]).parent.glob("gem_global*.xlsx"))
    gem_date = re.search(r"\{(\d{4})(\d{2})(\d{2})\}", gem_file.name)
    gem_date = "-".join(gem_date.groups())
    t1, t2, t3 = tables(P.load_gem(gem_file), load_siga(csv), gem_date, snapshot_date(raw))
    out.mkdir(parents=True, exist_ok=True)
    for name, t in (("gem_totals_by_source_status", t1), ("siga_totals_by_source_phase", t2), ("siga_totals_ute_by_fuel_phase", t3)):
        t.to_csv(out / f"gem_siga_{name}.csv", index=False, lineterminator="\r\n")
        print(f"written gem_siga_{name}.csv ({len(t)} rows)")


if __name__ == "__main__":
    main()
