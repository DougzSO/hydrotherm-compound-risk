"""E5 (D222): capacity and regional distribution of PCH and CGH (ANEEL SIGA) versus the UHEs of the inventory.

SIGA is read from the stored, hash-verified snapshot (never re-downloaded). Regions are the IBGE
macro-regions of `brazil_macroregion_map` (SIGA by `SigUFPrincipal`; inventory plants by point-in-polygon).
"""

import pandas as pd

from craei.hazards.x9 import classify_siga

CLASSES = ("UHE", "PCH", "CGH")


def load_siga_hydro(csv, macro_map: dict) -> pd.DataFrame:
    """Operating UHE, PCH and CGH records of the snapshot with MW (fiscalizada) and macro_region."""
    d = pd.read_csv(csv, sep=";", encoding="utf-8", dtype=str)
    d["mw"] = pd.to_numeric(d["MdaPotenciaFiscalizadaKw"].str.replace(",", ".", regex=False), errors="coerce") / 1000.0
    d["source"] = [classify_siga(t, o) for t, o in zip(d["SigTipoGeracao"], d["DscOrigemCombustivel"])]
    d = d[d["source"].isin(CLASSES) & (d["DscFaseUsina"] == "Operação")].copy()
    d["macro_region"] = d["SigUFPrincipal"].map(macro_map)
    if d["macro_region"].isna().any():
        raise ValueError(f"UF without macro_region: {sorted(d.loc[d['macro_region'].isna(), 'SigUFPrincipal'].unique())}")
    return d


def regional_table(siga: pd.DataFrame, inventory_hydro: pd.DataFrame) -> pd.DataFrame:
    """Per macro-region: count, MW and median MW of SIGA UHE/PCH/CGH, the inventory UHEs, and shares.

    `inventory_hydro` has `macro_region` and `capacity_mw` (operating fleet of the inventory).
    """
    rows = []
    regions = sorted(set(siga["macro_region"]) | set(inventory_hydro["macro_region"])) + ["Brasil"]
    for r in regions:
        s = siga if r == "Brasil" else siga[siga["macro_region"] == r]
        inv = inventory_hydro if r == "Brasil" else inventory_hydro[inventory_hydro["macro_region"] == r]
        row = {"macro_region": r}
        for c in CLASSES:
            x = s[s["source"] == c]["mw"]
            row.update({f"siga_{c}_n": len(x), f"siga_{c}_mw": x.sum(), f"siga_{c}_median_mw": x.median() if len(x) else float("nan")})
        row.update({"inventory_n": len(inv), "inventory_mw": inv["capacity_mw"].sum()})
        small = row["siga_PCH_mw"] + row["siga_CGH_mw"]
        row["small_hydro_mw"] = small
        row["small_share_of_siga_hydro"] = small / (small + row["siga_UHE_mw"]) if (small + row["siga_UHE_mw"]) else float("nan")
        row["inventory_over_siga_UHE"] = row["inventory_mw"] / row["siga_UHE_mw"] if row["siga_UHE_mw"] else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)
