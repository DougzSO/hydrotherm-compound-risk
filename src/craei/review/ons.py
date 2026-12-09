"""ONS open data (E1, D222): ENA, EAR and hydro/thermal generation by subsystem, monthly, 2000-2024.

Sources (ONS Dados Abertos, bucket `ons-aws-prod-opendata`, region sa-east-1): ENA daily by subsystem,
EAR daily by subsystem and the hourly energy balance by subsystem (hydraulic, thermal, wind, solar,
load; MWmed). The hourly balance is aggregated to monthly means by code; its parquet copy is the
fallback URL of the CSV. Terms of use are the open O65 item.
"""

from pathlib import Path

import pandas as pd

from craei.manifest import Manifest
from craei.review.download import fetch

BASE = "https://ons-aws-prod-opendata.s3.amazonaws.com/dataset"
DATASETS = {
    "ena": ("ena_subsistema_di", "ENA_DIARIO_SUBSISTEMA_{y}"),
    "ear": ("ear_subsistema_di", "EAR_DIARIO_SUBSISTEMA_{y}"),
    "balance": ("balanco_energia_subsistema_ho", "BALANCO_ENERGIA_SUBSISTEMA_{y}"),
}
SUBSYSTEMS = ("N", "NE", "S", "SE")


def urls(kind: str, year: int) -> list[str]:
    folder, name = DATASETS[kind]
    stem = f"{BASE}/{folder}/{name.format(y=year)}"
    return [f"{stem}.csv", f"{stem}.parquet"]


def download_all(ons_dir: Path, years: range, manifest: Manifest) -> list[dict]:
    """Download every (dataset, year); each entry has sha256, url and accessed_at."""
    out = []
    for kind in DATASETS:
        for y in years:
            first = urls(kind, y)[0]
            dest = Path(ons_dir) / kind / Path(first).name
            entry = fetch(f"ons_{kind}_{y}", urls(kind, y), dest, manifest)
            out.append({"key": f"ons_{kind}_{y}", **{k: entry.get(k) for k in ("path", "url", "sha256", "size", "accessed_at")}})
    return out


def read_one(path: Path) -> pd.DataFrame:
    path = Path(path)
    with open(path, "rb") as f:
        is_parquet = f.read(4) == b"PAR1"  # the parquet fallback is saved under the CSV name
    d = pd.read_parquet(path) if is_parquet else pd.read_csv(path, sep=";", dtype=str)
    d["id_subsistema"] = d["id_subsistema"].astype(str).str.strip()
    return d


def _month(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s).dt.to_period("M").dt.to_timestamp()


def monthly_ena(d: pd.DataFrame) -> pd.DataFrame:
    """Monthly mean of the daily ENA (MWmed), bruta and armazenavel, with the number of days."""
    d = d.assign(month=_month(d["ena_data"]))
    for c in ("ena_bruta_regiao_mwmed", "ena_armazenavel_regiao_mwmed"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    g = d.groupby(["id_subsistema", "month"])
    return g.agg(ena_bruta_mwmed=("ena_bruta_regiao_mwmed", "mean"), ena_armazenavel_mwmed=("ena_armazenavel_regiao_mwmed", "mean"),
                 ena_n_days=("ena_data", "nunique")).reset_index()


def monthly_ear(d: pd.DataFrame) -> pd.DataFrame:
    """End-of-month stored energy (MWmes and % of the maximum) and the monthly mean percentage."""
    d = d.assign(day=pd.to_datetime(d["ear_data"]), month=_month(d["ear_data"]))
    for c in ("ear_verif_subsistema_mwmes", "ear_verif_subsistema_percentual"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.sort_values(["id_subsistema", "day"])
    g = d.groupby(["id_subsistema", "month"])
    return g.agg(ear_end_mwmes=("ear_verif_subsistema_mwmes", "last"), ear_end_pct=("ear_verif_subsistema_percentual", "last"),
                 ear_mean_pct=("ear_verif_subsistema_percentual", "mean"), ear_n_days=("ear_data", "nunique")).reset_index()


def monthly_balance(d: pd.DataFrame) -> pd.DataFrame:
    """Monthly mean (MWmed) of hydraulic, thermal, wind, solar generation and load, with the number of hours."""
    d = d.assign(month=_month(d["din_instante"]))
    cols = {"val_gerhidraulica": "hydro_mwmed", "val_gertermica": "thermal_mwmed", "val_gereolica": "wind_mwmed",
            "val_gersolar": "solar_mwmed", "val_carga": "load_mwmed"}
    for c in cols:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    g = d.groupby(["id_subsistema", "month"])
    out = g[list(cols)].mean().rename(columns=cols)
    out["balance_n_hours"] = g["din_instante"].nunique()
    return out.reset_index()


def monthly_table(ons_dir: Path, years: range) -> pd.DataFrame:
    """One row per subsystem and month, 2000-2024, joining ENA, EAR and the balance."""
    parts = {}
    for kind, fn in (("ena", monthly_ena), ("ear", monthly_ear), ("balance", monthly_balance)):
        files = [f for y in years for f in sorted((Path(ons_dir) / kind).glob(f"*_{y}.*"))]
        parts[kind] = pd.concat([fn(read_one(f)) for f in files], ignore_index=True)
    out = parts["ena"].merge(parts["ear"], on=["id_subsistema", "month"], how="outer").merge(parts["balance"], on=["id_subsistema", "month"], how="outer")
    out = out[out["id_subsistema"].isin(SUBSYSTEMS)]
    return out.sort_values(["id_subsistema", "month"]).reset_index(drop=True)


def quality(m: pd.DataFrame) -> pd.DataFrame:
    """Per subsystem: months present, months with a null series and months with zero thermal generation (data-quality flag)."""
    rows = []
    for s, g in m.groupby("id_subsistema"):
        rows.append({"id_subsistema": s, "months": len(g), "first": g["month"].min().date(), "last": g["month"].max().date(),
                     "ena_missing": int(g["ena_bruta_mwmed"].isna().sum()), "ear_missing": int(g["ear_end_mwmes"].isna().sum()),
                     "hydro_missing": int(g["hydro_mwmed"].isna().sum()), "thermal_zero_months": int((g["thermal_mwmed"] == 0).sum()),
                     "thermal_missing": int(g["thermal_mwmed"].isna().sum())})
    return pd.DataFrame(rows)
