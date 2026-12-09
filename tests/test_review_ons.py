import pandas as pd

from craei.review import ons


def test_urls_csv_then_parquet_fallback():
    u = ons.urls("balance", 2001)
    assert u[0].endswith("balanco_energia_subsistema_ho/BALANCO_ENERGIA_SUBSISTEMA_2001.csv") and u[1].endswith(".parquet")


def test_monthly_ena_ear_balance():
    ena = pd.DataFrame({"id_subsistema": ["N"] * 4, "ena_data": ["2001-01-01", "2001-01-02", "2001-02-01", "2001-02-02"],
                        "ena_bruta_regiao_mwmed": ["10", "20", "5", "5"], "ena_armazenavel_regiao_mwmed": ["1"] * 4})
    m = ons.monthly_ena(ena)
    assert m.loc[m["month"] == "2001-01-01", "ena_bruta_mwmed"].iloc[0] == 15 and set(m["ena_n_days"]) == {2}
    ear = pd.DataFrame({"id_subsistema": ["N"] * 3, "ear_data": ["2001-01-31", "2001-01-01", "2001-02-01"],
                        "ear_verif_subsistema_mwmes": ["9", "1", "5"], "ear_verif_subsistema_percentual": ["90", "10", "50"]})
    e = ons.monthly_ear(ear)
    assert e.loc[e["month"] == "2001-01-01", "ear_end_mwmes"].iloc[0] == 9  # last day, not input order
    bal = pd.DataFrame({"id_subsistema": ["N"] * 2, "din_instante": ["2001-01-01 00:00:00", "2001-01-01 01:00:00"],
                        "val_gerhidraulica": ["10", "20"], "val_gertermica": ["0E-8", "0E-8"], "val_gereolica": ["0"] * 2,
                        "val_gersolar": ["0"] * 2, "val_carga": ["5", "7"]})
    b = ons.monthly_balance(bal)
    assert b["hydro_mwmed"].iloc[0] == 15 and b["balance_n_hours"].iloc[0] == 2
    q = ons.quality(b.assign(ena_bruta_mwmed=1.0, ear_end_mwmes=1.0))
    assert q["thermal_zero_months"].iloc[0] == 1
