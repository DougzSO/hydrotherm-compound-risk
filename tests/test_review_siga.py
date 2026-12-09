import pandas as pd

from craei.review.siga import regional_table


def test_regional_table_shares_and_brazil_total():
    siga = pd.DataFrame({"macro_region": ["Sudeste", "Sudeste", "Sul"], "source": ["UHE", "PCH", "CGH"], "mw": [900.0, 60.0, 1.0]})
    inv = pd.DataFrame({"macro_region": ["Sudeste"], "capacity_mw": [450.0]})
    t = regional_table(siga, inv).set_index("macro_region")
    assert t.loc["Sudeste", "small_share_of_siga_hydro"] == 60 / 960
    assert t.loc["Sudeste", "inventory_over_siga_UHE"] == 0.5
    assert t.loc["Brasil", "small_hydro_mw"] == 61.0 and t.loc["Brasil", "siga_UHE_n"] == 1
