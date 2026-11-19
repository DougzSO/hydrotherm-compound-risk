"""Matching of GEM hydro plants to the ONS capacity file (D184 A3, A4) on a synthetic extract."""

import pandas as pd

from craei.inventory import ons_map as M


def ons_rows(name, ceg, uf, sub, mws, desat=None):
    return [{"id_subsistema": sub, "id_estado": uf, "nom_tipousina": "HIDROELÉTRICA", "nom_usina": name, "ceg": ceg,
             "cod_equipamento": f"{ceg}-{i}", "dat_desativacao": desat, "val_potenciaefetiva": mw} for i, mw in enumerate(mws)]


def pool_row(uid, name, uf, mw, macro):
    return {"plant_uid": uid, "plant_name": name, "state_postal": uf, "capacity_mw": mw, "macro_region": macro}


def test_normalise_and_aliases():
    assert M.normalise("São Simão hydroelectric plant") == "SAO SIMAO"
    assert M.aliases("Estreito hydroelectric plant (Rio Tocantins)") >= {"ESTREITO", "RIO TOCANTINS", "ESTREITO RIO TOCANTINS"}
    assert M.name_similarity("GOV NEY BRAGA", "GOVERNADOR NEY AMINTHAS DE BARROS BRAGA".replace(" DE", "")) >= 0.9


def test_units_with_deactivation_date_are_dropped_and_units_summed():
    o = pd.DataFrame(ons_rows("ALFA", "C1", "MG", "SE", [100.0, 50.0]) + ons_rows("ALFA", "C1", "MG", "SE", [999.0], desat="2020-01-01"))
    p = M.ons_plants(o)
    assert len(p) == 1 and p.loc[0, "mw"] == 150.0 and p.loc[0, "units"] == 2


def test_tiers_fallback_and_itaipu_in_se():
    o = pd.DataFrame(
        ons_rows("ALFA", "C1", "MG", "SE", [400.0])
        + ons_rows("BETA", "C2", "SP", "SE", [300.0])                      # name found in another state
        + ons_rows("GOV. JOSE SILVA", "C3", "PR", "S", [1000.0])          # abbreviation, same state, same capacity
        + ons_rows("LAJEADO", "C4", "TO", "SE", [902.5])                   # other name, same state, capacity within 0.5%
        + ons_rows("HENRY X EXTERNA", "C5", "SP", "SE", [485.0]) + ons_rows("HENRY X SUBTERRANEA", "C6", "SP", "SE", [404.0])
        + ons_rows("ITAIPU 60 HZ", "C7", "PR", "SE", [7000.0]))
    pool = pd.DataFrame([
        pool_row("a", "Alfa hydroelectric plant", "MG", 400.0, "Sudeste"),
        pool_row("b", "Beta hydroelectric plant", "MG", 300.0, "Sudeste"),
        pool_row("c", "Governador José Silva hydroelectric plant", "PR", 1000.0, "Sul"),
        pool_row("d", "Luís Eduardo hydroelectric plant", "TO", 903.0, "Norte"),
        pool_row("e", "Henry X hydroelectric plant", "SP", 889.0, "Sudeste"),
        pool_row("f", "Itaipu hydroelectric plant", "PR", 7000.0, "Sul"),
        pool_row("g", "Gama hydroelectric plant", "RJ", 30.0, "Sudeste"),
    ])
    t = M.build_map(pool, M.ons_plants(o)).set_index("plant_uid")
    assert t.loc["a", "method"] == "name_uf" and t.loc["a", "id_subsistema"] == "SE"
    assert t.loc["b", "method"] == "name" and t.loc["b", "confidence"] == "medium"
    assert t.loc["c", "method"] == "token_uf_cap" and t.loc["c", "id_subsistema"] == "S"
    assert t.loc["d", "method"] == "uf_cap" and t.loc["d", "id_subsistema"] == "SE" and t.loc["d", "ons_plant"] == "LAJEADO"
    assert t.loc["e", "method"] == "group_name" and abs(t.loc["e", "ons_mw"] - 889.0) < 1e-9
    assert t.loc["f", "method"] == "itaipu_ons_60hz_D186" and t.loc["f", "id_subsistema"] == "SE" and t.loc["f", "confidence"] == "author_tier3"
    assert bool(t.loc["f", "sensitivity_exclude"]) and not t.loc[["a", "b", "c"], "sensitivity_exclude"].any()
    assert t.loc["g", "method"] == "macro_region_fallback" and t.loc["g", "id_subsistema"] == "SE" and not t.loc["g", "matched"]


def test_an_ons_plant_serves_one_pool_plant_unless_names_are_identical():
    o = pd.DataFrame(ons_rows("ALFA", "C1", "MG", "SE", [400.0]))
    pool = pd.DataFrame([pool_row("a", "Alfa hydroelectric plant", "MG", 400.0, "Sudeste"), pool_row("b", "Alfa II hydroelectric plant", "MG", 400.0, "Sudeste")])
    t = M.build_map(pool, M.ons_plants(o)).set_index("plant_uid")
    assert t.loc["a", "matched"] and not t.loc["b", "matched"]
