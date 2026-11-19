import pandas as pd
import pytest

from craei.inventory import plants as inv

COLS = ["Type", "Country/area", "Plant / Project name", "Unit / Phase name", "Capacity (MW)", "Status",
        "Start year", "Technology", "Latitude", "Longitude", "GEM unit/phase ID"]


def _gem():
    return pd.DataFrame([
        ["hydropower", "Brazil", "A", None, 140.0, "retired", 2004, "run-of-river", -20.0, -42.0, "G1"],
        ["oil/gas", "Brazil", "B", "I", 360.0, "construction", 2026, "gas turbine", -2.0, -58.0, "G2"],
        ["bioenergy", "Brazil", "Dup", "1", 135.0, "operating", 2022, None, -24.0, -50.0, "G3"],
    ], columns=COLS)


CFG = {"overrides": [
    {"id": "add", "action": "add", "source": "s", "row": {
        "Type": "hydropower", "Country/area": "Brazil", "Plant / Project name": "New", "Unit / Phase name": "",
        "Capacity (MW)": 643.0, "Status": "operating", "Start year": 1977, "Technology": "",
        "Latitude": -22.6, "Longitude": -51.3, "GEM unit/phase ID": "SIGA:X"}},
    {"id": "set", "action": "set", "gem_unit_id": "G1", "source": "s", "set": {"Status": "operating"}},
    {"id": "rm", "action": "remove", "gem_unit_id": "G3", "source": "s"},
]}


def test_overrides_apply_and_leave_input_untouched():
    gem = _gem()
    out, log = inv.apply_fleet_overrides(gem, CFG)
    assert gem["Status"].tolist() == ["retired", "construction", "operating"] and len(gem) == 3
    assert len(out) == 3 and "G3" not in out["GEM unit/phase ID"].tolist()
    assert out.loc[out["GEM unit/phase ID"] == "G1", "Status"].iat[0] == "operating"
    new = out[out["GEM unit/phase ID"] == "SIGA:X"].iloc[0]
    assert new["Capacity (MW)"] == 643.0 and pd.isna(new["Technology"]) and pd.isna(new["Unit / Phase name"])
    assert len(log) == 3
    plants, _, _ = inv.build_inventory(out)
    assert plants.set_index("plant_name").loc["New", "fleet"] == "operating"
    assert plants.set_index("plant_name").loc["A", "fleet"] == "operating"


def test_override_with_missing_id_raises():
    cfg = {"overrides": [{"id": "x", "action": "remove", "gem_unit_id": "NOPE", "source": "s"}]}
    with pytest.raises(ValueError):
        inv.apply_fleet_overrides(_gem(), cfg)


def test_no_config_is_identity():
    gem = _gem()
    out, log = inv.apply_fleet_overrides(gem, None)
    assert out is gem and log == []
