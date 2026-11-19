"""D200 E24: a run processes only its own country; PRT and IND (not implemented) cost no time."""

import re
from pathlib import Path

from craei import countries
from craei.inventory import plants as inv

REPO = Path(__file__).resolve().parents[1]


def test_study_countries_is_the_run_country(monkeypatch):
    monkeypatch.setenv("CRAEI_COUNTRY", "BRA")
    assert countries.study_countries() == ("BRA",)
    monkeypatch.delenv("CRAEI_COUNTRY")
    assert countries.study_countries() == ("BRA",)  # default when a script is run on its own


def test_no_production_phase_loops_over_the_three_study_countries():
    for name in ("04_daily_indices.py", "05_plants.py", "05b_plant_units.py", "07_water_balance.py", "08_spei.py", "audit_tx_tn_and_pet_truncation.py", "24_w5e5_spei_validation.py"):
        text = (REPO / "scripts" / name).read_text(encoding="utf-8")
        assert not re.search(r"\bSTUDY_COUNTRIES\b", text), name
        assert "study_countries" in text, name
    assert not re.search(r"COUNTRIES\s*=\s*\[", (REPO / "scripts" / "24_w5e5_spei_validation.py").read_text(encoding="utf-8"))  # no fixed country list


def test_inventory_is_restricted_to_the_requested_countries():
    import pandas as pd

    assert set(inv.COUNTRY_NAMES) == {"BRA", "IND", "PRT"}
    gem = pd.DataFrame({"Country/area": ["Brazil", "India"]})
    kept = gem[gem["Country/area"].isin({c: inv.COUNTRY_NAMES[c] for c in countries.study_countries()}.values())]
    assert list(kept["Country/area"]) == ["Brazil"]
