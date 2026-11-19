"""X10 helpers: unit weights of the variants, the pre-registered reading rule and the pre-run digest (D205, D211)."""

import pandas as pd
import pytest
import yaml

from craei.config import CONFIG_DIR
from craei.hazards import x10


def test_unit_weights_follow_the_variant():
    fuel = pd.Series(["bioenergy", "gas", "gas", "coal", "multi_fuel"])
    tech = pd.Series([None, "combined cycle", "steam turbine", "subcritical", "combined cycle"])
    v0 = x10.unit_weights(fuel, tech, 1.0, 1.0)
    v1 = x10.unit_weights(fuel, tech, 0.0, 1.0)
    v2 = x10.unit_weights(fuel, tech, 1.0, 1 / 3)
    assert list(v0) == [1, 1, 1, 1, 1]
    assert list(v1) == [0, 1, 1, 1, 1]
    assert v2[0] == 1 and v2[1] == pytest.approx(1 / 3) and v2[2] == 1 and v2[4] == pytest.approx(1 / 3)


def test_unit_weights_refuse_a_unit_that_is_both():
    with pytest.raises(ValueError):
        x10.unit_weights(pd.Series(["bioenergy"]), pd.Series(["combined cycle"]), 0.0, 1.0)


def test_reading_rule_counts_ssps_positive_in_both_variants():
    pos = {"ssp126": 1.0, "ssp370": 2.0, "ssp585": 3.0}
    assert x10.reading(pos, pos)["label"] == "robust"
    one = {"ssp126": -1.0, "ssp370": 2.0, "ssp585": -3.0}
    r = x10.reading(pos, one)
    assert r["k"] == 1 and r["label"] == "sensitive"
    neg = {s: -1.0 for s in pos}
    assert x10.reading(neg, pos) == {"k": 0, "positive_in_both": {s: False for s in pos}, "label": "not robust"}
    assert x10.reading(pos, {"ssp126": 0.0, "ssp370": 1.0, "ssp585": 1.0})["k"] == 2  # zero is not positive


def test_digest_changes_with_settings_script_and_inputs(tmp_path):
    cfg = yaml.safe_load(open(CONFIG_DIR / "x10.yaml", encoding="utf-8"))
    s, i = tmp_path / "s.py", tmp_path / "in.csv"
    s.write_text("a", encoding="utf-8"); i.write_text("x", encoding="utf-8")
    d0 = x10.prerun_digest(cfg, s, [i])
    assert d0 == x10.prerun_digest(cfg, s, [i])
    i.write_text("y", encoding="utf-8"); assert x10.prerun_digest(cfg, s, [i]) != d0
    i.write_text("x", encoding="utf-8"); s.write_text("b", encoding="utf-8"); assert x10.prerun_digest(cfg, s, [i]) != d0
    s.write_text("a", encoding="utf-8"); cfg["x10_variants"]["value"]["V2"]["combined_cycle_weight"] = 0.5
    assert x10.prerun_digest(cfg, s, [i]) != d0


def test_config_has_f_one_third_and_the_three_variants():
    cfg = yaml.safe_load(open(CONFIG_DIR / "x10.yaml", encoding="utf-8"))
    v = cfg["x10_variants"]["value"]
    assert set(v) == {"V0", "V1", "V2"}
    assert v["V2"]["combined_cycle_weight"] == pytest.approx(1 / 3)
    assert v["V0"]["bioenergy_weight"] == 1.0 and v["V1"]["bioenergy_weight"] == 0.0
