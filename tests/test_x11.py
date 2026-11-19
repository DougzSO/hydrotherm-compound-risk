"""X11 helpers: regional series, the pairwise relation, the pre-registered reading and the digest (D206, D212)."""

import numpy as np
import pytest
import yaml

from craei.config import CONFIG_DIR
from craei.hazards import x11


def test_regional_series_is_the_capacity_weighted_mean_and_refuses_nan():
    m = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert x11.regional_series(m, np.array([1.0, 3.0])).tolist() == [2.5, 3.5]
    with pytest.raises(ValueError):
        x11.regional_series(np.array([[1.0, np.nan]]), np.array([1.0]))


def test_relation_needs_wholly_separate_intervals():
    assert x11.relation((0.5, 0.7), (0.1, 0.3)) == "higher"
    assert x11.relation((0.1, 0.3), (0.5, 0.7)) == "lower"
    assert x11.relation((0.1, 0.4), (0.3, 0.6)) == "comparable"
    assert x11.relation((0.1, 0.3), (0.3, 0.6)) == "comparable"  # touching is not separate


def _ci(hs, pm, spi, sri):
    return {"SPEI-HS": hs, "SPEI-PM": pm, "SPI-12": spi, "SRI-12": sri}


def test_reading_labels():
    same = (0.17, 0.57)
    assert x11.reading(_ci(same, (0.2, 0.55), (0.19, 0.58), (0.1, 0.5)))["label"] == "comparable"
    assert x11.reading(_ci((0.1, 0.3), (0.12, 0.32), (0.1, 0.3), (0.5, 0.7)))["label"] == "runoff_or_precip_better"
    assert x11.reading(_ci((0.5, 0.7), (0.52, 0.72), (0.1, 0.3), (0.12, 0.32)))["label"] == "spei_better"
    assert x11.reading(_ci((0.5, 0.7), (0.1, 0.3), (0.1, 0.3), (0.5, 0.7)))["label"] == "mixed"


def test_digest_changes_with_the_script_the_helper_and_the_inputs(tmp_path):
    cfg = yaml.safe_load(open(CONFIG_DIR / "x11.yaml", encoding="utf-8"))
    s, h, i = tmp_path / "s.py", tmp_path / "h.py", tmp_path / "in.csv"
    for f in (s, h, i):
        f.write_text("a", encoding="utf-8")
    d0 = x11.prerun_digest(cfg, s, h, [i])
    assert d0 == x11.prerun_digest(cfg, s, h, [i])
    for f in (s, h, i):
        f.write_text("b", encoding="utf-8")
        assert x11.prerun_digest(cfg, s, h, [i]) != d0
        f.write_text("a", encoding="utf-8")
    cfg["x11_statistics"]["value"]["n_resamples"] = 1000
    assert x11.prerun_digest(cfg, s, h, [i]) != d0


def test_config_fixes_the_four_indicators_and_the_sri_aggregation():
    cfg = yaml.safe_load(open(CONFIG_DIR / "x11.yaml", encoding="utf-8"))
    assert set(cfg["x11_indicators"]["value"]) == {"SPEI-HS", "SPI-12", "SPEI-PM", "SRI-12"}
    assert "median over the 4 water models" in cfg["x11_sri_aggregation"]["value"]["primary"]
    assert cfg["x11_statistics"]["value"]["n_resamples"] == 2000 and cfg["x11_statistics"]["value"]["block_months"] == 12
