"""X6: unit conversion and sums (G1), metrics, determinism of the fit (G4), the r property of E3 (D187 Z5a), digest, soc_variant."""

import copy
from pathlib import Path

import numpy as np
import pytest

from craei.config import load_params
from craei.hazards import x6


def test_flux_to_m3s_known_value():
    # 1e-3 kg m-2 s-1 is 1e-6 m s-1 of water; over 1e6 m2 that is 1 m3 s-1
    assert x6.flux_to_m3s(1e-3, 1e6) == pytest.approx(1.0, rel=1e-12)


def test_cell_area_half_degree_at_equator():
    a = float(x6.cell_area_m2(0.0, 0.5, 0.5, 6371008.8))
    side = 6371008.8 * np.deg2rad(0.5)
    assert a == pytest.approx(side * side, rel=1e-4)
    assert float(x6.cell_area_m2(60.0, 0.5, 0.5, 6371008.8)) == pytest.approx(a * 0.5, rel=2e-3)


def test_sum_over_sets_counts_each_cell_once_and_overlap_in_both_sets():
    flux = np.array([[1e-3, 2e-3, 4e-3], [0.0, 1e-3, np.nan]])  # (time 2, cells 3), kg m-2 s-1
    area = np.array([1e6, 1e6, 5e5])
    member = np.array([[1, 0], [1, 1], [0, 1]])  # cell 1 is in both sets
    out = x6.sum_over_sets(flux, area, member)
    # set 0 = cells 0, 1; set 1 = cells 1, 2; t0: 1 + 2 = 3 and 2 + 2 = 4; t1: 0 + 1 = 1 and 1 + 0 (NaN drops) = 1
    assert out.ravel().tolist() == pytest.approx([3.0, 4.0, 1.0, 1.0], rel=1e-12)


def test_fit_ols_recovers_parameters():
    x = np.linspace(1, 10, 20)
    a, b = x6.fit_ols(x, 5.0 + 2.0 * x)
    assert (a, b) == pytest.approx((5.0, 2.0), abs=1e-10)


def test_metrics_known_values():
    obs = np.array([10.0, 20.0, 30.0, 40.0])
    assert x6.pbias(obs, obs) == 0.0 and x6.nse(obs, obs) == 1.0
    assert x6.pbias(np.array([10.0]), np.array([8.0])) == pytest.approx(20.0)  # underestimate is positive
    assert x6.nse(obs, np.full(4, obs.mean())) == pytest.approx(0.0, abs=1e-12)
    assert x6.pearson(obs, 3 * obs + 1) == pytest.approx(1.0)
    assert x6.pearson(obs, -obs) == pytest.approx(-1.0)


def _series():
    rng = np.random.default_rng(7)
    months = np.tile(np.arange(1, 13), 20)
    r = 100 + 30 * np.sin(2 * np.pi * (months - 1) / 12) + rng.normal(0, 10, 240)
    obs = 40 + 0.8 * r + rng.normal(0, 8, 240)
    yrs = np.repeat(np.arange(2000, 2020), 12)
    return obs, r, months, (yrs <= 2009), (yrs >= 2010)


def test_r_does_not_depend_on_a_or_b_when_b_positive():
    obs, r, months, fit, test = _series()
    base = x6.evaluate(obs, r, months, fit, test)
    for scale, shift in ((3.0, 0.0), (0.5, 1000.0), (10.0, -50.0)):
        other = x6.evaluate(obs, scale * r + shift, months, fit, test)
        assert other["r"] == pytest.approx(base["r"], abs=1e-10)
        assert other["b"] > 0
    # the metrics that use the amplitude do not move either, because the fit absorbs the linear map
    assert other["pbias_pct"] == pytest.approx(base["pbias_pct"], abs=1e-8)


def test_fit_is_deterministic_to_1e12():
    obs, r, months, fit, test = _series()
    a = x6.evaluate(obs, r, months, fit, test)
    b = x6.evaluate(obs.copy(), r.copy(), months, fit, test)
    assert abs(a["a"] - b["a"]) <= 1e-12 and abs(a["b"] - b["b"]) <= 1e-12 and abs(a["r"] - b["r"]) <= 1e-12


def test_gate_edges():
    assert x6.passes(0.70, 15.0, 0.51, 0.70, 15, 0.50)
    assert not x6.passes(0.699, 15.0, 0.51, 0.70, 15, 0.50)
    assert not x6.passes(0.70, 15.01, 0.51, 0.70, 15, 0.50)
    assert not x6.passes(0.70, -15.01, 0.51, 0.70, 15, 0.50)
    assert not x6.passes(0.70, 15.0, 0.50, 0.70, 15, 0.50)  # NSE is strict
    assert not x6.passes(float("nan"), 0.0, 1.0, 0.70, 15, 0.50)


def test_bootstrap_is_reproducible_and_brackets_r():
    obs, r, months, fit, test = _series()
    e = x6.evaluate(obs, r, months, fit, test)
    ci1 = x6.bootstrap_r(e["anom_obs"], e["anom_sim"], 500, 12, np.random.default_rng([23, 46, 1, 0, 1, 1, 1]))
    ci2 = x6.bootstrap_r(e["anom_obs"], e["anom_sim"], 500, 12, np.random.default_rng([23, 46, 1, 0, 1, 1, 1]))
    assert ci1 == ci2 and ci1[0] < e["r"] < ci1[1]


def test_prerun_digest_changes_with_threshold():
    p = load_params()
    d0 = x6.prerun_digest(p)
    q = copy.deepcopy(p)
    q["x6_r_min"]["value"] = 0.71
    assert x6.prerun_digest(q) != d0 and x6.prerun_digest(p) == d0


def test_soc_variant_default_only():
    with pytest.raises(ValueError):
        x6.water_path(Path("."), "h08", "gfdl-esm4", "historical", "qtot", "2015soc")
