"""x2 helpers: daily loss (gate G1), monthly mean, unit classes, paired bootstrap (D179, D182)."""

import numpy as np
import pandas as pd
import pytest

from craei.hazards import x2


def test_loss_is_zero_at_and_below_the_reference():
    assert x2.daily_loss(15.0, 1.0) == 0.0
    assert x2.daily_loss(5.0, 1.0) == 0.0
    assert x2.daily_loss(-10.0, 1.05) == 0.0


def test_loss_25c_with_1_pct_per_c_is_10_percent():
    assert x2.daily_loss(25.0, 1.0) == pytest.approx(0.10, abs=1e-12)
    assert x2.daily_loss(25.0, 0.165) == pytest.approx(0.0165, abs=1e-12)


def test_loss_is_capped_at_100_percent():
    assert x2.daily_loss(200.0, 1.05) == 1.0
    assert x2.daily_loss(115.0, 1.0) == 1.0
    assert x2.daily_loss(114.0, 1.0) == pytest.approx(0.99)


def test_monthly_mean_of_excess_is_linear_in_a_while_the_cap_is_inactive():
    t = np.array([[10.0], [20.0], [35.0], [40.0]])
    ex = x2.excess_c(t)
    direct = x2.daily_loss(t, 0.5).mean(axis=0)
    assert direct == pytest.approx(0.5 / 100 * ex.mean(axis=0))


def test_monthly_mean_uses_the_days_of_each_calendar_month():
    idx = pd.date_range("2000-02-27", "2000-03-02", freq="D")  # 27, 28, 29 Feb, 1, 2 Mar
    vals = np.arange(len(idx), dtype=float)[:, None]
    months, out = x2.monthly_mean(idx, vals)
    assert list(months) == [pd.Timestamp("2000-02-01"), pd.Timestamp("2000-03-01")]
    assert out[:, 0] == pytest.approx([1.0, 3.5])


def test_derate_gw_scales_with_capacity_and_a():
    ex = np.array([[10.0, 0.0], [20.0, 4.0]])
    assert x2.derate_gw([2.0, 1.0], 0.5, ex) == pytest.approx([0.1, 0.22])


def test_classify_units_follows_the_declared_map():
    by_tech = {"combined cycle": "gas", "steam turbine": "steam", "internal combustion": "engine"}
    wo = {"bioenergy": "steam", "other": "union"}
    fuel = pd.Series(["gas", "multi_fuel", "bioenergy", "oil", "gas"])
    tech = pd.Series(["combined cycle", "combined cycle", None, "unknown", "internal combustion"])
    assert list(x2.classify_units(fuel, tech, by_tech, wo)) == ["gas", "gas", "steam", "union", "engine"]
    with pytest.raises(ValueError):
        x2.classify_units(pd.Series(["gas"]), pd.Series(["fusion"]), by_tech, wo)


def test_bootstrap_weights_count_every_month_n_times_in_total():
    w = x2.bootstrap_weights(30, 12, 50, np.random.default_rng(1))
    assert w.shape == (50, 30)
    assert (w.sum(axis=1) == 30).all()


def test_conditional_difference_point_estimate():
    h = np.array([1, 0, 1, 0])
    d = np.array([[3.0, 1.0, 5.0, 1.0]])
    cond, unc, diff, ratio = x2.conditional_difference(h, d)
    assert cond[0, 0] == 4.0 and unc[0, 0] == 2.5
    assert diff[0, 0] == pytest.approx(1.5) and ratio[0, 0] == pytest.approx(1.6)


def test_conditional_difference_without_h_months_is_nan():
    cond, unc, diff, ratio = x2.conditional_difference(np.zeros(4), np.ones((1, 4)))
    assert np.isnan(diff).all()
