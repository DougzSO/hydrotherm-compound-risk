import numpy as np
import pytest

from craei.review import nullgrid as ng


def test_metrics_thresholds_nest_and_match_hand_computation():
    cap = np.array([10.0, 20.0, 30.0, 40.0])
    cb = np.array([[6], [6], [6], [0]])
    cf = np.array([[6], [9], [18], [5]])  # same window length: R_D = 1, 1.5, 3, undefined (emergence)
    m = ng.metrics_of_counts(cb, cf, cap, 360, 360)
    assert m["rd_ge_1.5"][0] == pytest.approx(100 * 50 / 60) and m["rd_ge_2"][0] == pytest.approx(100 * 30 / 60)
    assert m["rd_ge_3"][0] == pytest.approx(100 * 30 / 60)
    assert m["rd_ge_1.5"][0] >= m["rd_ge_2"][0] >= m["rd_ge_3"][0]
    assert m["rd_ge_2_or_emergence"][0] == pytest.approx(100 * 70 / 100)
    assert m["mean_dF_pp"][0] == pytest.approx(100 * (0 + 20 * 3 + 30 * 12 + 40 * 5) / 360 / 100)
    assert m["share_dF_positive"][0] == pytest.approx(90.0)


def test_metrics_reproduce_the_w4_share_at_threshold_two():
    rng = np.random.default_rng(2)
    cap = rng.random(40) + 0.1
    cb, cf = rng.integers(0, 12, (40, 7)), rng.integers(0, 20, (40, 7))
    dfn = cb > 0
    ref = 100.0 * (cap @ (dfn & (cf * 360 >= 2.0 * cb * 349))) / np.maximum(cap @ dfn, 1e-12)
    assert np.allclose(ng.metrics_of_counts(cb, cf, cap, 360, 349)["rd_ge_2"], ref)


def test_emergence_counts():
    assert ng.emergence_counts([0, 0, 3, 0], [0, 4, 9, 1], [1000.0, 2000.0, 500.0, 3000.0]) == (3, 6.0, 2, 5.0)


def test_season_starts_keep_the_calendar_month_and_fit():
    rng = np.random.default_rng(0)
    s = ng.season_starts(rng, 500, 30, 12, 360, 11)
    assert (s % 12 == 11).all() and s.max() + 12 <= 360 and s.min() >= 11
    j = ng.season_starts(rng, 500, 30, 24, 360, 0)
    assert (j % 12 == 0).all() and j.max() + 24 <= 360
    with pytest.raises(ValueError):
        ng.season_starts(rng, 1, 1, 18, 360, 0)
