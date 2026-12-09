import numpy as np

from craei.review import compound as cp


def test_run_lengths():
    f = np.array([[1, 1, 0, 1, 0], [0, 0, 0, 0, 0], [1, 1, 1, 1, 1]], bool)
    rows, ln = cp.run_lengths(f)
    assert list(rows) == [0, 0, 2] and list(ln) == [2, 1, 5]


def test_compound_metrics_hand_case():
    d = np.array([[1, 1, 0, 0, 1, 1], [0, 0, 0, 0, 0, 0]], bool)
    h = np.array([[1, 0, 1, 0, 1, 1], [1, 1, 1, 1, 1, 1]], bool)
    ok = np.ones((2, 6), bool)
    r = cp.compound_metrics(d, h, ok, np.array([300.0, 100.0]))
    assert abs(r["pct_months_compound"] - 75 * 3 / 6) < 1e-9  # site 0: 3 of 6 months, weight 0.75
    assert abs(r["events_per_decade"] - 0.75 * 2 / (6 / 120)) < 1e-9
    assert abs(r["mean_duration_months"] - 1.5) < 1e-9 and r["gw_peak_compound"] == 0.3
    assert r["share_gw_ever_compound"] == 75.0


def test_compound_ignores_invalid_months():
    d = np.array([[1, 1, 1, 1]], bool)
    h = np.array([[1, 1, 1, 1]], bool)
    ok = np.array([[0, 0, 1, 1]], bool)
    r = cp.compound_metrics(d, h, ok, np.array([10.0]))
    assert r["pct_months_compound"] == 100.0 and r["mean_duration_months"] == 2.0


def test_colocation_categories_and_denominator():
    cb = np.array([2, 2, 2, 0, 0])
    cf = np.array([10, 10, 2, 3, 0])
    nb, nf = np.full(5, 100), np.full(5, 100)
    dh = np.array([40, 10, 40, 40, 0])
    cap = np.array([1000.0, 2000, 3000, 500, 100])
    r = cp.colocation(cb, cf, nb, nf, dh, cap)
    assert r["gw_defined"] == 6.0 and r["gw_both"] == 1.0 and r["gw_drought_only"] == 2.0
    assert r["gw_heat_only"] == 3.0 and r["gw_neither"] == 0.0
    assert r["gw_emergence"] == 0.5 and r["gw_emergence_heat"] == 0.5
    assert abs(r["lift"] - (1 / 6) / ((3 / 6) * (4 / 6))) < 1e-9
