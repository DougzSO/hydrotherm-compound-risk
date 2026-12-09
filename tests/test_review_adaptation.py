import numpy as np
import pytest

from craei.review import adaptation as ad
from craei.review import correlogram as cg


def test_haversine_one_degree_of_latitude():
    assert cg.haversine_km(0.0, 0.0, 1.0, 0.0) == pytest.approx(111.195, abs=0.01)
    assert cg.haversine_km(-20.0, -45.0, -20.0, -45.0) == 0.0


def test_nearest_outside_picks_closest_destination():
    idx, dist = ad.nearest_outside([0.0, 10.0], [0.0, 0.0], [1.0, 9.0, 50.0], [0.0, 0.0, 0.0])
    assert list(idx) == [0, 1] and dist[0] == pytest.approx(111.195, abs=0.01)


def test_compare_marginal_plus_dependence_is_the_change():
    rng = np.random.default_rng(3)
    h = rng.random(360)
    t = 0.5 * h + 0.5 * rng.random(360)
    hf = rng.random(348)
    tf = 0.4 * hf + 0.6 * rng.random(348)
    r = ad.compare(h, t, hf, tf)
    assert r["dP_HT_marginal"] + r["dP_HT_dependence"] == pytest.approx(r["dP_HT_A"])
    assert r["dD_B"] == pytest.approx(r["D_B_fut"] - r["D_B_base"])


def test_exposed_gw_is_mean_share_times_capacity():
    assert ad.exposed_gw(np.array([0.0, 0.5, 1.0]), 2000.0) == pytest.approx(1.0)


def test_pair_correlation_matches_numpy_and_flags_constant_rows():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=(3, 50)), rng.normal(size=(4, 50))
    c = cg.pair_correlation(a, b)
    assert c.shape == (3, 4) and c[1, 2] == pytest.approx(np.corrcoef(a[1], b[2])[0, 1])
    b[0] = 1.0
    assert np.isnan(cg.pair_correlation(a, b)[:, 0]).all()


def test_band_index_edges():
    assert list(cg.band_index(np.array([0.0, 249.9, 250.0, 2500.0]), [0, 250, 500, 1000])) == [0, 0, 1, 3]


def test_band_lift_independent_near_one_and_coherent_high():
    rng = np.random.default_rng(5)
    T = 4000
    fh = rng.random((6, T)) < 0.15
    fc = rng.random((5, T)) < 0.15
    mask = np.ones((6, 5), dtype=bool)
    assert cg.band_lift(fh, fc, np.ones(6), np.ones(5), mask) == pytest.approx(1.0, abs=0.12)
    common = rng.random(T) < 0.1
    fh2, fc2 = fh | common, fc | common
    assert cg.band_lift(fh2, fc2, np.ones(6), np.ones(5), mask) > 1.8
    idx = rng.integers(0, T, T)
    assert np.isfinite(cg.band_lift(fh2, fc2, np.ones(6), np.ones(5), mask, idx))


def test_shapley_product_adds_up_and_isolates_a_single_change():
    from craei.review import attribution as at
    p = at.shapley_product([0.1, 0.2, 3.0], [0.15, 0.25, 4.0])
    assert p.sum() == pytest.approx(0.15 * 0.25 * 4.0 - 0.1 * 0.2 * 3.0)
    q = at.shapley_product([0.1, 0.2, 3.0], [0.1, 0.2, 5.0])
    assert q[2] == pytest.approx(0.1 * 0.2 * 2.0) and q[0] == 0 and q[1] == 0


def test_drought_stats_runs_and_intensity():
    from craei.review import attribution as at
    f = np.array([[1, 1, 0, 1, 0, 0], [0, 0, 0, 0, 0, 0]], dtype=bool)
    v = np.array([[-1.2, -2.0, 0.3, -1.1, 0.0, 0.1], [0.0] * 6])
    fr, du, it = at.drought_stats(f, v)
    assert fr[0] == pytest.approx(0.5) and du[0] == pytest.approx(1.5) and it[0] == pytest.approx((-1.2 - 2.0 - 1.1) / 3)
    assert np.isnan(du[1]) and np.isnan(it[1])


def test_decay_length_recovers_exponential():
    from craei.review import attribution as at
    d = np.linspace(0, 2000, 80)
    assert at.decay_length(d, np.exp(-d / 500.0)) == pytest.approx(500.0, abs=25)
