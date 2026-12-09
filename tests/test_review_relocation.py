import numpy as np
import pytest

from craei.review import relocation as rl


def test_draws_preserve_capacity_and_plant_count():
    rng = np.random.default_rng(0)
    cap = np.array([100.0, 50.0, 10.0])
    w = rl.draw_global(rng, cap, 7, 20)
    assert np.allclose(w.sum(axis=1), 160.0) and w.shape == (20, 7)
    s = rl.draw_stratified(rng, cap, ["A", "A", "B"], ["A", "A", "B", "B", "B"], 50)
    assert np.allclose(s.sum(axis=1), 160.0)
    assert np.allclose(s[:, :2].sum(axis=1), 150.0) and np.allclose(s[:, 2:].sum(axis=1), 10.0)  # regions kept


def test_stratified_requires_cells_in_every_stratum():
    with pytest.raises(ValueError):
        rl.draw_stratified(np.random.default_rng(0), [1.0], ["Z"], ["A"], 2)


def test_metrics_of_weights_coherent_fleet_has_high_d():
    rng = np.random.default_rng(1)
    n_cells, T = 30, 240
    common = rng.random(T) < 0.06
    flags = np.vstack([common | (rng.random(T) < 0.01) for _ in range(n_cells)])
    h = common.astype(float) * 0.8
    w = rl.draw_global(rng, np.ones(20), n_cells, 50)
    m = rl.metrics_of_weights(w, flags, h)
    assert np.nanmedian(m["D"]) > 2.0 and m["D"].shape == (50,)


def test_position_of_observed_ties_and_nan():
    pct, p, n = rl.position_of_observed(2.0, [1.0, 2.0, 3.0, np.nan])
    assert pct == pytest.approx(100 * (1 / 3 + 0.5 / 3)) and n == 3 and p == pytest.approx(3 / 4)
