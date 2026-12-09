import numpy as np
import pytest

from craei.review import robustness as r


def test_runs_and_decluster():
    x = np.array([0, 1, 1, 0, 1, 0, 0, 0, 1], bool)
    assert r.runs(x) == [(1, 2), (4, 4), (8, 8)]
    assert r.decluster(r.runs(x), gap=3) == [(1, 4), (8, 8)]  # gap of 1 month merges, 3 months do not with gap=3
    assert r.decluster(r.runs(x), gap=1) == r.runs(x)
    assert r.runs(np.zeros(5, bool)) == []


def test_holm_matches_hand_calculation():
    adj = r.holm([0.01, 0.04, 0.03, 0.005, np.nan])
    assert np.allclose(adj[:4], [0.03, 0.06, 0.06, 0.02]) and np.isnan(adj[4])


def test_n_effective_iid_vs_persistent():
    rng = np.random.default_rng(1)
    assert r.n_effective(rng.random(2000) < 0.3, 36) > 1000
    persistent = np.repeat(rng.random(100) < 0.3, 12).astype(float)
    assert r.n_effective(persistent, 36) < 600
    assert np.isnan(r.n_effective(np.zeros(10), 5))


def test_episode_stats_counts():
    h = np.array([0.5, 0.5, 0, 0, 0.5, 0.5])
    t = np.array([0.5, 0.5, 0, 0, 0.5, 0.0])
    he, te = h > 0.1, t > 0.1
    s = r.episode_stats(h, t, he, te, gap=12, max_lag=3)
    assert s["n_joint_months"] == 3 and s["n_runs"] == 2 and s["n_episodes"] == 1 and s["max_run_months"] == 2


def test_simultaneous_intervals_wider_than_marginal():
    rng = np.random.default_rng(0)
    draws = rng.normal(2.0, 0.5, size=(4000, 5))
    est = np.full(5, 2.0)
    s = r.simultaneous_intervals(draws, est, 0.05)
    marg_lo = np.percentile(draws, 2.5, axis=0)
    assert (s["sim_lo_bonferroni"] < marg_lo).all() and s["maxt_critical"].iloc[0] > 1.96
    assert (s["sim_hi_maxt"] > est).all()


def test_grid_metrics_flags_zero_threshold():
    m = r.grid_metrics(np.array([0, 0.5, 0, 0.5]), np.array([0, 0.5, 0.5, 0]), 0.0, 0.0)
    assert m["q_zero"] and m["P_HT"] == 0.25 and m["D"] == pytest.approx(1.0)


def test_mixed_gamma_handles_zero_accumulations():
    import pandas as pd

    from craei.review.spi import mixed_gamma_calendar

    rng = np.random.default_rng(0)
    months = pd.date_range("1985-01-01", "2014-12-01", freq="MS")
    wet = pd.DataFrame({"id": "w", "model": "m", "scenario": "historical", "period": "baseline", "month": months,
                        "x_acc3": rng.gamma(4.0, 20.0, len(months))})
    dry = wet.assign(id="d", x_acc3=np.where(months.month == 8, 0.0, rng.gamma(4.0, 20.0, len(months))))
    out = mixed_gamma_calendar(pd.concat([wet, dry]), "x_acc3", 3.0, "SPI_3")
    d_aug = out[(out["id"] == "d") & (out["month"].dt.month == 8)]
    assert d_aug["SPI_3"].isna().all()  # all baseline zero: undefined, not replaced
    w = out[out["id"] == "w"]["SPI_3"]
    assert abs(w.mean()) < 0.15 and 0.8 < w.std() < 1.2
