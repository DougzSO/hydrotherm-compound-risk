"""X3: digest, seed, windows, hydro exposed capacity (G6), linearity in delta (G4), pairing of the bootstrap (G5) and the conditional difference (G1)."""

import copy

import numpy as np
import pandas as pd

from craei.config import load_params
from craei.hazards import x2, x3


def test_digest_changes_with_a_setting_and_matches_the_record():
    p = load_params()
    base = x3.prerun_digest(p)
    q = copy.deepcopy(p)
    q["x3_delta_pct"]["value"] = [10, 25, 50]
    assert x3.prerun_digest(q) != base
    q = copy.deepcopy(p)
    q["x3_ci"]["value"]["n_sim"] = 2000
    assert x3.prerun_digest(q) != base
    from pathlib import Path

    rec = (Path(__file__).resolve().parents[1] / "docs" / "extension" / "X3_PRERUN.txt").read_text(encoding="utf-8")
    assert f"\n{base}\n" in rec


def test_seed_layout_and_windows():
    assert x3.seed([23, 43, 1], 2, "sri", "ssp370", 5) == [23, 43, 1, 2, 4, 2, 5]
    assert x3.seed([23, 43, 1], 0, "spi", "baseline", 1) == [23, 43, 1, 0, 1, 0, 1]
    assert len(x3.BASE_MONTHS) == len(x3.FUT_MONTHS) == x3.N_MONTHS == 349
    assert str(x3.BASE_MONTHS[0].date()) == "1985-12-01" and str(x3.FUT_MONTHS[-1].date()) == "2070-12-01"
    df = pd.DataFrame({"month": pd.date_range("2041-01-01", "2070-12-01", freq="MS"), "v": 1.0})
    assert len(x3.truncate_to_window(df, "ssp126")) == 349
    assert x3.truncate_to_window(df, "ssp126")["month"].min() == pd.Timestamp("2041-12-01")


def test_hydro_exposed_is_excess_times_capacity():
    assert np.allclose(x3.hydro_exposed_gw([10.0, 47.3], 103.450), [10.345, 48.9319], atol=1e-9)


def _series(rng, n=349):
    h = (rng.random(n) > 0.9).astype(float)
    d_heat = rng.random(n) * 3
    g_flow = rng.random(n) * 5 + 2 * h
    return h, d_heat, g_flow


def test_conditional_difference_matches_the_formula_g1():
    h, d, g = _series(np.random.default_rng(1))
    cond, unc, diff, ratio = x2.conditional_difference(h, np.stack([d, g]))
    for k, s in enumerate((d, g)):
        assert abs(cond[0, k] - s[h == 1].mean()) < 1e-12 and abs(unc[0, k] - s.mean()) < 1e-12
        assert abs(diff[0, k] - (s[h == 1].mean() - s.mean())) < 1e-12 and abs(ratio[0, k] - s[h == 1].mean() / s.mean()) < 1e-12


def test_linearity_in_delta_g4():
    h, _, g = _series(np.random.default_rng(2))
    _, _, d100, r100 = x2.conditional_difference(h, g[None, :] * 100 / 100.0)
    for delta in (10, 25, 50):
        _, _, dd, rr = x2.conditional_difference(h, g[None, :] * delta / 100.0)
        assert abs(dd[0, 0] * 100 / delta - d100[0, 0]) < 1e-9 and abs(rr[0, 0] - r100[0, 0]) < 1e-12


def test_pairing_one_index_makes_the_sum_additive_g5():
    rng = np.random.default_rng(3)
    h, d, g = _series(rng)
    w = x2.bootstrap_weights(349, 12, 200, np.random.default_rng(4))
    s = x3.stack_with_sum(d, g[None, :])
    _, _, ds, _ = x2.conditional_difference(h, s, w)
    _, _, dd, _ = x2.conditional_difference(h, d[None, :], w)
    _, _, dg, _ = x2.conditional_difference(h, g[None, :], w)
    ok = ~np.isnan(ds[:, 0])
    assert np.abs(ds[ok, 0] - (dd[ok, 0] + dg[ok, 0])).max() < 1e-9
    # with independent indices for the two components the identity is lost
    w2 = x2.bootstrap_weights(349, 12, 200, np.random.default_rng(5))
    _, _, dg2, _ = x2.conditional_difference(h, g[None, :], w2)
    ok = ~(np.isnan(ds[:, 0]) | np.isnan(dg2[:, 0]) | np.isnan(dd[:, 0]))
    assert np.abs(ds[ok, 0] - (dd[ok, 0] + dg2[ok, 0])).max() > 1e-3


def test_member_median_and_sum_stack():
    pts = [np.array([1.0, 4.0]), np.array([2.0, 5.0]), np.array([9.0, 6.0]), np.array([3.0, 7.0])]
    dr = [np.full((3, 2), v[0]) for v in pts]
    p, d = x3.member_median(pts, dr)
    assert np.allclose(p, [2.5, 5.5]) and np.allclose(d, 2.5)
    assert np.allclose(x3.stack_with_sum(np.array([1.0, 2.0]), np.array([[1.0, 1.0], [2.0, 2.0]])), [[2.0, 3.0], [3.0, 4.0]])
