"""X9: digest, seeds, calendar profiles (G2), joint-event counts (G3), partition of the variance (G4), the B4 classification (G1) and the flags."""

import copy
from pathlib import Path

import numpy as np
import pandas as pd

from craei.config import load_params
from craei.hazards import x2, x9


def test_digest_changes_with_a_setting_and_matches_the_record():
    p = load_params()
    base = x9.prerun_digest(p)
    q = copy.deepcopy(p)
    q["x9_validation"]["value"]["flag_pct"] = 6
    assert x9.prerun_digest(q) != base
    q = copy.deepcopy(p)
    q["x9_seed"]["value"]["prefix"] = [23, 49, 2]
    assert x9.prerun_digest(q) != base
    rec = (Path(__file__).resolve().parents[1] / "docs" / "extension" / "X9_PRERUN.txt").read_text(encoding="utf-8")
    assert f"\n{base}\n" in rec


def test_seed_layout_and_seasons():
    assert x9.seed([23, 49, 1], "x7_fraction_profile", "baseline", 1) == [23, 49, 1, 1, 0, 1]
    assert x9.seed([23, 49, 1], "x7_conditional_by_season", "ssp585", 5) == [23, 49, 1, 5, 3, 5]
    assert [x9.season_of(m) for m in (12, 1, 2, 3, 6, 9, 11)] == ["DJF", "DJF", "DJF", "MAM", "JJA", "SON", "SON"]
    assert sorted(m for ms in x9.SEASONS.values() for m in ms) == list(range(1, 13))


def test_weighted_calendar_means_reproduce_the_annual_mean_g2():
    # 349 months from 1985-12: December has 30 values, every other month 29
    months = pd.date_range("1985-12-01", periods=349, freq="MS").month.to_numpy()
    rng = np.random.default_rng(3)
    x = rng.random(349)
    c = x9.calendar_counts(months)
    assert c[11] == 30 and (c[:11] == 29).all()
    cm = x9.calendar_means(x, months)
    assert abs(x9.annual_from_calendar(cm, months) - x.mean()) < 1e-12
    w = np.ones((1, 349))
    assert np.allclose(x9.weighted_calendar_means(x, months, w)[0, 0], cm)
    # a resample with block weights keeps the weighted identity: counts times means equal the weighted total
    wr = x2.bootstrap_weights(349, 12, 7, np.random.default_rng(5))
    wm = x9.weighted_calendar_means(x, months, wr)[:, 0, :]
    tot = np.array([(wr[i] @ x) for i in range(7)])
    den = np.array([[wr[i][months == k + 1].sum() for k in range(12)] for i in range(7)])
    assert np.allclose(np.nansum(wm * den, axis=1), tot)


def test_joint_event_counts_add_up_g3():
    rng = np.random.default_rng(1)
    h, t = rng.random(360), rng.random(360)
    months = pd.date_range("1985-01-01", periods=360, freq="MS").month.to_numpy()
    j = x9.joint_events(h, t, 0.9, 0.9)
    assert x9.joint_counts_by_calendar(j, months).sum() == int(j.sum()) == int(((h > 0.9) & (t > 0.9)).sum())
    assert not x9.joint_events([0.5], [0.95], 0.5, 0.9).any()  # strictly above


def test_seasonal_conditional_on_a_known_case():
    months = np.tile(np.arange(1, 13), 3)
    h = (np.arange(36) % 12 == 0).astype(float)  # H only in the January of each year
    d = np.arange(36, dtype=float)
    r = x9.seasonal_conditional(h, d, months)
    djf = list(x9.SEASONS).index("DJF")
    assert r["p_h"][0, 0, djf] == 3 / 9  # three Januaries among nine winter months
    assert np.isnan(r["cond"][0, 0, list(x9.SEASONS).index("JJA")])


def test_variance_partition_g4():
    rng = np.random.default_rng(2)
    y = rng.normal(size=(5, 3, 4))
    p = x9.variance_partition(y, ("a", "b", "c"))
    shares = sum(v for k, v in p.items() if k.startswith("share_"))
    ss = sum(v for k, v in p.items() if k.startswith("ss_") and k != "ss_total")
    assert abs(shares - 1.0) < 1e-12 and abs(ss - p["ss_total"]) < 1e-9
    add = np.add.outer(np.add.outer(np.arange(5.0), 10 * np.arange(3.0)), 100 * np.arange(4.0))  # purely additive: no interaction
    q = x9.variance_partition(add, ("a", "b", "c"))
    assert q["share_a:b"] < 1e-12 and q["share_a:b:c"] < 1e-12 and abs(q["share_a"] + q["share_b"] + q["share_c"] - 1.0) < 1e-12
    only_a = np.broadcast_to(np.arange(5.0)[:, None, None], (5, 3, 4)).copy()
    assert abs(x9.variance_partition(only_a, ("a", "b", "c"))["share_a"] - 1.0) < 1e-12
    try:
        x9.variance_partition(np.full((2, 2, 2), np.nan), ("a", "b", "c"))
        raise AssertionError("a NaN cell must raise")
    except ValueError:
        pass


def test_b4_classification_g1_and_flags():
    assert [x9.classify_gem(t) for t in ("hydropower", "coal", "oil/gas", "bioenergy", "nuclear", "wind", "utility-scale solar", "geothermal")] == [
        "hydro", "UTE fóssil", "UTE fóssil", "UTE biomassa", "UTN", "EOL", "UFV", None]
    assert [x9.classify_siga("UTE", "Fóssil"), x9.classify_siga("UTE", "Biomassa"), x9.classify_siga("PCH", "Hídrica"), x9.classify_siga("XYZ", "")] == [
        "UTE fóssil", "UTE biomassa", "PCH", None]
    d, f = x9.flag_difference(95.0, 100.0, 5.0)
    assert d == -5.0 and not f  # on the bound: not flagged
    assert x9.flag_difference(94.9, 100.0, 5.0)[1] and np.isnan(x9.flag_difference(1.0, 0.0, 5.0)[0])
    assert abs(x9.half_unit_tolerance(2.340053123) - 0.5e-9) < 1e-18
