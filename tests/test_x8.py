"""X8: digest, rules of the sensitivities, the at-or-below trigger, the expected months under a quantile (G2), seeds and the materiality criterion (P3)."""

import copy
from pathlib import Path

import numpy as np

from craei.config import load_params
from craei.hazards import x7, x8


def test_digest_changes_with_a_setting_and_matches_the_record():
    p = load_params()
    base = x8.prerun_digest(p)
    q = copy.deepcopy(p)
    q["x8_sensitivities"]["value"]["S1"]["quantile"] = 0.06
    assert x8.prerun_digest(q) != base
    q = copy.deepcopy(p)
    q["x8_materiality"]["value"]["sensitivity"] = "S2"
    assert x8.prerun_digest(q) != base
    rec = (Path(__file__).resolve().parents[1] / "docs" / "extension" / "X8_PRERUN.txt").read_text(encoding="utf-8")
    assert f"\n{base}\n" in rec


def test_rules_of_the_five_sensitivities():
    p = load_params()
    r = {s: x8.rule(p, s) for s in x8.SENS}
    assert r["primary"] == {"q": 0.10, "le": False, "snap": True, "years": None}
    assert r["S1"]["q"] == 0.05 and r["S2"]["q"] == 0.20
    assert r["S3"]["le"] and r["S3"]["snap"]
    assert not r["S4"]["snap"] and r["S4"]["q"] == 0.10
    assert r["S5"]["years"] == (2000, 2014)


def test_expected_months_under_the_quantile_g2():
    assert [x8.expected_below(30, 0.10), x8.expected_below(30, 0.05), x8.expected_below(30, 0.20), x8.expected_below(30, 0.10, True), x8.expected_below(15, 0.10)] == [3, 2, 6, 3, 2]
    rng = np.random.default_rng(1)
    for n, q in ((30, 0.10), (30, 0.05), (30, 0.20), (15, 0.10)):
        x = rng.random((12 * n, 5)) + 1.0
        months = np.tile(np.arange(1, 13), n)
        p = x7.p10_by_month(x, months, q, "linear")
        t = x8.trigger_strict(x, months, p)
        assert all((t[months == m].sum(0) == x8.expected_below(n, q)).all() for m in range(1, 13))


def test_at_or_below_trigger_and_zero_p10():
    one = np.array([[0.0, 5.0], [0.0, 6.0], [1.0, 7.0], [2.0, 8.0]] * 8)  # 32 values of a calendar month
    x = np.tile(one, (12, 1))
    months = np.repeat(np.arange(1, 13), len(one))
    p10 = x7.p10_by_month(x, months, 0.10, "linear")
    assert p10[0, 0] == 0.0
    assert x7.trigger(x, months, p10)[:, 0].sum() == 0  # strict: a P10 of zero never fires
    assert x8.trigger_le(x, months, p10)[:, 0].sum() == 12 * 16  # at or below: the zero-flow months fire
    nan = np.full((4, 1), np.nan)
    assert not x8.trigger_le(nan, np.ones(4, dtype=int), np.array([[np.nan]] * 12)).any()
    assert not x8.trigger_strict(nan, np.ones(4, dtype=int), np.array([[np.nan]] * 12)).any()


def test_seed_layout_and_materiality():
    assert x8.seed_c1([23, 48, 1], "S5", "ssp370", 4) == [23, 48, 1, 5, 2, 4]
    assert x8.seed_ci([23, 48, 2], "primary", "ssp585", 1) == [23, 48, 2, 0, 3, 1]
    assert x8.material(3.0, 1.0, 2.5) and x8.material(0.5, 1.0, 2.5) and not x8.material(1.5, 1.0, 2.5)
    assert not x8.material(1.0, 1.0, 2.5)  # on the bound: inside
