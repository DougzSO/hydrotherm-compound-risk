"""X7: strict trigger (G1), 3 of 30 baseline months, snap, linearity in delta (G5), soc_variant reader (G7), digest and bootstrap."""

import copy
import hashlib
import json

import numpy as np
import pytest

from craei.config import load_params
from craei.hazards import x7

MONTHS = np.tile(np.arange(1, 13), 30)  # 360 months, 30 values per calendar month


def _base(seed=3):
    rng = np.random.default_rng(seed)
    return rng.gamma(2.0, 50.0, size=(360, 4))


def test_trigger_equal_does_not_fire_below_fires():
    x = np.array([[10.0], [9.0], [11.0]])
    p10 = np.full((12, 1), 10.0)
    t = x7.trigger(x, np.array([1, 1, 1]), p10)
    assert t.ravel().tolist() == [False, True, False]


def test_trigger_never_fires_when_p10_is_zero():
    x = np.zeros((360, 1))  # discharge zero in every month: P10 is zero and nothing is below zero
    p10 = x7.p10_by_month(x, MONTHS)
    assert (p10 == 0).all() and not x7.trigger(x, MONTHS, p10).any()


def test_exactly_three_of_thirty_baseline_months_below_p10_without_ties():
    x = _base()
    t = x7.trigger(x, MONTHS, x7.p10_by_month(x, MONTHS))
    for m in range(1, 13):
        assert (t[MONTHS == m].sum(0) == 3).all()


def test_p10_is_linear_type7():
    x = np.repeat(np.arange(1.0, 31.0), 12).reshape(360, 1)  # every calendar month holds 1, 2, ..., 30
    assert x7.p10_by_month(x, MONTHS)[:, 0].tolist() == pytest.approx([3.9] * 12, abs=1e-12)  # 3 + 0.9 x (4 - 3)


def test_neighbours_and_snap():
    assert len(x7.neighbours(5, 5, 10, 10)) == 9 and len(x7.neighbours(0, 0, 10, 10)) == 4
    grid = np.zeros((3, 3))
    grid[2, 1] = 7.0
    assert x7.snap_choice(grid, x7.neighbours(1, 1, 3, 3)) == (2, 1)
    grid[:] = np.nan
    assert x7.snap_choice(grid, x7.neighbours(1, 1, 3, 3)) is None
    assert x7.snap_choice(np.zeros((3, 3)), x7.neighbours(1, 1, 3, 3)) == (0, 0)  # ties go to the first cell in scan order


def test_derate_is_linear_in_delta_and_100_equals_gw():
    gw = np.array([0.0, 1.5, 12.34])
    for d in (10, 25, 50, 100):
        assert x7.derate_gw(gw, d) == pytest.approx(gw * d / 100.0, abs=1e-9)
    assert x7.derate_gw(gw, 100).tolist() == pytest.approx(gw.tolist(), abs=1e-9)
    assert x7.derate_gw(gw, 50) * 2 == pytest.approx(x7.derate_gw(gw, 100), abs=1e-9)


def test_fraction_under_trigger():
    trig = np.array([[True, False], [True, True]])
    gw, fleet = x7.fraction_under_trigger(trig, np.array([2.0, 3.0]))
    assert gw.tolist() == [2.0, 5.0] and fleet == 5.0


def _set(tmp_path, sha=None):
    d = tmp_path / "ISIMIP3b" / "H08" / "gfdl-esm4" / "historical"
    d.mkdir(parents=True)
    f = d / "h08_gfdl-esm4_w5e5_historical_2015soc_default_dis_x.nc"
    f.write_bytes(b"abc")
    comp = tmp_path / "_sets" / x7.SET_NAME
    comp.mkdir(parents=True)
    rel = f.relative_to(tmp_path).as_posix()
    (comp / "COMPLETE.json").write_text(json.dumps({"files": {rel: {"sha256": sha or hashlib.sha256(b"abc").hexdigest()}}}), encoding="utf-8")
    return f


def test_consistent_reads_only_a_complete_set_with_verified_sha(tmp_path):
    f = _set(tmp_path)
    assert x7.consistent_historical_path(tmp_path, "h08", "gfdl-esm4") == f
    bad = tmp_path / "bad"
    bad.mkdir()
    _set(bad, sha="0" * 64)
    with pytest.raises(ValueError):
        x7.consistent_historical_path(bad, "h08", "gfdl-esm4")
    with pytest.raises(FileNotFoundError):
        x7.consistent_historical_path(tmp_path / "empty", "h08", "gfdl-esm4")


def test_dis_path_variants(tmp_path):
    with pytest.raises(ValueError):
        x7.dis_path(tmp_path, tmp_path, "cwatm", "gfdl-esm4", "historical", "consistent", ["h08"])
    with pytest.raises(ValueError):
        x7.dis_path(tmp_path, tmp_path, "h08", "gfdl-esm4", "historical", "nosoc", ["h08"])
    d = tmp_path / "climate" / "isimip3b_water" / "h08" / "gfdl-esm4" / "ssp126" / "dis"
    d.mkdir(parents=True)
    (d / "a.nc").write_bytes(b"x")
    assert x7.dis_path(tmp_path, tmp_path, "h08", "gfdl-esm4", "ssp126", "default").name == "a.nc"
    assert x7.dis_path(tmp_path, tmp_path, "h08", "gfdl-esm4", "ssp126", "consistent", ["h08"]).name == "a.nc"  # the future file is the same


def test_digest_changes_with_threshold():
    p = load_params()
    d0 = x7.prerun_digest(p)
    q = copy.deepcopy(p)
    q["x7_trigger_quantile"]["value"] = 0.05
    assert x7.prerun_digest(q) != d0 and x7.prerun_digest(p) == d0


def test_bootstrap_reproducible_and_independent_periods():
    rng = np.random.default_rng
    base, fut = _base(1)[:, 0], _base(2)[:, 0]
    a = x7.bootstrap_means(base, fut, 300, 12, rng([23, 47, 1, 0, 1, 1]))
    b = x7.bootstrap_means(base, fut, 300, 12, rng([23, 47, 1, 0, 1, 1]))
    assert a == b and a["baseline"][1] < a["baseline"][0] < a["baseline"][2] and a["diff"][0] == pytest.approx(fut.mean() - base.mean())
