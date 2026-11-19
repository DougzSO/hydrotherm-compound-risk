"""scripts/x1_fleet_null.py: observed-share convention, member arrays and the seeded simulation (D177)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
spec = importlib.util.spec_from_file_location("x1_fleet_null", REPO / "scripts" / "x1_fleet_null.py")
x1n = importlib.util.module_from_spec(spec)
spec.loader.exec_module(x1n)


def test_observed_share_is_capacity_weighted_and_undefined_sites_leave_the_denominator():
    cap = np.array([10.0, 30.0, 60.0])
    cb = np.array([10.0, 20.0, 0.0])  # site 3 has no baseline month <= -1.5: R_D undefined
    cf = np.array([200.0, 100.0, 50.0])
    nf = np.full(3, 349.0)
    # site 1: (200/349)/(10/360) = 20.6 >= 2; site 2: (100/349)/(20/360) = 5.2 >= 2 -> 40 of 40 defined
    assert x1n.observed_share(cb, cf, nf, cap) == pytest.approx(100.0)
    cf2 = np.array([200.0, 10.0, 50.0])  # site 2: (10/349)/(20/360) = 0.52 < 2
    assert x1n.observed_share(cb, cf2, nf, cap) == pytest.approx(100.0 * 10.0 / 40.0)


def _frame(slots, months_b, months_f, value):
    rows = []
    for sid in slots:
        for m in months_b:
            rows.append((sid, "g", "w", "historical", "baseline", m, value))
        for s in x1n.SCEN:
            for m in months_f:
                rows.append((sid, "g", "w", s, "future", m, value))
    return pd.DataFrame(rows, columns=["id", "model", "water_model", "scenario", "period", "month", "v"])


def test_member_arrays_requires_the_protocol_windows():
    slots = ["a", "b"]
    mb = pd.date_range("1985-01-01", periods=360, freq="MS")
    mf = pd.date_range("2041-12-01", periods=349, freq="MS")
    df = _frame(slots, mb, mf, -2.0)
    own, cb, cf, nf = x1n.member_arrays(df, "v", slots, "g", "w")
    assert own.shape == (2, 360) and (cb == 360).all() and (cf["ssp126"] == 349).all() and (nf["ssp585"] == 349).all()
    with pytest.raises(ValueError, match="baseline window"):
        x1n.member_arrays(_frame(slots, mb[:300], mf, -2.0), "v", slots, "g", "w")
    with pytest.raises(ValueError, match="future window"):
        x1n.member_arrays(_frame(slots, mb, mf[:200], -2.0), "v", slots, "g", "w")


def test_simulation_is_seeded_and_bounded():
    rng = np.random.default_rng(1)
    own = rng.normal(size=(5, 360))
    cap = np.ones(5)
    a = x1n.simulate(own, cap, 200, 23, 0, 2, 0, 0)
    b = x1n.simulate(own, cap, 200, 23, 0, 2, 0, 0)
    c = x1n.simulate(own, cap, 200, 23, 0, 2, 1, 0)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert ((a >= 0) & (a <= 100)).all()
