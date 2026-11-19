"""Tie tolerance of n_planned_ge (D172, accepted by the author): a GCM counts as "planned share >= operating share"
when planned - operating >= -1e-9 pp. The rule is fixed here as given; these tests do not change it.

Two code paths apply it and must agree: heat_fuel.planned_vs_operating (w3 tables) and
heat_bootstrap._pair_rows (observed side of the paired bootstrap).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from craei.exposure import heat_bootstrap as hb
from craei.exposure import heat_fuel as hf

EPS = 1e-12
# (planned - operating in pp, counted as >= by the accepted rule)
CASES = [
    pytest.param(-1e-9 + EPS, True, id="minus_1e-9_plus_eps"),
    pytest.param(-1e-9, True, id="minus_1e-9_exact"),
    pytest.param(-1e-10, True, id="minus_1e-10"),
    pytest.param(0.0, True, id="zero"),
    pytest.param(1e-10, True, id="plus_1e-10"),
    # control just outside the tolerance: shows that the threshold, not "everything", is what the tests pin
    pytest.param(-1e-9 - EPS, False, id="control_minus_1e-9_minus_eps"),
]


@pytest.mark.parametrize("diff,counted", CASES)
def test_planned_vs_operating_tie_tolerance(diff: float, counted: bool) -> None:
    rows = []
    for fleet, pct in ((hf.POOLED_PLANNED, diff), ("operating", 0.0)):
        rows.append(("gas", "ssp126", 30, "m1", fleet, pct, 100.0))
    curves = pd.DataFrame(rows, columns=["group", "scenario", "threshold", "model", "fleet", "pct_gw", "gw_total"])
    out = hf.planned_vs_operating(curves)
    row = out.iloc[0]
    assert row["diff_min"] == diff  # the difference reaches the count unchanged (operating share is 0.0)
    assert row["n_planned_ge"] == (1 if counted else 0)


@pytest.mark.parametrize("diff,counted", CASES)
def test_paired_bootstrap_observed_tie_tolerance(diff: float, counted: bool) -> None:
    fleets, scens, n_cells = ["operating", "planned_adv"], ["ssp126"], 3
    # shapes: shares (draws or cells, fleet, scenario, GCM); capacity (fleet, scenario, GCM, cell)
    obs = np.zeros((1, 2, 1, 1))
    obs[0, 1, 0, 0] = diff
    boot = np.zeros((4, 2, 1, 1))
    drop = np.zeros((n_cells, 2, 1, 1))
    w = np.ones((2, 1, 1, n_cells))
    rows = hb._pair_rows("gas", 30, fleets, scens, w, (obs, boot, drop), n_cells, True)
    assert len(rows) == 1
    assert rows[0]["obs_median_diff"] == diff
    assert rows[0]["n_planned_ge_obs"] == (1 if counted else 0)
