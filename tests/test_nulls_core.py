"""craei.nulls.fleet_null_core is a verbatim copy of the pieces of w4c_spi_vs_spei and w4i_null_mw_ci (D200)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import w4c_spi_vs_spei as sv  # noqa: E402
import w4i_null_mw_ci as w4i  # noqa: E402

from craei.nulls import fleet_null_core as nc  # noqa: E402


def test_constants_equal_old_modules():
    assert nc.GROUPS == sv.GROUPS and nc.HAZARDS == sv.HAZARDS
    assert (nc.COUNTRY, nc.N_MONTHS, nc.BLOCK, nc.RD_TH) == (w4i.COUNTRY, w4i.N_MONTHS, w4i.BLOCK, w4i.RD_TH)


def test_draw_and_share_equal_old_modules():
    rng = np.random.default_rng(1)
    pool = rng.normal(size=(7, nc.N_MONTHS))
    cdf = np.cumsum(np.full(7, 1 / 7))
    a = nc.draw(pool, cdf, 50, np.random.default_rng(5))
    b = w4i.draw(pool, cdf, 50, np.random.default_rng(5))
    assert np.array_equal(a, b)
    cap = rng.uniform(1, 9, 6)
    dfn = (rng.random((6, 3)) > 0.2).astype(float)
    ge = dfn * (rng.random((6, 3)) > 0.5)
    w = np.ones(6)
    assert np.array_equal(nc.share_pct(w, cap, dfn, ge), w4i.share_pct(w, cap, dfn, ge))


def test_gcm_subset_core_equals_old_functions():
    import inspect

    import pandas as pd
    import w4_null
    import w4c_null_spi
    import w4c_null_thermal as w4t

    from craei.nulls import gcm_subset_core as gc

    for new, old in ((gc.hydro_spei_pool, w4_null.load_pool), (gc.hydro_spi_pool, w4c_null_spi.load_pool),
                     (gc.thermal_cell_ids, w4t.thermal_cell_ids), (gc.thermal_pool, w4t.load_pool),
                     (gc.gw_share_rd_ge, sv.gw_share_rd_ge)):
        assert inspect.getsource(new).split("\n", 1)[1] == inspect.getsource(old).split("\n", 1)[1]
    assert gc.VALUE_COLS == w4t.VALUE_COLS and gc.VALUE_COL == w4c_null_spi.VALUE_COL
    assert (gc.N_MONTHS, gc.MIN_SITES, gc.RD_TH) == (w4_null.N_MONTHS, sv.MIN_SITES, sv.RD_TH)
    d = pd.DataFrame({"fleet": "h", "itaipu": "b", "scenario": "s", "model": "m", "plant_uid": list("abcd"),
                      "capacity_mw": [1.0, 2, 3, 4], "ratio": [3.0, 1.0, None, 2.0]})
    pd.testing.assert_frame_equal(gc.gw_share_rd_ge(d), sv.gw_share_rd_ge(d))
