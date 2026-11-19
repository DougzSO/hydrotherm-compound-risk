"""x1 helpers: calendars and month seconds (G5), the qtot basin aggregator, the cache signature (D174)."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from craei.hazards import x1


def test_month_seconds_february_28_and_29():
    assert x1.month_seconds(2001, 2, "standard") == 28 * 86400
    assert x1.month_seconds(2000, 2, "standard") == 29 * 86400
    assert x1.month_seconds(1900, 2, "proleptic_gregorian") == 28 * 86400  # not a leap year
    assert x1.month_seconds(2004, 2, "proleptic_gregorian") == 29 * 86400
    assert x1.month_seconds(2000, 1, "standard") == 31 * 86400


def test_month_seconds_365_day_never_has_a_leap_day():
    assert x1.month_seconds(2000, 2, "365_day") == 28 * 86400
    assert x1.month_seconds(2004, 2, "365_day") == 28 * 86400
    assert sum(x1.month_seconds(2000, m, "365_day") for m in range(1, 13)) == 365 * 86400
    assert sum(x1.month_seconds(2000, m, "standard") for m in range(1, 13)) == 366 * 86400
    with pytest.raises(ValueError):
        x1.month_seconds(2000, 1, "unknown")


def test_qtot_conversion_follows_the_calendar_of_each_model():
    q = np.full(2, 1.0e-5)  # kg m-2 s-1
    years, months = np.array([2000, 2000]), np.array([2, 3])
    leap = x1.qtot_to_mm_per_month(q, years, months, "proleptic_gregorian")
    noleap = x1.qtot_to_mm_per_month(q, years, months, "365_day")
    assert leap[0] == pytest.approx(1.0e-5 * 29 * 86400)
    assert noleap[0] == pytest.approx(1.0e-5 * 28 * 86400)
    assert leap[1] == pytest.approx(noleap[1])  # March is 31 days in both
    grid = x1.qtot_to_mm_per_month(np.full((2, 3), 1.0e-5), years, months, "standard")
    assert grid.shape == (2, 3) and grid[0, 2] == pytest.approx(leap[0])


@pytest.mark.parametrize("cal", ["standard", "noleap"])
def test_period_filter_by_integer_year_works_on_both_index_types(cal):
    t = xr.date_range("2038-01-01", periods=12 * 36, freq="MS", calendar=cal, use_cftime=(cal == "noleap"))
    da = xr.DataArray(np.arange(len(t)), coords={"time": t}, dims="time")
    mask = x1.year_month_mask(da.time.dt.year.values, da.time.dt.month.values, 2041, 2070)
    assert mask.sum() == 12 * 30
    picked = da.time[mask]
    assert int(picked.dt.year.min()) == 2041 and int(picked.dt.year.max()) == 2070
    assert int(picked.dt.month[0]) == 1


def test_basin_mean_renormalizes_over_valid_cells_and_excludes_all_nan_basins():
    values = np.array([[1.0, 3.0, np.nan, np.nan], [2.0, 2.0, 5.0, np.nan]])
    weights = np.array([[0.5, 0.5, 0.0, 0.0], [0.25, 0.25, 0.5, 0.0], [0.0, 0.0, 0.0, 1.0], [0.2, 0.2, 0.3, 0.3]])
    out = x1.basin_mean(values, weights)  # (time, basins)
    assert out[0, 0] == pytest.approx(2.0)
    assert out[0, 1] == pytest.approx(2.0)  # cell 3 is NaN at time 0: weights renormalized over cells 0 and 1
    assert out[1, 1] == pytest.approx(3.5)
    assert np.isnan(out[:, 2]).all()  # every cell NaN: plant excluded, not imputed
    assert out[0, 3] == pytest.approx(2.0)
    assert out[1, 3] == pytest.approx((0.2 * 2 + 0.2 * 2 + 0.3 * 5) / 0.7)


def test_baseline_zero_counts():
    months = pd.date_range("1985-01-01", periods=24, freq="MS")
    acc = pd.DataFrame({"id": "a", "model": "g", "scenario": "historical", "period": "baseline", "month": months,
                        "v_acc12": [0.0] * 5 + list(range(1, 19)) + [np.nan]})
    out = x1.baseline_zero_counts(acc, "v_acc12", ["id", "model"])
    assert int(out["n_zero"].iloc[0]) == 5 and int(out["n_valid"].iloc[0]) == 23


def test_signature_and_cache_mismatch(tmp_path):
    sig = x1.signature(["a|1", "b|2"], ["tasmax|f|10"], {"z": 500}, 2)
    f = tmp_path / "c.npz"
    np.savez_compressed(f, x=np.ones(2), **sig)
    z = np.load(f)
    assert x1.cache_mismatch(z, sig) == []
    assert x1.cache_mismatch(z, x1.signature(["a|1", "b|2", "c|3"], ["tasmax|f|10"], {"z": 500}, 2)) == [
        "pool_n", "pool_keys_sha256"]
    assert x1.cache_mismatch(z, x1.signature(["a|1", "b|2"], ["tasmax|f|11"], {"z": 500}, 2)) == ["inputs_sha256"]
    assert x1.cache_mismatch(z, x1.signature(["a|1", "b|2"], ["tasmax|f|10"], {"z": 0}, 2)) == ["settings_sha256"]
    legacy = tmp_path / "legacy.npz"
    np.savez_compressed(legacy, x=np.ones(2))
    assert "pool_n" in x1.cache_mismatch(np.load(legacy), sig)  # no signature stored
