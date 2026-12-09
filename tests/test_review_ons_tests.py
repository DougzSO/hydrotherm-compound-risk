import numpy as np

from craei.review import ons_tests as ot


def test_spearman_rows_matches_scalar():
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(5, 30)), rng.normal(size=(5, 30))
    r = ot.spearman_rows(x, y)
    assert np.allclose(r, [ot.spearman(a, b) for a, b in zip(x, y)])


def test_lagged_alignment():
    x, y = ot.lagged(np.arange(6), np.arange(6) * 10, 2)
    assert list(x) == [0, 1, 2, 3] and list(y) == [20, 30, 40, 50]


def test_paired_diff_zero_for_identical_series():
    rng = np.random.default_rng(2)
    x = rng.normal(size=120)
    y = x + rng.normal(size=120)
    r1, r2, d, lo, hi, p = ot.paired_corr_diff(x, x.copy(), y, 12, 200, np.random.default_rng(3))
    assert r1 == r2 and d == 0 and lo == 0 and hi == 0 and p == 1.0


def test_boot_p_and_detrend_and_basins():
    assert ot.boot_p(np.ones(99)) == 2 / 100
    assert np.allclose(ot.detrend(3 + 2 * np.arange(10.0)), 0, atol=1e-9)
    idx = np.array([[1.0, 1.0], [3.0, 3.0], [5.0, 5.0]])
    out = ot.basin_equal_weight(idx, np.array([1, 1, 2]), np.array([1.0, 3.0, 10.0]))
    assert np.allclose(out, (2.5 + 5.0) / 2)


def test_spi_continuous_uses_the_whole_series():
    import pandas as pd

    from craei.review.spi import spi_continuous

    months = pd.date_range("1984-01-01", "2019-12-01", freq="MS")
    rng = np.random.default_rng(4)
    df = pd.DataFrame({"id": "a", "model": "w5e5", "scenario": "w5e5", "month": months, "P": rng.gamma(4.0, 30.0, len(months))})
    in_base = df["month"].dt.year.between(1985, 2014)
    df["period"] = np.where(in_base, "baseline", "observed")
    s = spi_continuous(df, 12, 3.1, "single").set_index("month")["SPI_12"]
    assert s.loc["1984-01-01":"1984-11-01"].isna().all() and s.loc["1984-12-01":].notna().all()
    assert s.loc["2015-01-01":"2015-11-01"].notna().all()
