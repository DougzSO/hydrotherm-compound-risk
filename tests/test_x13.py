"""X13 (D214): classification rules, quantile and Spearman helpers, settings of config/x13.yaml."""

import numpy as np
import yaml
from scipy.stats import spearmanr

from craei.config import CONFIG_DIR
from craei.hazards import x13

MONTHS = np.tile(np.arange(1, 13), 30)


def test_calendar_quantile_is_linear_per_month():
    rng = np.random.default_rng(1)
    x = rng.random((360, 3))
    q = x13.calendar_quantile(x, MONTHS, 0.10)
    assert q.shape == (12, 3)
    assert np.allclose(q[2], np.quantile(x[MONTHS == 3], 0.10, axis=0))
    below = x13.tail_frequencies(x, MONTHS, q, x13.calendar_quantile(x, MONTHS, 0.90))[0]
    assert np.allclose(below, 0.10)  # 3 of 30 values per calendar month under the linear P10


def test_classify_rules():
    n = 20
    pos = np.full((n, 1), 25.0)
    neg = np.full((n, 1), -25.0)
    weak = np.full((n, 1), 5.0)
    split = np.concatenate([np.full((12, 1), 30.0), np.full((8, 1), -5.0)])  # median +12.5 but only 12 positive members
    ones = np.ones((n, 1))
    ch = np.concatenate([pos, neg, weak, split], axis=1)
    m = np.concatenate([ones * 2, ones, ones * 2, ones], axis=1)
    c = x13.classify(ch, m, m)
    assert list(c["wetter"]) == [True, False, False, False]
    assert list(c["drier"]) == [False, True, False, False]
    assert list(c["uncertain"]) == [False, False, True, True]
    assert list(c["more_variable"]) == [True, False, True, False]  # independent of the mean


def test_fewer_than_16_valid_members_is_uncertain():
    ch = np.full((20, 1), 30.0)
    ch[:5] = np.nan
    c = x13.classify(ch, np.full((20, 1), 3.0), np.full((20, 1), 3.0))
    assert c["n_valid"][0] == 15 and c["below_min"][0] and c["uncertain"][0] and not c["wetter"][0] and not c["more_variable"][0]


def test_spearman_rows_matches_scipy():
    rng = np.random.default_rng(2)
    a, b = rng.random((4, 50)), rng.random((4, 50))
    r = x13.spearman_rows(a, b)
    assert np.allclose(r, [spearmanr(a[i], b[i])[0] for i in range(4)])


def test_monthly_anomaly_standardizes_each_calendar_month():
    rng = np.random.default_rng(3)
    z = x13.monthly_anomaly(rng.random(360) * 10, MONTHS)
    assert all(abs(z[MONTHS == m].mean()) < 1e-12 and abs(z[MONTHS == m].std(ddof=1) - 1) < 1e-12 for m in range(1, 13))


def test_settings_fixed_by_the_author():
    cfg = yaml.safe_load(open(CONFIG_DIR / "x13.yaml", encoding="utf-8"))
    assert all(k in cfg for k in x13.PRERUN_KEYS)
    assert (x13.CHANGE_PCT, x13.MIN_SIGN_MEMBERS, x13.MIN_VALID, x13.VAR_FACTOR) == (10.0, 14, 16, 1.5)
    st = cfg["x13_statistics"]["value"]
    assert st["block_months"] == 12 and st["n_resamples"] == 2000
    assert "climate plus forcing change" in cfg["x13_variable"]["value"]["label"]
