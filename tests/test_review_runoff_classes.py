import numpy as np

from craei.review import runoff_classes as rc


def members(change_rows):
    return np.array(change_rows, dtype=float)


def test_member_groups_order():
    wm, g = rc.member_groups(2, 3)
    assert list(wm) == [0, 0, 0, 1, 1, 1] and list(g) == [0, 1, 2, 0, 1, 2]


def test_classes_separate_limited_change_from_disagreement():
    wm, g = rc.member_groups(4, 5)
    n = 20
    ch = np.empty((n, 4))
    ch[:, 0] = 15.0                                   # wetter, all agree
    ch[:, 1] = 3.0                                    # limited change
    ch[:, 2] = np.where(np.arange(n) < 10, 30.0, -30.0)  # half up, half down, median 0 (limited under the median rule)
    ch[:, 3] = np.where(np.arange(n) < 12, 25.0, -5.0)   # median >= 10 but only 12 of 20 members positive
    one = np.ones((n, 4)) * 1.6
    c = rc.classify_extended(ch, one, one, wm, g, 10.0, 14)
    m = c["members"]
    assert m["wetter"].tolist() == [True, False, False, False] and m["limited_change"].tolist() == [False, True, True, False]
    assert m["model_disagreement"].tolist() == [False, False, False, True]
    assert c["more_variable"].all()
    assert c["members"]["wetter"][3] is np.False_ and rc.classify_extended(ch, one, one, wm, g, 10.0, 12)["members"]["wetter"][3]


def test_gcm_and_ghm_rules_use_group_medians():
    wm, g = rc.member_groups(4, 5)
    ch = np.full((20, 1), 20.0)
    ch[g == 0, 0] = -20.0   # GCM 0 dries in every water model: 4 of 5 GCMs still positive
    one = np.ones((20, 1))
    c = rc.classify_extended(ch, one, one, wm, g, 10.0, 14)
    assert c["gcm"]["wetter"][0] and c["ghm"]["wetter"][0] and c["members"]["wetter"][0]
    ch[(g <= 1), 0] = -20.0  # two GCMs dry: only 3 of 5 GCMs agree
    c2 = rc.classify_extended(ch, one, one, wm, g, 10.0, 14)
    assert not c2["gcm"]["wetter"][0] and c2["gcm"]["model_disagreement"][0]


def test_below_min_valid_members_is_flagged():
    wm, g = rc.member_groups(4, 5)
    ch = np.full((20, 1), 20.0)
    ch[:5, 0] = np.nan
    one = np.ones((20, 1))
    c = rc.classify_extended(ch, one, one, wm, g)
    assert c["members"]["below_min"][0] and not c["members"]["wetter"][0]
