"""Runoff-change classes with limited change separated from model disagreement, and agreement among GCMs and among water models
(review block D4, D229). Pure functions over member arrays (members, series); NaN marks an invalid member.

Members are ordered water model major, GCM minor: member k = (water model k // n_gcm, GCM k % n_gcm).
"""

import warnings

import numpy as np

MIN_VALID = 16


def member_groups(n_wm, n_gcm):
    """Index arrays (water model of each member, GCM of each member) for members ordered water model major."""
    k = np.arange(n_wm * n_gcm)
    return k // n_gcm, k % n_gcm


def group_signs(change, group, n_groups):
    """(n_groups, series) sign of the median change over the valid members of each group (NaN when the group has no valid member)."""
    out = np.full((n_groups, change.shape[1]), np.nan)
    for g in range(n_groups):
        sel = change[group == g]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(sel, axis=0)
        out[g] = np.where(np.isnan(sel).all(axis=0), np.nan, np.sign(med))
    return out


def classify_extended(change, mult_lo, mult_hi, wm_of, gcm_of, change_pct=10.0, min_sign=14, var_factor=1.5, min_gcm=4, min_wm=3):
    """Classes of every series under three agreement rules.

    Common: median change over the valid members; `below_min` when fewer than 16 members are valid. A series is
      limited_change      |median change| < change_pct (whatever the agreement);
      wetter / drier      |median change| >= change_pct, the median has the sign, and the agreement rule holds;
      model_disagreement  |median change| >= change_pct but the agreement rule fails.
    Rules: members (at least `min_sign` members with that sign), gcm (the sign of the median of at least `min_gcm` GCMs), ghm (the sign of
    the median of at least `min_wm` water models). Returns {rule: dict of boolean arrays} plus 'more_variable' and 'below_min'.
    """
    valid = ~np.isnan(change)
    n_valid = valid.sum(0)
    below = n_valid < MIN_VALID
    with np.errstate(all="ignore"):
        med = np.nanmedian(np.where(valid, change, np.nan), axis=0)
    n_pos = np.nansum(np.where(valid, change > 0, 0), axis=0)
    n_neg = np.nansum(np.where(valid, change < 0, 0), axis=0)
    gs = group_signs(change, gcm_of, int(gcm_of.max()) + 1)
    ws = group_signs(change, wm_of, int(wm_of.max()) + 1)
    k_gcm_pos, k_gcm_neg = np.nansum(gs > 0, axis=0), np.nansum(gs < 0, axis=0)
    k_wm_pos, k_wm_neg = np.nansum(ws > 0, axis=0), np.nansum(ws < 0, axis=0)
    with np.errstate(all="ignore"):
        m_lo, m_hi = np.nanmedian(mult_lo, axis=0), np.nanmedian(mult_hi, axis=0)
    big_up, big_dn = (med >= change_pct) & ~below, (med <= -change_pct) & ~below
    limited = (np.abs(med) < change_pct) & ~below
    agree = {"members": (n_pos >= min_sign, n_neg >= min_sign), "gcm": (k_gcm_pos >= min_gcm, k_gcm_neg >= min_gcm),
             "ghm": (k_wm_pos >= min_wm, k_wm_neg >= min_wm)}
    out = {}
    for rule, (up_ok, dn_ok) in agree.items():
        wet, dry = big_up & up_ok, big_dn & dn_ok
        out[rule] = {"wetter": wet, "drier": dry, "limited_change": limited, "model_disagreement": (big_up | big_dn) & ~(wet | dry),
                     "below_min": below}
    out["more_variable"] = (m_lo >= var_factor) & (m_hi >= var_factor) & ~below
    out["median_change"], out["n_valid"] = med, n_valid
    return out
