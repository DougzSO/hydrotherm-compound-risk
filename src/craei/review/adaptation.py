"""Adaptation configurations of the thermal fleet (review block A3, D225). Pure functions.

A configuration gives a capacity weight per cell for the drought series and another for the heat series; the monthly share series are
weighted sums of the per-cell flags. Metrics follow the hedge definitions (variant A thresholds from the configuration's own baseline,
variant B own P90 of each period).
"""

import numpy as np

from craei.exposure import hedge
from craei.review.correlogram import haversine_km


def nearest_outside(src_lat, src_lon, dst_lat, dst_lon):
    """Index into the destination arrays of the nearest destination cell of every source cell (great-circle)."""
    d = haversine_km(np.asarray(src_lat)[:, None], np.asarray(src_lon)[:, None],
                     np.asarray(dst_lat)[None, :], np.asarray(dst_lon)[None, :])
    return d.argmin(axis=1), d.min(axis=1)


def share(flags, w):
    """Capacity share of the cells in drought or heat per month: flags (n_cells, T), weights (n_cells,); needs a positive total weight."""
    return hedge.weighted_share(flags, w)


def compare(h_base, t_base, h_fut, t_fut):
    """Metrics of one hydro series against one thermal series, baseline versus future (one GCM, one scenario)."""
    qh, qt = hedge.p90_threshold(h_base), hedge.p90_threshold(t_base)
    a_b = hedge.joint_metrics(hedge.events(h_base, qh), hedge.events(t_base, qt))
    a_f = hedge.joint_metrics(hedge.events(h_fut, qh), hedge.events(t_fut, qt))
    b_b = hedge.joint_metrics(hedge.events(h_base, hedge.p90_threshold(h_base)), hedge.events(t_base, hedge.p90_threshold(t_base)))
    b_f = hedge.joint_metrics(hedge.events(h_fut, hedge.p90_threshold(h_fut)), hedge.events(t_fut, hedge.p90_threshold(t_fut)))
    dec = hedge.decompose_delta(a_b, a_f)
    return {"P_HT_A_base": float(a_b["P_HT"]), "P_HT_A_fut": float(a_f["P_HT"]), "dP_HT_A": float(dec["dP_HT"]),
            "dP_HT_marginal": float(dec["marginal"]), "dP_HT_dependence": float(dec["dependence"]),
            "P_T_given_H_A_base": float(a_b["P_T_given_H"]), "P_T_given_H_A_fut": float(a_f["P_T_given_H"]),
            "D_B_base": float(b_b["D"]), "D_B_fut": float(b_f["D"]), "dD_B": float(b_f["D"] - b_b["D"])}


def exposed_gw(t_share, capacity_mw):
    """Mean exposed capacity (GW) over the months: mean share times the capacity of the series."""
    return float(np.mean(t_share) * capacity_mw / 1000.0)
