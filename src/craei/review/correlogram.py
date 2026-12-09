"""Distance helpers and the correlogram of SPI-12 between hydro basins and thermal cells (review block A4, D225). Pure functions."""

import numpy as np

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km; inputs broadcast (degrees)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def pair_correlation(a, b):
    """Pearson correlation of every row of `a` (J, T) with every row of `b` (C, T): (J, C); NaN for constant rows."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    za = a - a.mean(axis=1, keepdims=True)
    zb = b - b.mean(axis=1, keepdims=True)
    na, nb = np.sqrt((za ** 2).sum(axis=1)), np.sqrt((zb ** 2).sum(axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return (za @ zb.T) / (na[:, None] * nb[None, :])


def band_index(dist, edges):
    """Band number of each distance: band k is [edges[k], edges[k+1]); the last edge starts an open band [edges[-1], inf)."""
    return np.digitize(dist, edges[1:], right=False)


def band_lift(fh, fc, wh, wc, mask, idx=None):
    """Pooled co-occurrence lift of two sets of drought flags in the pairs of `mask`.

    lift = sum_jc w_j w_c P(j and c) / sum_jc w_j w_c P(j) P(c); 1 = independence. `fh` (J, T) and `fc` (C, T) boolean, `mask` (J, C)
    boolean, `idx` optional (T',) resampling of the months.
    """
    fh = np.asarray(fh, dtype=float)
    fc = np.asarray(fc, dtype=float)
    if idx is not None:
        fh, fc = fh[:, idx], fc[:, idx]
    a = fh * np.asarray(wh, dtype=float)[:, None]
    b = fc * np.asarray(wc, dtype=float)[:, None]
    m = np.asarray(mask, dtype=float)
    num = (a * (m @ b)).sum() / fh.shape[1]
    den = (np.asarray(wh) * fh.mean(axis=1)) @ m @ (np.asarray(wc) * fc.mean(axis=1))
    return float(num / den) if den > 0 else float("nan")
