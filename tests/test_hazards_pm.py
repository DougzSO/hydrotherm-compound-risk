"""FAO-56 Penman-Monteith (G1, X1): every equation against values computed independently with `math`.

No worked ETo example of FAO-56 is in the scope (docs/refs has only Example 8, Ra, checked in
test_hazards_pet.py), so the reference values below come from the equations written out again in scalar
form, not from the module under test.
"""

import math

import numpy as np
import pytest

from craei.hazards import pet

T = dict(tmax=30.0, tmin=20.0, rs_w=231.5, u10=3.0, rh=70.0, lat=-15.0, doy=15)


def test_saturation_vapour_pressure_eq11():
    assert pet.saturation_vapour_pressure(25.0) == pytest.approx(0.6108 * math.exp(17.27 * 25.0 / 262.3), rel=1e-12)
    assert pet.saturation_vapour_pressure(0.0) == pytest.approx(0.6108, rel=1e-12)


def test_slope_eq13():
    t = 22.5
    es = 0.6108 * math.exp(17.27 * t / (t + 237.3))
    assert pet.slope_vapour_pressure_curve(t) == pytest.approx(4098.0 * es / (t + 237.3) ** 2, rel=1e-12)


def test_pressure_and_gamma_by_altitude_eq7_eq8():
    for z in (0.0, 500.0, 1000.0):
        p = 101.3 * ((293.0 - 0.0065 * z) / 293.0) ** 5.26
        assert pet.atmospheric_pressure(z) == pytest.approx(p, rel=1e-12)
        assert pet.psychrometric_constant(z) == pytest.approx(0.665e-3 * p, rel=1e-12)
    assert pet.atmospheric_pressure(0.0) == pytest.approx(101.3)
    assert pet.psychrometric_constant(500.0) < pet.psychrometric_constant(0.0)


def test_wind_height_conversion_eq47():
    factor = 4.87 / math.log(67.8 * 10.0 - 5.42)
    assert pet.wind_speed_2m(3.0, 10.0) == pytest.approx(3.0 * factor, rel=1e-12)
    assert factor == pytest.approx(0.748, abs=1e-3)
    assert pet.wind_speed_2m(3.0, 2.0) == pytest.approx(3.0 * 4.87 / math.log(67.8 * 2.0 - 5.42), rel=1e-12)


def test_net_longwave_eq39():
    tx, tn, ea, rs, rso = 30.0, 20.0, 1.9, 17.0, 24.0
    expected = (
        4.903e-9 * (((tx + 273.16) ** 4 + (tn + 273.16) ** 4) / 2.0)
        * (0.34 - 0.14 * math.sqrt(ea)) * (1.35 * (rs / rso) - 0.35)
    )
    assert pet.net_longwave_radiation(tx, tn, ea, rs, rso) == pytest.approx(expected, rel=1e-12)
    # Rs/Rso is limited to 1: a cloud-free overshoot gives the same Rnl as Rs = Rso.
    assert pet.net_longwave_radiation(tx, tn, ea, 30.0, rso) == pytest.approx(
        pet.net_longwave_radiation(tx, tn, ea, rso, rso), rel=1e-12)


def _scalar_eto(tmax, tmin, rs_w, u10, rh, lat, doy, z, albedo=0.23, g=0.0, wind_height=10.0):
    """FAO-56 Eq. 6 written out in scalars (independent of the vectorized module)."""
    rs = rs_w * 0.0864
    tmean = (tmax + tmin) / 2

    def e0(t):
        return 0.6108 * math.exp(17.27 * t / (t + 237.3))

    es = (e0(tmax) + e0(tmin)) / 2
    ea = rh / 100 * es
    delta = 4098 * e0(tmean) / (tmean + 237.3) ** 2
    p = 101.3 * ((293 - 0.0065 * z) / 293) ** 5.26
    gamma = 0.000665 * p
    phi = math.radians(lat)
    dr = 1 + 0.033 * math.cos(2 * math.pi * doy / 365)
    decl = 0.409 * math.sin(2 * math.pi * doy / 365 - 1.39)
    ws = math.acos(-math.tan(phi) * math.tan(decl))
    ra = (24 * 60 / math.pi * 0.0820 * dr
          * (ws * math.sin(phi) * math.sin(decl) + math.cos(phi) * math.cos(decl) * math.sin(ws)))
    rso = (0.75 + 2e-5 * z) * ra
    rnl = (4.903e-9 * ((tmax + 273.16) ** 4 + (tmin + 273.16) ** 4) / 2
           * (0.34 - 0.14 * math.sqrt(ea)) * (1.35 * min(rs / rso, 1.0) - 0.35))
    rn = (1 - albedo) * rs - rnl
    u2 = u10 * 4.87 / math.log(67.8 * wind_height - 5.42)
    eto = (0.408 * delta * (rn - g) + gamma * 900 / (tmean + 273) * u2 * (es - ea)) / (
        delta + gamma * (1 + 0.34 * u2))
    return max(eto, 0.0)


def _module_eto(z=500.0, **kw):
    ra = pet.extraterrestrial_radiation(T["lat"], T["doy"])
    args = dict(altitude_m=z, wind_height_m=10.0, albedo=0.23, soil_heat_flux_mj=0.0)
    args.update(kw)
    return float(pet.penman_monteith_pet(T["tmax"], T["tmin"], T["rs_w"] * 0.0864, T["u10"], T["rh"], ra, **args))


def test_penman_monteith_matches_independent_scalar_calculation():
    for z in (0.0, 500.0, 1000.0):
        expected = _scalar_eto(T["tmax"], T["tmin"], T["rs_w"], T["u10"], T["rh"], T["lat"], T["doy"], z)
        assert _module_eto(z) == pytest.approx(expected, rel=1e-10)
    assert 3.0 < _module_eto() < 7.0  # a hot humid summer day in the tropics, mm d-1


def test_penman_monteith_assumptions_are_arguments():
    base = _module_eto()
    assert _module_eto(albedo=0.30) < base
    assert _module_eto(soil_heat_flux_mj=1.0) < base
    expected = _scalar_eto(T["tmax"], T["tmin"], T["rs_w"], T["u10"], T["rh"], T["lat"], T["doy"], 500.0,
                           wind_height=2.0)
    assert _module_eto(wind_height_m=2.0) == pytest.approx(expected, rel=1e-10)


def test_penman_monteith_truncates_at_zero_and_limits_tmin_to_tmax():
    ra = pet.extraterrestrial_radiation(-15.0, 15)
    kw = dict(altitude_m=500.0, wind_height_m=10.0, albedo=0.23, soil_heat_flux_mj=0.0)
    dark_cold = pet.penman_monteith_pet(2.0, 1.0, 0.0, 0.0, 100.0, ra, **kw)
    assert float(dark_cold) >= 0.0
    swapped = pet.penman_monteith_pet(25.0, 28.0, 15.0, 2.0, 60.0, ra, **kw)
    equal = pet.penman_monteith_pet(25.0, 25.0, 15.0, 2.0, 60.0, ra, **kw)
    assert float(swapped) == pytest.approx(float(equal))


def test_penman_monteith_vectorizes_over_days_and_cells():
    lat = np.array([[-5.0, -25.0]])
    doy = np.array([[10], [200]])
    ra = pet.extraterrestrial_radiation(lat, doy)
    kw = dict(altitude_m=500.0, wind_height_m=10.0, albedo=0.23, soil_heat_flux_mj=0.0)
    out = pet.penman_monteith_pet(np.full((2, 2), 28.0), np.full((2, 2), 18.0), np.full((2, 2), 18.0),
                                  np.full((2, 2), 2.5), np.full((2, 2), 65.0), ra, **kw)
    assert out.shape == (2, 2) and np.isfinite(out).all()
    one = pet.penman_monteith_pet(28.0, 18.0, 18.0, 2.5, 65.0, ra[1, 1], **kw)
    assert out[1, 1] == pytest.approx(float(one), rel=1e-12)
