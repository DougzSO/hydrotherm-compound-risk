"""FAO-56 Example 18 (Uccle, 6 July) against the Penman-Monteith core (gate G1 of X1, D176).

Source: Allen et al. (1998), FAO Irrigation and Drainage Paper 56, Chapter 4, Example 18; the printed values below were
supplied by the author in the command (nothing was fetched). Inputs: Tmax 21.5 C, Tmin 12.3 C, wind 2.78 m/s at 10 m,
latitude 50.80 N, altitude 100 m, day 187. The production code takes the daily mean relative humidity and rsds; Example 18
starts from RHmax and RHmin and from sunshine hours, so the test feeds the core with the example's ea (through the
humidity that gives it) and its Rs. Printed results: P 100.1 kPa; gamma 0.0666; Delta 0.122; ea 1.409 kPa; Ra 41.09;
Rs 22.07; Rso 30.90; Rns 17.00; Rnl 3.71; Rn 13.28 MJ m-2 d-1; u2 2.08 m/s; ETo 3.88 mm/d (printed as 3.9).
Tolerances: ETo 0.03 mm/d, Rn 0.05 MJ, Delta and gamma 0.001 (as fixed by the author); Ra, Rso, Rns, Rnl 0.05, P 0.05, u2 0.01.
"""

import pytest

from craei.hazards import pet

TMAX, TMIN, U10, LAT, Z, DOY = 21.5, 12.3, 2.78, 50.80, 100.0, 187
RS, EA = 22.07, 1.409
ALBEDO = 0.23


def _ra():
    return pet.extraterrestrial_radiation(LAT, DOY)


def test_pressure_gamma_delta_wind_and_radiation_terms_of_example_18():
    tmean = (TMAX + TMIN) / 2
    assert float(pet.atmospheric_pressure(Z)) == pytest.approx(100.1, abs=0.05)
    assert float(pet.psychrometric_constant(Z)) == pytest.approx(0.0666, abs=0.001)
    assert float(pet.slope_vapour_pressure_curve(tmean)) == pytest.approx(0.122, abs=0.001)
    assert float(pet.wind_speed_2m(U10, 10.0)) == pytest.approx(2.08, abs=0.01)
    ra = float(_ra())
    assert ra == pytest.approx(41.09, abs=0.05)
    rso = (0.75 + 2e-5 * Z) * ra
    assert rso == pytest.approx(30.90, abs=0.05)
    assert (1 - ALBEDO) * RS == pytest.approx(17.00, abs=0.05)
    rnl = float(pet.net_longwave_radiation(TMAX, TMIN, EA, RS, rso))
    assert rnl == pytest.approx(3.71, abs=0.05)
    assert (1 - ALBEDO) * RS - rnl == pytest.approx(13.28, abs=0.05)


def test_eto_of_example_18_through_the_production_function():
    # The humidity that reproduces the example's ea under the production convention ea = RH/100 * mean(e0(Tmax), e0(Tmin)).
    es = (float(pet.saturation_vapour_pressure(TMAX)) + float(pet.saturation_vapour_pressure(TMIN))) / 2
    rh = 100.0 * EA / es
    eto = float(pet.penman_monteith_pet(TMAX, TMIN, RS, U10, rh, _ra(), altitude_m=Z, wind_height_m=10.0,
                                        albedo=ALBEDO, soil_heat_flux_mj=0.0))
    assert eto == pytest.approx(3.88, abs=0.03)
