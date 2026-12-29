"""Standalone AtmosphereComp tests (no OpenMDAO required)."""
import sys

import numpy as np
import pytest

from standard_atmosphere import AtmosphereComp

H = np.array([-2000.0, 500.0, 8000.0, 15000.0, 25000.0, 40000.0, 95000.0])


def test_no_openmdao_import():
    import standard_atmosphere  # noqa: F401
    assert "openmdao" not in sys.modules or "standard_atmosphere.openmdao_comp" in sys.modules


def test_reference_values():
    # USSA-1976 tabulated: sea level and 11 km geopotential tropopause
    z11 = 11000.0 * 6356766.0 / (6356766.0 - 11000.0)
    o = AtmosphereComp(num_nodes=2).evaluate([0.0, z11])
    np.testing.assert_allclose([o["p"][0], o["T"][0]], [101325.0, 288.15], rtol=1e-14)
    np.testing.assert_allclose(o["rho"][0], 1.225, rtol=1e-4)
    np.testing.assert_allclose(o["a"][0], 340.294, rtol=1e-5)
    np.testing.assert_allclose(o["mu"][0], 1.7894e-5, rtol=1e-4)
    np.testing.assert_allclose([o["p"][1], o["T"][1]], [22632.06, 216.65], rtol=1e-5)


def test_bounds_check():
    with pytest.raises(ValueError):
        AtmosphereComp(check_bounds=True).evaluate([90000.0])
    with pytest.raises(ValueError):
        AtmosphereComp().evaluate([np.nan])


def test_partials_complex_step():
    atm = AtmosphereComp(num_nodes=len(H))
    J = atm.partials(H)
    step = 1e-30
    o = atm.evaluate(H + 1j * step)
    for k in AtmosphereComp.OUTPUTS:
        np.testing.assert_allclose(J[k, "h"], o[k].imag / step, rtol=1e-12, atol=0)


# ------------------------------------------------------------ smoothing

R_E = AtmosphereComp.R_EARTH
HB = AtmosphereComp.H_BASE[1:]                        # boundaries (geopotential)
ZB = R_E * HB / (R_E - HB)                            # ... as geometric altitude
DL = np.diff(AtmosphereComp.L_BASE)


def test_exact_mode_unchanged():
    # Independent closed-form check of the exact (d=0) model in two layers
    atm = AtmosphereComp(num_nodes=2)
    o = atm.evaluate(R_E * np.array([5000.0, 15000.0]) / (R_E - np.array([5000.0, 15000.0])))
    T5 = 288.15 - 0.0065 * 5000.0
    p5 = 101325.0 * (288.15 / T5) ** (9.80665 / (287.05287 * -0.0065))
    np.testing.assert_allclose([o["T"][0], o["p"][0]], [T5, p5], rtol=1e-13)
    np.testing.assert_allclose(o["T"][1], 216.65, rtol=1e-13)


@pytest.mark.parametrize("d", [50.0, 200.0, 1000.0])
def test_smooth_c1_across_boundaries(d):
    atm = AtmosphereComp(num_nodes=1, smooth_width=d)
    exact = AtmosphereComp(num_nodes=1)
    eps = 1e-6
    for Hb in HB:
        for Hedge in (Hb - d, Hb, Hb + d):                 # fillet edges and centre
            z = R_E * np.array([Hedge - eps, Hedge + eps]) / (R_E - np.array([Hedge - eps, Hedge + eps]))
            J = AtmosphereComp(num_nodes=2, smooth_width=d).partials(z)
            o = AtmosphereComp(num_nodes=2, smooth_width=d).evaluate(z)
            # scale for the slope tolerance: exact-model slopes either side of Hb
            zs = R_E * np.array([Hb - 2 * d, Hb + 2 * d]) / (R_E - np.array([Hb - 2 * d, Hb + 2 * d]))
            Js = AtmosphereComp(num_nodes=2).partials(zs)
            for k in AtmosphereComp.OUTPUTS:
                scale = np.max(np.abs(Js[k, "h"]))
                np.testing.assert_allclose(o[k][0], o[k][1], rtol=1e-9)
                assert abs(J[k, "h"][0] - J[k, "h"][1]) <= 1e-6 * scale, (k, Hb, Hedge)
    # Exact model really does have a slope jump (sanity check of the test)
    z = R_E * np.array([11000.0 - 1e-3, 11000.0 + 1e-3]) / (R_E - np.array([11000.0 - 1e-3, 11000.0 + 1e-3]))
    Je = AtmosphereComp(num_nodes=2).partials(z)
    assert abs(Je["T", "h"][0] - Je["T", "h"][1]) > 1e-3


@pytest.mark.parametrize("d", [200.0, 1000.0])
def test_smooth_temperature_error_bound(d):
    H = np.linspace(-1000.0, 90000.0, 40001)
    z = R_E * H / (R_E - H)
    Ts = AtmosphereComp(num_nodes=H.size, smooth_width=d).evaluate(z)["T"]
    Te = AtmosphereComp(num_nodes=H.size).evaluate(z)["T"]
    err = np.abs(Ts - Te)
    assert err.max() <= np.max(np.abs(DL)) * d / 4 * (1 + 1e-9)
    # exact outside the fillets
    outside = np.all(np.abs(H[:, None] - HB[None, :]) > d + 1e-6, axis=1)
    np.testing.assert_allclose(Ts[outside], Te[outside], rtol=1e-13)


@pytest.mark.parametrize("d", [200.0, 1000.0])
def test_smooth_hydrostatic_and_complex_step(d):
    # nodes inside each fillet (both D<0 and D>0 branches) plus layer interiors
    Hn = np.concatenate([HB - 0.6 * d, HB + 0.3 * d, [-2000.0, 5000.0, 95000.0]])
    z = R_E * Hn / (R_E - Hn)
    atm = AtmosphereComp(num_nodes=z.size, smooth_width=d)
    J = atm.partials(z)
    o = atm.evaluate(z + 1j * 1e-30)
    for k in AtmosphereComp.OUTPUTS:
        np.testing.assert_allclose(J[k, "h"], o[k].imag / 1e-30, rtol=1e-10)
    # hydrostatic consistency: dp/dz = -rho * g0 * dH/dz
    oo = atm.evaluate(z)
    np.testing.assert_allclose(J["p", "h"], -oo["rho"] * 9.80665 * (R_E / (R_E + z)) ** 2, rtol=1e-12)


def test_smooth_pressure_close_to_exact():
    H = np.linspace(0.0, 86000.0, 2001)
    z = R_E * H / (R_E - H)
    ps = AtmosphereComp(num_nodes=H.size, smooth_width=200.0).evaluate(z)["p"]
    pe = AtmosphereComp(num_nodes=H.size).evaluate(z)["p"]
    assert np.max(np.abs(ps / pe - 1.0)) < 1e-3


def test_smooth_width_validation():
    with pytest.raises(ValueError):
        AtmosphereComp(smooth_width=2500.0).evaluate([0.0])
