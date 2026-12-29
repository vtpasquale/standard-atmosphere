"""AirData tests (no OpenMDAO)."""
import numpy as np
import pytest

from standard_atmosphere import AirData, Atmosphere
from standard_atmosphere.airdata import _A0, _pitot_ratio

ALL = tuple(AirData.OUTPUT_INFO)


def _state(z, V, dT=0.0):
    atm = Atmosphere(num_nodes=np.size(z)).evaluate(z, dT)
    return dict(V=np.asarray(V, float), **atm)


def test_inputs_follow_outputs():
    assert AirData(outputs=("mach",))._requested_inputs() == ("V", "a")
    assert AirData(outputs=("q", "re"))._requested_inputs() == ("V", "rho", "mu")
    assert AirData()._requested_inputs() == tuple(AirData.INPUT_INFO)
    with pytest.raises(ValueError):
        AirData(outputs=("mach", "alpha"))


def test_sea_level_cas_eas_tas_equal():
    V = np.array([0.0, 50.0, 200.0, 300.0, 400.0, 700.0])
    o = AirData(num_nodes=V.size).evaluate(**_state(np.zeros(V.size), V))
    np.testing.assert_allclose(o["eas"], V, rtol=1e-12)
    np.testing.assert_allclose(o["cas"], V, rtol=1e-12, atol=1e-12)


def test_known_values():
    s = _state(np.array([0.0, 0.0, 11000.0]), np.array([_A0, 2 * _A0, 250.0]))
    o = AirData(num_nodes=3).evaluate(**s)
    np.testing.assert_allclose(o["mach"][:2], [1.0, 2.0], rtol=1e-14)
    # isentropic p0/p at M = 1 and Rayleigh pitot p02/p1 at M = 2 (NACA 1135)
    np.testing.assert_allclose(o["pt"][0] / s["p"][0], 1.892929, rtol=1e-6)
    np.testing.assert_allclose((o["qc"][1] + s["p"][1]) / s["p"][1], 5.640441, rtol=1e-6)
    np.testing.assert_allclose(o["Tt"] / s["T"], 1 + 0.2 * o["mach"] ** 2, rtol=1e-12)
    np.testing.assert_allclose(o["q"], 0.5 * s["rho"] * s["V"] ** 2, rtol=1e-14)
    np.testing.assert_allclose(o["re"], s["rho"] * s["V"] / s["mu"], rtol=1e-14)
    # at altitude: EAS < CAS < TAS (compressibility correction)
    assert o["eas"][2] < o["cas"][2] < s["V"][2]


def test_pitot_ratio_c1_at_mach_one():
    M = np.array([1.0 - 1e-9, 1.0 + 1e-9])
    P, dP, _ = _pitot_ratio(M)
    np.testing.assert_allclose(P[0], P[1], rtol=1e-8)
    np.testing.assert_allclose(dP[0], dP[1], rtol=1e-7)


def test_supersonic_cas_round_trip():
    # sea level: supersonic CAS must reproduce TAS through the Newton inverse
    V = np.linspace(1.01, 4.0, 25) * _A0
    o = AirData(num_nodes=V.size, outputs=("cas",)).evaluate(**_state(np.zeros(V.size), V))
    np.testing.assert_allclose(o["cas"], V, rtol=1e-13)


@pytest.mark.parametrize("z", [0.0, 9000.0, 20000.0])
def test_partials_complex_step(z):
    V = np.array([1.0, 80.0, 250.0, 330.0, 360.0, 600.0, 1200.0])
    s = _state(np.full(V.size, z), V, dT=7.0)
    ad = AirData(num_nodes=V.size)
    J = ad.partials(**s)
    step = 1e-30
    for i in AirData.INPUT_INFO:
        sc = {k: v.astype(complex) for k, v in s.items()}
        sc[i] = sc[i] + 1j * step
        o = ad.evaluate(**sc)
        for n in ALL:
            if i in AirData.OUTPUT_INFO[n][2]:
                np.testing.assert_allclose(J[n, i], o[n].imag / step, rtol=1e-9,
                                           err_msg=f"d{n}/d{i} at z={z}")
            else:
                assert (n, i) not in J


def test_cas_partials_at_zero_speed_limit():
    s = _state(np.array([8000.0, 8000.0]), np.array([0.0, 1e-6]))
    J = AirData(num_nodes=2, outputs=("cas",)).partials(**s)
    for i in ("V", "p", "a"):
        np.testing.assert_allclose(J["cas", i][0], J["cas", i][1], rtol=1e-9, atol=1e-8)
    np.testing.assert_allclose(J["cas", "V"][0], np.sqrt(s["rho"][0] / Atmosphere.RHO0_SL), rtol=1e-12)
