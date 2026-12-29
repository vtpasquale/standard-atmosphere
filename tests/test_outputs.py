"""Output selection, ISA + dT, and derived properties (no OpenMDAO)."""
import numpy as np
import pytest

from standard_atmosphere import Atmosphere

R_E = Atmosphere.R_EARTH
ALL = tuple(Atmosphere.OUTPUT_INFO)
H = np.array([-2000.0, 0.0, 5000.0, 10850.0, 11100.0, 25000.0, 47100.0, 60000.0, 95000.0])
Z = R_E * H / (R_E - H)


def test_default_and_selection():
    assert tuple(Atmosphere().evaluate([0.0])) == Atmosphere.DEFAULT_OUTPUTS
    assert tuple(Atmosphere(outputs=("a", "rho")).evaluate([0.0])) == ("a", "rho")
    assert tuple(Atmosphere(outputs="all").evaluate([0.0])) == ALL
    J = Atmosphere(outputs=("p", "theta")).partials([0.0])
    assert set(J) == {("p", "h"), ("theta", "h"), ("theta", "dT")}
    with pytest.raises(ValueError, match="Unknown output"):
        Atmosphere(outputs=("rho", "Mach"))
    with pytest.raises(ValueError):
        Atmosphere(outputs="rho")


def test_sea_level_reference_values():
    o = Atmosphere(outputs="all").evaluate([0.0])
    np.testing.assert_allclose([o["theta"][0], o["delta"][0], o["sigma"][0]], 1.0, rtol=1e-14)
    np.testing.assert_allclose(o["H"][0], 0.0, atol=1e-12)
    np.testing.assert_allclose(o["nu"][0], 1.4607e-5, rtol=1e-4)     # USSA-76 table
    np.testing.assert_allclose(o["k"][0], 2.5326e-2, rtol=1e-4)      # USSA-76 table
    np.testing.assert_allclose(o["mfp"][0], 6.6328e-8, rtol=1e-4)    # USSA-76 table


def test_derived_consistency():
    o = Atmosphere(num_nodes=H.size, outputs="all").evaluate(Z)
    np.testing.assert_allclose(o["nu"], o["mu"] / o["rho"], rtol=1e-14)
    np.testing.assert_allclose(o["H"], H, rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(o["sigma"], o["delta"] / o["theta"], rtol=1e-14)


def test_dT_pressure_altitude_convention():
    std = Atmosphere(num_nodes=H.size, outputs="all").evaluate(Z)
    hot = Atmosphere(num_nodes=H.size, outputs="all").evaluate(Z, dT=15.0)
    np.testing.assert_allclose(hot["T"], std["T"] + 15.0, rtol=1e-14)
    np.testing.assert_array_equal(hot["p"], std["p"])
    np.testing.assert_array_equal(hot["delta"], std["delta"])
    np.testing.assert_allclose(hot["rho"], std["rho"] * std["T"] / hot["T"], rtol=1e-14)
    # per-node offsets
    dT = np.linspace(-20.0, 20.0, H.size)
    o = Atmosphere(num_nodes=H.size).evaluate(Z, dT=dT)
    np.testing.assert_allclose(o["T"], std["T"] + dT, rtol=1e-14)


@pytest.mark.parametrize("d", [0.0, 200.0])
def test_all_partials_complex_step(d):
    atm = Atmosphere(num_nodes=H.size, smooth_width=d, outputs="all")
    dT = np.linspace(-10.0, 25.0, H.size)
    J = atm.partials(Z, dT)
    step = 1e-30
    oh = atm.evaluate(Z + 1j * step, dT)
    oT = atm.evaluate(Z, dT + 1j * step)
    for n in ALL:
        np.testing.assert_allclose(J[n, "h"], oh[n].imag / step, rtol=1e-10, atol=1e-300,
                                   err_msg=f"d{n}/dh")
        if atm.depends_on_dT(n):
            np.testing.assert_allclose(J[n, "dT"], oT[n].imag / step, rtol=1e-10,
                                       err_msg=f"d{n}/ddT")
        else:
            assert (n, "dT") not in J
            np.testing.assert_array_equal(oT[n].imag, 0.0)
