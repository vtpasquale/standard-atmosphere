"""Input shapes, broadcasting and call syntax for the pure classes."""
import numpy as np
import pytest

from standard_atmosphere import AirData, Atmosphere


def test_scalar_in_scalar_out():
    o = Atmosphere()(10000.0)
    assert all(np.ndim(v) == 0 for v in o.values())
    J = Atmosphere().partials(10000.0)
    assert all(np.ndim(v) == 0 for v in J.values())
    assert float(o["T"]) == pytest.approx(223.252, abs=1e-3)


def test_call_equals_evaluate():
    atm = Atmosphere(smooth_width=200.0, outputs="all")
    h = np.linspace(0.0, 30000.0, 7)
    a, b = atm(h, dT=5.0), atm.evaluate(h, dT=5.0)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_grid_and_broadcasting():
    h = np.linspace(0.0, 20000.0, 5)
    dT = np.array([-10.0, 0.0, 10.0])
    o = Atmosphere(outputs="all")(h[:, None], dT=dT[None, :])     # (5, 3) grid
    J = Atmosphere(outputs="all").partials(h[:, None], dT=dT[None, :])
    assert all(v.shape == (5, 3) for v in o.values())
    assert all(v.shape == (5, 3) for v in J.values())
    ref = Atmosphere(outputs="all")(np.repeat(h, 3), dT=np.tile(dT, 5))
    for k in o:
        np.testing.assert_array_equal(o[k].ravel(), ref[k])
    # p does not depend on dT: constant along the dT axis, still full shape
    np.testing.assert_array_equal(o["p"][:, 0], o["p"][:, 2])


def test_airdata_call_with_atmosphere_dict():
    s = Atmosphere()(np.array([0.0, 10000.0]))
    o = AirData()(V=250.0, **s)                     # V broadcasts; extra keys ignored
    assert o["mach"].shape == (2,)
    o1 = AirData(outputs=("mach",))(V=250.0, a=340.0)
    assert np.ndim(o1["mach"]) == 0
    with pytest.raises(TypeError, match="Missing input"):
        AirData(outputs=("re",))(V=250.0, rho=1.2)
