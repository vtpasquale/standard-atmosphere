import numpy as np
import pytest

om = pytest.importorskip("openmdao.api")
from openmdao.utils.assert_utils import assert_check_partials

from standard_atmosphere import Atmosphere, AtmosphereComp

R_E = Atmosphere.R_EARTH


def _prob(**opts):
    p = om.Problem()
    p.model.add_subsystem("atm", AtmosphereComp(**opts), promotes=["*"])
    p.setup(force_alloc_complex=True)
    return p


@pytest.mark.parametrize("d", [0.0, 200.0])
def test_matches_numpy_class_and_partials(d):
    H = np.array([-2000.0, 5000.0, 10850.0, 11000.0, 11150.0, 19900.0, 47100.0, 95000.0])
    z = R_E * H / (R_E - H)
    p = _prob(num_nodes=z.size, smooth_width=d)
    p.set_val("h", z)
    p.run_model()
    ref = Atmosphere(smooth_width=d).evaluate(z)
    for k in Atmosphere.DEFAULT_OUTPUTS:
        np.testing.assert_array_equal(p.get_val(k), ref[k])
    data = p.check_partials(method="cs", out_stream=None)
    assert_check_partials(data, atol=1e-12, rtol=1e-9)


def test_default_is_smoothed():
    assert AtmosphereComp().options["smooth_width"] == 200.0


def test_all_outputs_with_dT_partials():
    H = np.array([0.0, 10900.0, 11100.0, 30000.0, 47100.0])
    z = R_E * H / (R_E - H)
    p = _prob(num_nodes=z.size, outputs="all")
    p.set_val("h", z)
    p.set_val("dT", 12.0)
    p.run_model()
    data = p.check_partials(method="cs", out_stream=None)
    assert_check_partials(data, atol=1e-12, rtol=1e-9)
    # outputs independent of dT have no declared dT partial
    subjacs = p.model.atm._subjacs_info
    assert not any(of.endswith(".p") and wrt.endswith(".dT") for of, wrt in subjacs)


def test_selected_outputs_only():
    p = _prob(num_nodes=2, outputs=("rho", "a"))
    names = [n.split(".")[-1] for n, _ in p.model.atm.list_outputs(out_stream=None)]
    assert names == ["rho", "a"]


def test_atmosphere_to_airdata_chain_totals():
    from standard_atmosphere import AirDataComp
    nn = 6
    p = om.Problem()
    p.model.add_subsystem("atm", AtmosphereComp(num_nodes=nn), promotes=["*"])
    p.model.add_subsystem("air", AirDataComp(num_nodes=nn), promotes=["*"])
    p.setup(force_alloc_complex=True)
    p.set_val("h", np.array([0.0, 3000.0, 10950.0, 11050.0, 15000.0, 20000.0]))
    p.set_val("V", np.array([60.0, 150.0, 250.0, 300.0, 450.0, 700.0]))
    p.set_val("dT", 10.0)
    p.run_model()
    # air-data partials reach ~1e12 (unit Reynolds number), so rely on rtol;
    # older OpenMDAO versions fail if either atol or rtol is exceeded
    assert_check_partials(p.check_partials(method="cs", out_stream=None),
                          atol=1e-3, rtol=1e-9)
    of = ["mach", "q", "re", "eas", "Tt", "pt", "qc", "cas"]
    data = p.check_totals(of=of, wrt=["h", "V", "dT"], method="cs", out_stream=None)
    for key, d in data.items():
        scale = np.abs(d["J_fd"]).max()
        assert d["abs error"].forward <= 1e-9 * max(scale, 1e-30), key


def test_size_inferred_from_connection():
    from standard_atmosphere import AirDataComp
    n = 5
    p = om.Problem()
    ivc = p.model.add_subsystem("ivc", om.IndepVarComp(), promotes=["*"])
    ivc.add_output("h", np.linspace(0.0, 20000.0, n), units="m")
    ivc.add_output("V", np.linspace(50.0, 600.0, n), units="m/s")
    p.model.add_subsystem("atm", AtmosphereComp(), promotes=["*"])   # dT unconnected
    p.model.add_subsystem("air", AirDataComp(), promotes=["*"])
    p.setup(force_alloc_complex=True)
    p.run_model()
    assert p.get_val("dT").shape == (1,) and p.get_val("dT")[0] == 0.0
    assert p.get_val("cas").shape == (n,)
    ref = Atmosphere(smooth_width=200.0)(np.linspace(0.0, 20000.0, n))
    np.testing.assert_array_equal(p.get_val("rho"), ref["rho"])
    # air-data partials reach ~1e12 (unit Reynolds number), so rely on rtol;
    # older OpenMDAO versions fail if either atol or rtol is exceeded
    assert_check_partials(p.check_partials(method="cs", out_stream=None),
                          atol=1e-3, rtol=1e-9)


def test_unconnected_primary_input_needs_num_nodes():
    p = om.Problem()
    p.model.add_subsystem("atm", AtmosphereComp(), promotes=["*"])
    with pytest.raises(Exception):
        p.setup()
        p.final_setup()


@pytest.mark.parametrize("nn", [None, 4])
def test_dT_scalar_applies_to_all_nodes(nn):
    p = om.Problem()
    p.model.add_subsystem("ivc", om.IndepVarComp("h", np.linspace(0, 15000.0, 4), units="m"),
                          promotes=["*"])
    p.model.add_subsystem("atm", AtmosphereComp(num_nodes=nn, outputs="all"), promotes=["*"])
    p.setup(force_alloc_complex=True)
    p.set_val("dT", 15.0)
    p.run_model()
    ref = Atmosphere(smooth_width=200.0, outputs="all")(np.linspace(0, 15000.0, 4), dT=15.0)
    for k, v in ref.items():
        np.testing.assert_allclose(p.get_val(k), v, rtol=1e-14)
    assert_check_partials(p.check_partials(method="cs", out_stream=None),
                          atol=1e-12, rtol=1e-9)
