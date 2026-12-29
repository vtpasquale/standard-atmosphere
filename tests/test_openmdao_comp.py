import numpy as np
import pytest

om = pytest.importorskip("openmdao.api")
from openmdao.utils.assert_utils import assert_check_partials

from standard_atmosphere import AtmosphereComp, OMAtmosphereComp

R_E = AtmosphereComp.R_EARTH


def _prob(**opts):
    p = om.Problem()
    p.model.add_subsystem("atm", OMAtmosphereComp(**opts), promotes=["*"])
    p.setup(force_alloc_complex=True)
    return p


@pytest.mark.parametrize("d", [0.0, 200.0])
def test_matches_numpy_class_and_partials(d):
    H = np.array([-2000.0, 5000.0, 10850.0, 11000.0, 11150.0, 19900.0, 47100.0, 95000.0])
    z = R_E * H / (R_E - H)
    p = _prob(num_nodes=z.size, smooth_width=d)
    p.set_val("h", z)
    p.run_model()
    ref = AtmosphereComp(num_nodes=z.size, smooth_width=d).evaluate(z)
    for k in AtmosphereComp.OUTPUTS:
        np.testing.assert_array_equal(p.get_val(k), ref[k])
    data = p.check_partials(method="cs", out_stream=None)
    assert_check_partials(data, atol=1e-12, rtol=1e-9)


def test_default_is_smoothed():
    assert OMAtmosphereComp().options["smooth_width"] == 200.0
