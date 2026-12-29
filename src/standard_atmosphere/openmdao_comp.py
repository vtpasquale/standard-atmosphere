"""
OpenMDAO wrappers for :class:`standard_atmosphere.Atmosphere` and
:class:`standard_atmosphere.AirData`.

All model logic (compute, compute_partials) is inherited from the pure-NumPy
classes; the wrappers only add OpenMDAO options, variables, and sparsity.
"""
import numpy as np
import openmdao.api as om

from standard_atmosphere.airdata import AirData
from standard_atmosphere.atmosphere import Atmosphere


class AtmosphereComp(Atmosphere, om.ExplicitComponent):
    """
    US Standard Atmosphere 1976 as an OpenMDAO ExplicitComponent.

    Same inputs, outputs and options as :class:`Atmosphere`, but defaults to
    smooth_width=200 m (C1 outputs for gradient-based optimization); set
    smooth_width=0 for the exact piecewise model. The ``dT`` input is in K
    (a temperature difference; do not connect it to a degC/degF source).
    """

    def __init__(self, **kwargs):
        # Skip Atmosphere.__init__ (which sets a plain-dict options);
        # ExplicitComponent.__init__ creates the OptionsDictionary and calls
        # initialize(), then applies kwargs such as num_nodes=...
        om.ExplicitComponent.__init__(self, **kwargs)

    def initialize(self):
        self.options.declare("num_nodes", types=int, default=1)
        self.options.declare("check_bounds", types=bool, default=False,
                             desc="Raise if any altitude is outside [-5, 86] km.")
        self.options.declare("smooth_width", types=(int, float), default=200.0,
                             lower=0.0, upper=1999.0,
                             desc="Half-width (m, geopotential) of the C1 quadratic "
                                  "fillets at layer boundaries; 0 gives exact USSA-1976.")
        self.options.declare("outputs", types=(tuple, list, str),
                             default=Atmosphere.DEFAULT_OUTPUTS,
                             desc='Output names to compute, or "all". '
                                  "See Atmosphere.OUTPUT_INFO.")

    def setup(self):
        nn = self.options["num_nodes"]
        ar = np.arange(nn)
        names = self._requested_outputs()
        for name, (units, desc) in self.INPUT_INFO.items():
            self.add_input(name, val=np.zeros(nn), units=units, desc=desc)
        for name in names:
            units, desc = self.OUTPUT_INFO[name]
            self.add_output(name, val=np.ones(nn), units=units, desc=desc)
            self.declare_partials(name, "h", rows=ar, cols=ar)
            if self.depends_on_dT(name):
                self.declare_partials(name, "dT", rows=ar, cols=ar)

    # compute and compute_partials are inherited from Atmosphere


class AirDataComp(AirData, om.ExplicitComponent):
    """
    Air data (Mach, q, unit Reynolds number, EAS, CAS, total conditions) as an
    OpenMDAO ExplicitComponent. Only the inputs needed by the requested
    outputs are added, so connecting from AtmosphereComp (default outputs)
    works for every AirData output.
    """

    def __init__(self, **kwargs):
        om.ExplicitComponent.__init__(self, **kwargs)

    def initialize(self):
        self.options.declare("num_nodes", types=int, default=1)
        self.options.declare("outputs", types=(tuple, list, str),
                             default=AirData.DEFAULT_OUTPUTS,
                             desc='Output names to compute, or "all". '
                                  "See AirData.OUTPUT_INFO.")

    def setup(self):
        nn = self.options["num_nodes"]
        ar = np.arange(nn)
        for name in self._requested_inputs():
            units, desc = self.INPUT_INFO[name]
            self.add_input(name, val=np.ones(nn), units=units, desc=desc)
        for name in self._requested_outputs():
            units, desc, ins = self.OUTPUT_INFO[name]
            self.add_output(name, val=np.ones(nn), units=units, desc=desc)
            for i in ins:
                self.declare_partials(name, i, rows=ar, cols=ar)

    # compute and compute_partials are inherited from AirData
