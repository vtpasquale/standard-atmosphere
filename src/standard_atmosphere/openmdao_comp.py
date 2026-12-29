"""
OpenMDAO wrapper for :class:`standard_atmosphere.AtmosphereComp`.

All model logic (compute, compute_partials) is inherited from the pure-NumPy
AtmosphereComp; this class only adds OpenMDAO options, variables, and sparsity.
"""
import numpy as np
import openmdao.api as om

from standard_atmosphere.atmosphere import AtmosphereComp


class OMAtmosphereComp(AtmosphereComp, om.ExplicitComponent):
    """
    US Standard Atmosphere 1976 as an OpenMDAO ExplicitComponent.

    Defaults to smooth_width=200 m (C1 outputs for gradient-based optimization);
    set smooth_width=0 for the exact piecewise model.
    """

    def __init__(self, **kwargs):
        # Skip AtmosphereComp.__init__ (which sets a plain-dict options);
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

    def setup(self):
        nn = self.options["num_nodes"]
        self.add_input("h", val=np.zeros(nn), units=self.UNITS["h"],
                       desc="geometric altitude")
        for name in self.OUTPUTS:
            self.add_output(name, val=np.ones(nn), units=self.UNITS[name])
        ar = np.arange(nn)
        for name in self.OUTPUTS:
            self.declare_partials(name, "h", rows=ar, cols=ar)

    # compute and compute_partials are inherited from AtmosphereComp
