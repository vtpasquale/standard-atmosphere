"""
OpenMDAO wrappers for :class:`standard_atmosphere.Atmosphere` and
:class:`standard_atmosphere.AirData`.

All model logic (compute, compute_partials) is inherited from the pure-NumPy
classes; the wrappers only add OpenMDAO options, variables, and sparsity.

Sizing
------
``num_nodes=N`` fixes every variable to shape (N,) (the Dymos convention).
``num_nodes=None`` (default) infers the size from connections: the primary
input (``h`` for AtmosphereComp, ``V`` for AirDataComp) is shaped by its
connection, every other per-node input is shaped by its own connection or
copies the primary input's shape, and outputs copy the primary input's
shape. ``dT`` is always a single value (shape (1,)). The primary input must then be connected to a
source with a known shape.
"""
import numpy as np
import openmdao.api as om

from standard_atmosphere.airdata import AirData
from standard_atmosphere.atmosphere import Atmosphere


class _SizedComp(om.ExplicitComponent):
    """Shared sizing logic. Subclasses define ``_PRIMARY`` and ``_variables()``."""

    _PRIMARY = None
    _SCALAR_INPUTS = ()     # inputs with shape (1,) applied to every node

    def __init__(self, **kwargs):
        # Skip the pure classes' __init__ (plain-dict options); ExplicitComponent
        # creates the OptionsDictionary and calls initialize().
        om.ExplicitComponent.__init__(self, **kwargs)

    def _declare_num_nodes(self):
        self.options.declare(
            "num_nodes", types=int, default=None, allow_none=True,
            desc="Number of points; None infers the size from connections.")

    def _add_variables(self, inputs, outputs):
        nn = self.options["num_nodes"]
        P = self._PRIMARY
        for name, (units, desc) in inputs.items():
            if name in self._SCALAR_INPUTS:
                kw = dict(val=0.0, shape=(1,))
            elif nn is not None:
                kw = dict(val=np.ones(nn))
            elif name == P:
                kw = dict(shape_by_conn=True)
            else:
                kw = dict(shape_by_conn=True, copy_shape=P)
            self.add_input(name, units=units, desc=desc, **kw)
        for name, (units, desc) in outputs.items():
            kw = dict(val=np.ones(nn)) if nn is not None else dict(copy_shape=P)
            self.add_output(name, units=units, desc=desc, **kw)

    def setup_partials(self):
        meta = self.get_io_metadata(metadata_keys=["size"])
        n = meta[self._PRIMARY]["size"]
        bad = {k: m["size"] for k, m in meta.items()
               if m["size"] != n and k not in self._SCALAR_INPUTS}
        if bad:
            raise ValueError(f"{self.msginfo}: all variables must have size {n}; got {bad}")
        ar = np.arange(n)
        for of, wrts in self._sparsity().items():
            for wrt in wrts:
                cols = np.zeros(n, dtype=int) if wrt in self._SCALAR_INPUTS else ar
                self.declare_partials(of, wrt, rows=ar, cols=cols)


class AtmosphereComp(Atmosphere, _SizedComp):
    """
    US Standard Atmosphere 1976 as an OpenMDAO ExplicitComponent.

    Same inputs, outputs and options as :class:`Atmosphere`, plus
    ``num_nodes``. Defaults to smooth_width=200 m (C1 outputs for
    gradient-based optimization); set smooth_width=0 for the exact model.
    ``dT`` is a single value (shape (1,), default 0 K) applied to every node:
    an ISA + dT day, e.g. a Dymos static parameter or a design variable. It
    is a temperature difference in K; do not connect it to a degC/degF
    source. (For per-point offsets use the pure :class:`Atmosphere`.)
    """

    _PRIMARY = "h"
    _SCALAR_INPUTS = ("dT",)
    __init__ = _SizedComp.__init__     # not the pure class's plain-dict __init__

    def initialize(self):
        self._declare_num_nodes()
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
        names = self._requested_outputs()
        self._add_variables(self.INPUT_INFO, {n: self.OUTPUT_INFO[n] for n in names})

    def _sparsity(self):
        return {n: ("h", "dT") if self.depends_on_dT(n) else ("h",)
                for n in self._requested_outputs()}

    # compute and compute_partials are inherited from Atmosphere


class AirDataComp(AirData, _SizedComp):
    """
    Air data (Mach, q, unit Reynolds number, EAS, CAS, total conditions) as an
    OpenMDAO ExplicitComponent. Only the inputs needed by the requested
    outputs are added, so connecting from AtmosphereComp (default outputs)
    works for every AirData output.
    """

    _PRIMARY = "V"
    __init__ = _SizedComp.__init__     # not the pure class's plain-dict __init__

    def initialize(self):
        self._declare_num_nodes()
        self.options.declare("outputs", types=(tuple, list, str),
                             default=AirData.DEFAULT_OUTPUTS,
                             desc='Output names to compute, or "all". '
                                  "See AirData.OUTPUT_INFO.")

    def setup(self):
        ins = {i: self.INPUT_INFO[i] for i in self._requested_inputs()}
        outs = {n: self.OUTPUT_INFO[n][:2] for n in self._requested_outputs()}
        self._add_variables(ins, outs)

    def _sparsity(self):
        return {n: self.OUTPUT_INFO[n][2] for n in self._requested_outputs()}

    # compute and compute_partials are inherited from AirData
