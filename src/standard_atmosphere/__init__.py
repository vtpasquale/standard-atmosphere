"""
standard_atmosphere: U.S. Standard Atmosphere 1976 with optional C1 smoothing.

- ``Atmosphere``: pure NumPy, vectorized, analytic derivatives.
- ``AtmosphereComp``: OpenMDAO ExplicitComponent (requires ``openmdao``),
  imported lazily so the base package does not need OpenMDAO.
"""
from standard_atmosphere.atmosphere import Atmosphere

__all__ = ["Atmosphere", "AtmosphereComp"]


def __getattr__(name):
    if name == "AtmosphereComp":
        from standard_atmosphere.openmdao_comp import AtmosphereComp
        return AtmosphereComp
    raise AttributeError(f"module 'standard_atmosphere' has no attribute {name!r}")
