"""
standard_atmosphere: U.S. Standard Atmosphere 1976 with optional C1 smoothing.

- ``AtmosphereComp``: pure NumPy, vectorized, analytic derivatives.
- ``OMAtmosphereComp``: OpenMDAO ExplicitComponent (requires ``openmdao``),
  imported lazily so the base package does not need OpenMDAO.
"""
from standard_atmosphere.atmosphere import AtmosphereComp

__all__ = ["AtmosphereComp", "OMAtmosphereComp"]


def __getattr__(name):
    if name == "OMAtmosphereComp":
        from standard_atmosphere.openmdao_comp import OMAtmosphereComp
        return OMAtmosphereComp
    raise AttributeError(f"module 'standard_atmosphere' has no attribute {name!r}")
