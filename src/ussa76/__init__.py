"""
ussa76: U.S. Standard Atmosphere 1976 with optional C1 smoothing.

- ``AtmosphereComp``: pure NumPy, vectorized, analytic derivatives.
- ``OMAtmosphereComp``: OpenMDAO ExplicitComponent (requires ``openmdao``),
  imported lazily so the base package does not need OpenMDAO.
"""
from ussa76.atmosphere import AtmosphereComp

__all__ = ["AtmosphereComp", "OMAtmosphereComp"]


def __getattr__(name):
    if name == "OMAtmosphereComp":
        from ussa76.openmdao_comp import OMAtmosphereComp
        return OMAtmosphereComp
    raise AttributeError(f"module 'ussa76' has no attribute {name!r}")
