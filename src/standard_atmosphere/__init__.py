"""
standard_atmosphere: U.S. Standard Atmosphere 1976 with optional C1 smoothing.

- ``Atmosphere``: atmosphere properties vs. altitude (+ ISA dT offset).
- ``AirData``: Mach, q, unit Reynolds number, EAS, CAS, total conditions.
- ``AtmosphereComp`` / ``AirDataComp``: OpenMDAO ExplicitComponents
  (require ``openmdao``; imported lazily).

All are pure-NumPy, vectorized, complex-step safe, with analytic partials.
"""
from standard_atmosphere.airdata import AirData
from standard_atmosphere.atmosphere import Atmosphere

__all__ = ["Atmosphere", "AirData", "AtmosphereComp", "AirDataComp"]


def __getattr__(name):
    if name in ("AtmosphereComp", "AirDataComp"):
        from standard_atmosphere import openmdao_comp
        return getattr(openmdao_comp, name)
    raise AttributeError(f"module 'standard_atmosphere' has no attribute {name!r}")
