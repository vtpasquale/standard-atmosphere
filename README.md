# standard-atmosphere

U.S. Standard Atmosphere 1976, vectorized in NumPy, with analytic altitude
derivatives, optional C1 smoothing at layer boundaries, and an optional
OpenMDAO component.

## Install

```
uv sync                     # numpy only
uv sync --extra openmdao    # + OMAtmosphereComp
uv sync --all-extras        # + matplotlib for examples
```

## Usage

```python
from standard_atmosphere import AtmosphereComp

atm = AtmosphereComp(num_nodes=3, smooth_width=200.0)   # smooth_width=0 -> exact
out = atm.evaluate([0.0, 11000.0, 20000.0])   # {'rho','p','T','a','mu'}
J = atm.partials([0.0, 11000.0, 20000.0])     # {('rho','h'): d rho/dh, ...}
```

OpenMDAO / Dymos:

```python
from standard_atmosphere import OMAtmosphereComp
group.add_subsystem("atmos", OMAtmosphereComp(num_nodes=nn), promotes_inputs=["h"])
```

| | |
|---|---|
| Input | `h`: geometric altitude (m) |
| Outputs | `rho` (kg/m³), `p` (Pa), `T` (K), `a` (m/s), `mu` (Pa·s) |
| Options | `num_nodes`, `check_bounds` (raise outside −5 to 86 km), `smooth_width` (m) |

`compute`/`compute_partials` live in the pure-NumPy `AtmosphereComp`;
`OMAtmosphereComp` inherits them and only adds OpenMDAO setup.
Everything is complex-step safe.

## Smoothing

The 1976 model is piecewise linear in temperature versus geopotential
altitude, so dT/dh (and the derivatives of rho, a, mu) jump at 11, 20, 32,
47, 51, 71 and 84.852 km. With `smooth_width = d > 0`:

- T(H) is replaced by a quadratic over [Hb − d, Hb + d] at each boundary, so
  the lapse rate ramps linearly between layers. T is exact outside the bands;
  inside, |T − T_exact| ≤ |ΔL|·d/4 (0.33 K at the tropopause for d = 200 m).
- Pressure is integrated hydrostatically through each band in closed form,
  so dp/dH = −ρ·g0 holds exactly everywhere.
- All outputs are C1. d must be < 2000 m (half the thinnest layer).

| d | max \|ΔT\| | max p rel. diff. | max ρ rel. diff. |
|---|---|---|---|
| 200 m | 0.32 K | 4.4e-5 | 1.5e-3 |
| 1000 m | 1.62 K | 1.1e-3 | 7.0e-3 |

`AtmosphereComp` defaults to `smooth_width=0` (exact);
`OMAtmosphereComp` defaults to `smooth_width=200` for gradient-based optimization.

`examples/compare_smoothing.py` plots exact vs. smoothed profiles and derivatives.

## Tests

```
uv run --extra openmdao pytest
```
