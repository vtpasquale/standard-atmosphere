# standard-atmosphere

U.S. Standard Atmosphere 1976 and air data, vectorized in NumPy, with
analytic derivatives, optional C1 smoothing at layer boundaries, and optional
OpenMDAO components.

Properties are evaluated in closed form from the 1976 layer equations, with
analytic partials with respect to geometric altitude and a temperature offset
`dT`. Optional C1 smoothing replaces each lapse-rate kink with a quadratic
fillet and keeps pressure hydrostatically consistent, so gradient-based
optimizers do not stall at corners such as the tropopause. In the
[tropopause corner example](https://github.com/vtpasquale/standard-atmosphere/blob/main/examples/tropopause_corner_optimization/tropopause_corner_optimization.py),
SLSQP needs 53–143 model evaluations with the exact model and 8–12 with
`smooth_width=200`, at a range-factor cost of 0.064%.

Compared with alternatives:

- [Dymos `USatm1976Comp`](https://github.com/OpenMDAO/dymos/blob/master/dymos/models/atmosphere/atmos_1976.py)
  is an OpenMDAO component that interpolates tabulated data with Akima splines in
  English units (ft, degR, psi, slug/ft³), with a fixed output set and no
  temperature offset.
- [ambiance](https://github.com/aarondettmann/ambiance) is vectorized NumPy
  with many properties, but has no derivatives, temperature offset or OpenMDAO
  interface.
- [fluids `ATMOSPHERE_1976`](https://github.com/CalebBell/fluids/blob/master/fluids/atmosphere.py)
  supports a temperature offset, but is a scalar class with no derivatives or
  OpenMDAO interface.

This package also offers selectable outputs (kinematic viscosity, sea-level
ratios, scale height, thermal conductivity, mean free path), air data (Mach,
dynamic pressure, Reynolds number, EAS, CAS, total conditions, Rayleigh pitot
above Mach 1), and complex-step-safe evaluation.

## Install

```
pip install standard-atmosphere                 # NumPy only
pip install "standard-atmosphere[openmdao]"     # + AtmosphereComp, AirDataComp
pip install "standard-atmosphere[all]"          # + OpenMDAO and matplotlib (examples, tutorial)
```

With uv: `uv add standard-atmosphere` (or `uv add "standard-atmosphere[openmdao]"`).

Requires Python ≥ 3.11 and NumPy ≥ 1.23.2; the optional extras need
OpenMDAO ≥ 3.18 and matplotlib ≥ 3.6.

## Usage

New to the package? Start with the [tutorial notebook](https://github.com/vtpasquale/standard-atmosphere/blob/main/examples/tutorial/tutorial.ipynb),
which builds from a first call to derivatives, smoothing, air data and OpenMDAO
optimization, with plots. The rest of this section is a quick reference.

```python
from standard_atmosphere import Atmosphere, AirData

atm = Atmosphere(smooth_width=200.0)              # smooth_width=0 -> exact
s = atm([0.0, 11000.0, 20000.0], dT=15.0)         # ISA+15; {'rho','p','T','a','mu'}
J = atm.partials([0.0, 11000.0, 20000.0], dT=15.0)  # {('rho','h'): ..., ('rho','dT'): ...}
atm(10000.0)["T"]                                 # scalars in, scalars out

air = AirData()(V=[100.0, 250.0, 600.0], **s)     # mach, q, re, eas, cas, ...
```

The pure classes take sizes from their inputs: scalars, vectors or any
shape, broadcast against each other (e.g. `atm(h[:, None], dT=dT[None, :])`
gives a grid). Calling the object is the same as `.evaluate()`.
```

OpenMDAO / Dymos (default outputs of `AtmosphereComp` are exactly the inputs
`AirDataComp` needs, so promoting both connects everything):

```python
from standard_atmosphere import AtmosphereComp, AirDataComp
group.add_subsystem("atmos", AtmosphereComp(num_nodes=nn), promotes=["*"])
group.add_subsystem("air", AirDataComp(num_nodes=nn), promotes=["*"])
```

`num_nodes` is optional on the components. `num_nodes=N` fixes the size
(the Dymos convention); the default `None` infers it from whatever is
connected to `h` (or `V` for `AirDataComp`), which must then be connected.
On `AtmosphereComp`, `dT` is a single value applied to every node (an ISA + dT
day; a natural Dymos static parameter or design variable).

`compute`/`compute_partials` live in the pure-NumPy classes; the `*Comp`
classes inherit them and only add OpenMDAO setup. Everything is vectorized,
complex-step safe, and has analytic partials.

Every output at a point depends only on the inputs at that point, so the
components declare sparse diagonal Jacobian blocks (N values per block, not
N²), which keeps large Dymos models cheap to differentiate. The exception is
`dT` on `AtmosphereComp`: a single value applied to every node, so its
partials are one column.

### Atmosphere

Inputs: `h` geometric altitude (m), `dT` temperature offset (K, default 0).

| Output | Units | | Default |
|---|---|---|---|
| `rho`, `p`, `T`, `a`, `mu` | kg/m³, Pa, K, m/s, Pa·s | density, pressure, temperature, speed of sound, viscosity | yes |
| `nu` | m²/s | kinematic viscosity | |
| `T_ratio`, `p_ratio`, `rho_ratio` | – | T/T0, p/p0, ρ/ρ0 (sea-level reference; θ, δ, σ in performance texts) | |
| `H` | m | geopotential altitude | |
| `k` | W/(m·K) | thermal conductivity (USSA-76 Eq. 53) | |
| `mfp` | m | mean free path (USSA-76 Eq. 70) | |

Select with `outputs=("rho", "a", ...)` or `outputs="all"`. The default is the
set `AirData` needs; everything else is opt-in.

`dT` (K) uses the pressure-altitude convention: p(h) is the standard-day
pressure, T = T_std(h) + dT, ρ = p/(R·T). `dT` is an input (not an option),
so it can be a design variable.

Options: `check_bounds` (raise outside −5 to 86 km), `smooth_width` (m),
`outputs`; plus `num_nodes` on `AtmosphereComp`.

### AirData

Inputs are added only as needed by the requested outputs (default `"all"`).

| Output | Units | Definition | Inputs |
|---|---|---|---|
| `mach` | – | V/a | V, a |
| `q` | Pa | ½ρV² | rho, V |
| `re` | 1/m | unit Reynolds number ρV/μ | rho, V, mu |
| `eas` | m/s | V·√(ρ/ρ0) | rho, V |
| `Tt` | K | T + V²/(2cp) | T, V |
| `pt` | Pa | isentropic total pressure | p, V, a |
| `qc` | Pa | impact pressure (Rayleigh pitot for M > 1) | p, V, a |
| `cas` | m/s | calibrated airspeed (sea-level calibration) | p, V, a |

`qc` and `cas` use the isentropic relation subsonically and the Rayleigh
pitot formula supersonically (C1 across Mach 1); supersonic CAS is solved by
Newton iteration. Low-speed `qc`/`cas` use `log1p`/`expm1` to avoid
cancellation, and the `cas` partials take their analytic limit at V = 0.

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

`Atmosphere` defaults to `smooth_width=0` (exact);
`AtmosphereComp` defaults to `smooth_width=200` for gradient-based optimization.

[`examples/tutorial/tutorial.ipynb`](https://github.com/vtpasquale/standard-atmosphere/blob/main/examples/tutorial/tutorial.ipynb) is a step-by-step notebook: basic calls,
inputs/outputs, plots vs. altitude, `dT`, derivatives, smoothing, air data,
OpenMDAO components, and a small optimization. Open it with
`uv run --extra all --with jupyterlab jupyter lab examples/tutorial/tutorial.ipynb`
(or in VS Code with the project environment).

[`examples/compare_smoothing/compare_smoothing.py`](https://github.com/vtpasquale/standard-atmosphere/blob/main/examples/compare_smoothing/compare_smoothing.py) plots exact vs. smoothed profiles and derivatives.
[`examples/cruise_optimization/cruise_optimization.py`](https://github.com/vtpasquale/standard-atmosphere/blob/main/examples/cruise_optimization/cruise_optimization.py) is a small OpenMDAO optimization (best
jet cruise altitude and speed with SLSQP) using `AtmosphereComp` and
`AirDataComp`, comparing exact and smoothed atmospheres and sweeping `dT`.
[`examples/tropopause_corner_optimization/tropopause_corner_optimization.py`](https://github.com/vtpasquale/standard-atmosphere/blob/main/examples/tropopause_corner_optimization/tropopause_corner_optimization.py) puts the tropopause kink in the
objective (TSFC proportional to `T_ratio`, cruise at the Mach limit): SLSQP
needs 53–143 model evaluations with the exact atmosphere vs. 8–12 with
`smooth_width=200` (optimum 59 m lower, range factor 0.06% lower).

## Development

```
git clone https://github.com/vtpasquale/standard-atmosphere.git
cd standard-atmosphere
uv sync --all-extras
uv run pytest
```

CI runs the tests on Python 3.11–3.13, without the optional extras, and with
the oldest supported versions. Tested (tests and examples) from Python 3.11 /
NumPy 1.23 / OpenMDAO 3.18 / matplotlib 3.6 up to Python 3.13 / NumPy 2.6 /
OpenMDAO 3.46.
