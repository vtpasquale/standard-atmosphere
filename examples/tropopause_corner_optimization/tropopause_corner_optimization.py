"""
Optimization with the atmosphere kink in the objective: exact vs. smoothed.

Maximize the range factor  RF = V (L/D) / c  of a jet over altitude h and true
airspeed V with a Mach limit, using a TSFC model that lapses with temperature,

    c = c0 * T_ratio          (T_ratio = T / T0),

so the objective depends on T(h) directly. At the Mach limit V = M a(h), and
for this wing loading L/D falls slowly with altitude. Below the tropopause the
falling T (cheaper fuel burn) outweighs that, so RF rises with altitude; above
it T is constant, so RF falls. The maximum is therefore a corner of RF(h)
exactly at the tropopause (11 km geopotential, 11,019 m geometric), where the
exact USSA-1976 dT/dh jumps from -6.5 K/km to 0.

The objective gradient is discontinuous at the optimum with the exact model,
which SLSQP's quasi-Newton update and line search handle poorly. With
smooth_width = d, the corner is rounded and the optimum becomes a smooth
maximum inside the fillet band, slightly below the corner.

The script compares d = 0, 50, 200 and 1000 m from several starts (cost vs.
bias) and plots RF(h) at the Mach limit near the tropopause.

Run:  uv run --extra openmdao --extra examples python examples/tropopause_corner_optimization/tropopause_corner_optimization.py
"""
import os
import tempfile
from pathlib import Path

import numpy as np

# Write OpenMDAO's per-problem output folders to a temp dir, not next to the script.
os.environ.setdefault("OPENMDAO_WORKDIR", os.path.join(tempfile.gettempdir(), "openmdao_out"))
os.environ.setdefault("OPENMDAO_REPORTS", "0")   # no HTML reports
import openmdao.api as om  # noqa: E402

from standard_atmosphere import AirData, AirDataComp, Atmosphere, AtmosphereComp

WS = 7200.0               # wing loading W/S (Pa)
CD0 = 0.021
K = 0.048                 # induced-drag factor
C0 = 0.70 / 3600.0        # sea-level TSFC (1/s); c = C0 * T_ratio
MACH_MAX = 0.80
WIDTHS = (0.0, 50.0, 200.0, 1000.0)
STARTS = [(8000.0, 200.0), (10000.0, 220.0), (12000.0, 210.0), (14000.0, 235.0)]
ATM_OUT = ("rho", "p", "T", "a", "mu", "T_ratio")
RF_EXPR = "RF = V * WS / (q * CD0 + K * WS**2 / q) / (C0 * T_ratio) / 1000.0"   # km



class CountingAtmosphereComp(AtmosphereComp):
    """AtmosphereComp that counts model and derivative evaluations (any OpenMDAO version)."""

    def initialize(self):
        super().initialize()
        self.n_compute = 0
        self.n_partials = 0

    def compute(self, inputs, outputs):
        self.n_compute += 1
        super().compute(inputs, outputs)

    def compute_partials(self, inputs, J):
        self.n_partials += 1
        super().compute_partials(inputs, J)

def solve(smooth_width, start):
    p = om.Problem()
    m = p.model
    m.add_subsystem("atm", CountingAtmosphereComp(num_nodes=1, smooth_width=smooth_width,
                                          outputs=ATM_OUT), promotes=["*"])
    m.add_subsystem("air", AirDataComp(num_nodes=1, outputs=("mach", "q")), promotes=["*"])
    m.add_subsystem("cruise", om.ExecComp(RF_EXPR, q={"units": "Pa"}, V={"units": "m/s"},
                                          WS=WS, CD0=CD0, K=K, C0=C0), promotes=["*"])
    m.add_design_var("h", lower=6000.0, upper=16000.0, units="m", ref=1e4)
    m.add_design_var("V", lower=150.0, upper=300.0, units="m/s", ref=1e2)
    m.add_objective("RF", ref=-1e4)                       # maximize
    m.add_constraint("mach", upper=MACH_MAX)
    p.driver = om.ScipyOptimizeDriver(optimizer="SLSQP", tol=1e-10, maxiter=200, disp=False)
    p.setup()
    p.set_val("h", start[0])
    p.set_val("V", start[1])
    p.run_driver()
    atm = p.model.atm
    return dict(h=p.get_val("h")[0], V=p.get_val("V")[0], RF=p.get_val("RF")[0],
                grads=atm.n_partials, evals=atm.n_compute, success=not p.driver.fail)


def rf_at_mach_limit(h, smooth_width):
    s = Atmosphere(smooth_width=smooth_width, outputs=ATM_OUT)(h)
    V = MACH_MAX * s["a"]
    q = AirData(outputs=("q",))(V=V, **s)["q"]
    return V * WS / (q * CD0 + K * WS**2 / q) / (C0 * s["T_ratio"]) / 1000.0


def main():
    res = {(d, st): solve(d, st) for d in WIDTHS for st in STARTS}
    exact = res[0.0, STARTS[0]]

    print("SLSQP from each start: gradient evaluations / model evaluations\n")
    heads = ["%.0f, %.0f" % s for s in STARTS]
    print(f"{'d (m)':>7} " + " ".join(f"{h:>13}" for h in heads)
          + f" {'h* (m)':>9} {'RF* (km)':>9} {'RF loss':>8}")
    for d in WIDTHS:
        runs = [res[d, st] for st in STARTS]
        assert all(r["success"] for r in runs)
        r0 = runs[0]
        cells = " ".join(f"{'%d / %d' % (r['grads'], r['evals']):>13}" for r in runs)
        print(f"{d:7.0f} {cells} {r0['h']:9.1f} {r0['RF']:9.1f} "
              f"{100 * (1 - r0['RF'] / exact['RF']):7.3f}%")
    print(f"\nExact optimum: h = {exact['h']:.1f} m (tropopause corner), "
          f"V = {exact['V']:.2f} m/s, Mach {MACH_MAX}")

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8),
                                   gridspec_kw={"width_ratios": [1.4, 1]})
    h = np.linspace(9000.0, 13000.0, 2001)
    styles = {0.0: dict(color="k", lw=1.6), 50.0: dict(ls="-", lw=1.0),
              200.0: dict(ls="--", lw=1.2), 1000.0: dict(ls=":", lw=1.4)}
    for d in WIDTHS:
        line, = ax1.plot(h / 1e3, rf_at_mach_limit(h, d),
                         label="exact" if d == 0 else f"d = {d:.0f} m", **styles[d])
        r = res[d, STARTS[0]]
        ax1.plot(r["h"] / 1e3, r["RF"], "o", color=line.get_color(), ms=5)
    ax1.set_xlabel("Geometric altitude (km)")
    ax1.set_ylabel("Range factor at Mach limit (km)")
    ax1.set_title("RF(h) at Mach 0.80: corner at the tropopause (dots = optima)")
    ax1.grid(True, alpha=0.4)
    ax1.legend(fontsize=8)

    x = np.arange(len(STARTS))
    wbar = 0.8 / len(WIDTHS)
    for i, d in enumerate(WIDTHS):
        ax2.bar(x + (i - 1.5) * wbar, [res[d, st]["evals"] for st in STARTS], wbar,
                label="exact" if d == 0 else f"d = {d:.0f} m",
                color="k" if d == 0 else None)
    ax2.set_xticks(x, [f"{s[0]/1e3:.0f} km\n{s[1]:.0f} m/s" for s in STARTS])
    ax2.set_xlabel("SLSQP start")
    ax2.set_ylabel("Model evaluations")
    ax2.set_title("Cost to converge")
    ax2.grid(True, axis="y", alpha=0.4)
    ax2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(Path(__file__).with_name("tropopause_corner_optimization.png"), dpi=120)


if __name__ == "__main__":
    main()
