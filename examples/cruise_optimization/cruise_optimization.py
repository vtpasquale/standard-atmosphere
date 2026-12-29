"""
Best cruise altitude and speed for a small jet, with OpenMDAO.

Maximize the Breguet range factor  RF = V (L/D) / c  over altitude h and true
airspeed V, subject to thrust >= drag and a Mach limit:

    h --> AtmosphereComp --(rho, p, T, a, mu)--> AirDataComp --(mach, q)--+
             |  rho_ratio                                                 |
             +---------------------------> cruise (ExecComp) <------------+
                                           CL, CD, D, thrust, RF

Sea-level thrust is chosen so the optimum sits at the 11 km tropopause, where
the exact USSA-1976 model has a slope discontinuity (dT/dh jumps from
-6.5 K/km to 0). The script solves the problem with the exact model
(smooth_width=0) and the C1-smoothed model (smooth_width=200 m) from several
starting points and compares convergence, then sweeps the ISA offset dT.

What it shows:
- Both models converge from every start in similar iteration counts, and the
  optimum moves by only ~10 m. Here the kink lies in the active thrust
  constraint, not the objective, and SLSQP tolerates it. Smoothing matters
  more when a kink sits in the objective or when exact second derivatives
  are used; it costs nothing here.
- The optimum is set by the thrust-limited ceiling at the best-L/D lift
  coefficient, so it occurs at a fixed density. A hot day (dT > 0) moves it
  lower in geometric altitude with the same true airspeed and range factor,
  at a lower Mach number (higher speed of sound).

Run:  uv run --extra openmdao --extra examples python examples/cruise_optimization/cruise_optimization.py
"""
import os
import tempfile
from pathlib import Path

import numpy as np

# Write OpenMDAO's per-problem output folders to a temp dir, not next to the script.
os.environ.setdefault("OPENMDAO_WORKDIR", os.path.join(tempfile.gettempdir(), "openmdao_out"))
os.environ.setdefault("OPENMDAO_REPORTS", "0")   # no HTML reports
import openmdao.api as om  # noqa: E402

from standard_atmosphere import AirDataComp, AtmosphereComp

# Aircraft (small business jet, constant TSFC)
W = 9000.0 * 9.80665     # cruise weight (N)
S = 24.0                 # wing area (m^2)
CD0 = 0.021
K = 0.048                # induced-drag factor
T_SL = 13730.0            # total sea-level thrust (N); thrust lapse rho_ratio**0.7
C_T = 0.70 / 3600.0      # TSFC (1/s)
MACH_MAX = 0.80

STARTS = [(8000.0, 200.0), (10000.0, 220.0), (12000.0, 210.0), (13000.0, 235.0)]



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

def build(smooth_width=200.0, dT=0.0):
    p = om.Problem()
    m = p.model
    m.add_subsystem("atm", CountingAtmosphereComp(num_nodes=1, smooth_width=smooth_width,
                                          outputs=("rho", "p", "T", "a", "mu", "rho_ratio")),
                    promotes=["*"])
    m.add_subsystem("air", AirDataComp(num_nodes=1, outputs=("mach", "q")), promotes=["*"])
    m.add_subsystem(
        "cruise",
        om.ExecComp(
            [
                # (ExecComp expressions cannot reuse each other's outputs)
                "CL = W / (q * S)",
                "D = q * S * CD0 + K * W**2 / (q * S)",
                "thrust = T_SL * rho_ratio**0.7",
                "excess = T_SL * rho_ratio**0.7 - (q * S * CD0 + K * W**2 / (q * S))",
                "RF = V * W / (q * S * CD0 + K * W**2 / (q * S)) / C_T / 1000.0",   # km
            ],
            q={"units": "Pa"}, V={"units": "m/s"},
            D={"units": "N"}, thrust={"units": "N"}, excess={"units": "N"},
            RF={"units": None},
            W=W, S=S, CD0=CD0, K=K, T_SL=T_SL, C_T=C_T,
        ),
        promotes=["*"],
    )

    m.add_design_var("h", lower=6000.0, upper=15000.0, units="m", ref=1e4)
    m.add_design_var("V", lower=120.0, upper=300.0, units="m/s", ref=1e2)
    m.add_objective("RF", ref=-1e4)                    # maximize
    m.add_constraint("excess", lower=0.0, ref=1e3)
    m.add_constraint("mach", upper=MACH_MAX)

    p.driver = om.ScipyOptimizeDriver(optimizer="SLSQP", tol=1e-10, maxiter=200, disp=False)
    p.setup()
    p.set_val("dT", dT)
    return p


def solve(smooth_width, start, dT=0.0):
    p = build(smooth_width, dT)
    p.set_val("h", start[0])
    p.set_val("V", start[1])
    p.run_driver()
    atm = p.model.atm
    return dict(
        h=p.get_val("h")[0], V=p.get_val("V")[0], RF=p.get_val("RF")[0],
        mach=p.get_val("mach")[0], CL=p.get_val("CL")[0],
        nit=atm.n_partials, nfev=atm.n_compute, success=not p.driver.fail,
    )


def range_factor_map(h, V, smooth_width=0.0):
    """RF, excess thrust and Mach on an (h, V) grid with the pure classes."""
    from standard_atmosphere import AirData, Atmosphere
    s = Atmosphere(smooth_width=smooth_width, outputs=("rho", "p", "T", "a", "mu", "rho_ratio"))(h)
    air = AirData(outputs=("mach", "q"))(V=V, **s)
    CL = W / (air["q"] * S)
    CD = CD0 + K * CL**2
    excess = T_SL * s["rho_ratio"] ** 0.7 - air["q"] * S * CD
    return V * CL / CD / C_T / 1000.0, excess, air["mach"]


def main():
    # ------------------------------------------- exact vs. smoothed atmosphere
    print("Exact (d = 0) vs. smoothed (d = 200 m) atmosphere, SLSQP from several starts\n")
    print(f"{'start h, V':>16} {'d':>5} {'h* (m)':>9} {'V* (m/s)':>9} {'Mach':>6} "
          f"{'RF (km)':>9} {'grads':>6} {'f-evals':>8} {'ok':>4}")
    results = {}
    for start in STARTS:
        for d in (0.0, 200.0):
            r = solve(d, start)
            results[start, d] = r
            print(f"{start[0]:>8.0f}, {start[1]:<6.0f} {d:>5.0f} {r['h']:9.1f} {r['V']:9.2f} "
                  f"{r['mach']:6.3f} {r['RF']:9.1f} {r['nit']:6d} {r['nfev']:8d} "
                  f"{'yes' if r['success'] else 'NO':>4}")

    # ------------------------------------------------------------- dT sweep
    print("\nISA temperature offset sweep (smoothed, d = 200 m)\n")
    print(f"{'dT (K)':>7} {'h* (m)':>9} {'V* (m/s)':>9} {'Mach':>6} {'RF (km)':>9}")
    sweep = []
    for dT in (-15.0, 0.0, 15.0, 30.0):
        r = solve(200.0, STARTS[1], dT=dT)
        sweep.append((dT, r))
        print(f"{dT:7.0f} {r['h']:9.1f} {r['V']:9.2f} {r['mach']:6.3f} {r['RF']:9.1f}")

    # ----------------------------------------------------------------- plot
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    hh, VV = np.meshgrid(np.linspace(6000.0, 15000.0, 301), np.linspace(120.0, 300.0, 241))
    RF, excess, mach = range_factor_map(hh, VV)
    fig, ax = plt.subplots(figsize=(8, 6))
    cs = ax.contourf(VV, hh / 1e3, np.where(excess >= 0, RF, np.nan), levels=30, cmap="viridis")
    fig.colorbar(cs, label="Range factor V(L/D)/c (km), ISA, thrust-feasible")
    ax.contour(VV, hh / 1e3, excess, levels=[0.0], colors="k", linewidths=1.5)
    ax.contour(VV, hh / 1e3, mach, levels=[MACH_MAX], colors="r", linewidths=1.5,
               linestyles="--")
    ax.axhline(11.019, color="0.4", lw=0.8, ls=":")
    ax.text(285, 11.15, "tropopause", color="0.3", fontsize=9, ha="right")
    for start in STARTS:
        r = results[start, 200.0]
        ax.plot(start[1], start[0] / 1e3, "ko", ms=5, mfc="none")
        ax.annotate("", (r["V"], r["h"] / 1e3), (start[1], start[0] / 1e3),
                    arrowprops=dict(arrowstyle="->", color="k", lw=0.8))
    for dT, r in sweep:
        ax.plot(r["V"], r["h"] / 1e3, "o", color="tab:orange", mec="k", ms=6)
        ax.annotate(f"ISA{dT:+.0f}", (r["V"], r["h"] / 1e3), (8, -3),
                    textcoords="offset points", color="k", fontsize=8)
    ax.plot([], [], "k-", label="thrust = drag (ISA)")
    ax.plot([], [], "ko", mfc="none", label="SLSQP starts")
    ax.plot([], [], "r--", label=f"Mach {MACH_MAX}")
    ax.plot([], [], "o", color="tab:orange", mec="k", label="optimum vs. dT")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xlabel("True airspeed (m/s)")
    ax.set_ylabel("Geometric altitude (km)")
    ax.set_title("Best cruise: maximize V(L/D)/c subject to thrust and Mach limits (ISA)")
    fig.tight_layout()
    fig.savefig(Path(__file__).with_name("cruise_optimization.png"), dpi=120)


if __name__ == "__main__":
    main()
