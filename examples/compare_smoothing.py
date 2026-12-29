"""
Compare the exact (piecewise) USSA-1976 atmosphere with the C1-smoothed
version from AtmosphereComp(smooth_width=d).

Figures (saved next to this script):
  1. atmosphere_profiles.png      T, p, rho, a, mu vs altitude, plus the
                                  relative difference smoothed vs. exact
  2. atmosphere_boundary_zoom.png T and dT/dh near the 11 km and 47 km layer
                                  boundaries, showing the slope jump removed
  3. atmosphere_derivatives.png   d(out)/dh for every output over 0-86 km

Runs without OpenMDAO.
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from standard_atmosphere import AtmosphereComp

HERE = Path(__file__).parent
R_E = AtmosphereComp.R_EARTH
WIDTHS = (200.0, 1000.0)          # smoothing half-widths to compare [m]
LABELS = {
    "T": "Temperature (K)",
    "p": "Pressure (Pa)",
    "rho": "Density (kg/m$^3$)",
    "a": "Speed of sound (m/s)",
    "mu": "Dynamic viscosity (Pa s)",
}
STYLE = {0.0: dict(color="k", lw=1.5, label="exact (d = 0)")}
STYLE.update({d: dict(lw=1.2, ls=ls, label=f"smoothed, d = {d:.0f} m")
              for d, ls in zip(WIDTHS, ("--", ":"))})


def geometric(H):
    """Geopotential -> geometric altitude [m]."""
    return R_E * H / (R_E - H)


def run(z, d):
    atm = AtmosphereComp(num_nodes=z.size, smooth_width=d)
    return atm.evaluate(z), atm.partials(z)


def main():
    z = np.linspace(0.0, 86000.0, 8601)
    res = {d: run(z, d) for d in (0.0, *WIDTHS)}
    km = z / 1e3
    zb_km = geometric(AtmosphereComp.H_BASE[1:]) / 1e3

    # ---------------------------------------------------------- 1. profiles
    fig, axs = plt.subplots(2, 3, figsize=(13, 8), sharey=True)
    for ax, key in zip(axs.flat, LABELS):
        for d, (o, _) in res.items():
            ax.plot(o[key], km, **STYLE[d])
        ax.set_xlabel(LABELS[key])
        if key in ("p", "rho"):
            ax.set_xscale("log")
    ax = axs.flat[5]
    o0 = res[0.0][0]
    for d in WIDTHS:
        o = res[d][0]
        for key, c in zip(("T", "p", "rho"), ("C0", "C1", "C2")):
            ax.plot(100 * (o[key] / o0[key] - 1), km, color=c,
                    ls=STYLE[d]["ls"], label=f"{key}, d = {d:.0f} m")
    ax.set_xlabel("Smoothed vs. exact (%)")
    ax.legend(fontsize=8)
    for ax in axs.flat:
        ax.grid(True, alpha=0.4)
        for zb in zb_km:
            ax.axhline(zb, color="0.7", lw=0.6, zorder=0)
    for ax in axs[:, 0]:
        ax.set_ylabel("Geometric altitude (km)")
    axs.flat[0].legend(fontsize=8)
    fig.suptitle("USSA-1976: exact vs. C1-smoothed (grey lines = layer boundaries)")
    fig.tight_layout()
    fig.savefig(HERE / "atmosphere_profiles.png", dpi=120)

    # ----------------------------------------------------- 2. boundary zoom
    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    for col, Hb in enumerate((11000.0, 47000.0)):
        H = np.linspace(Hb - 2500.0, Hb + 2500.0, 2001)
        zz = geometric(H)
        for d in (0.0, *WIDTHS):
            o, J = run(zz, d)
            axs[0, col].plot(H / 1e3, o["T"], **STYLE[d])
            axs[1, col].plot(H / 1e3, 1e3 * J["T", "h"], **STYLE[d])
        axs[0, col].set_title(f"Layer boundary at {Hb/1e3:.0f} km geopotential")
        axs[0, col].set_ylabel("T (K)")
        axs[1, col].set_ylabel("dT/dh (K/km)")
        axs[1, col].set_xlabel("Geopotential altitude (km)")
        for ax in axs[:, col]:
            ax.grid(True, alpha=0.4)
            for d in WIDTHS:
                ax.axvspan((Hb - d) / 1e3, (Hb + d) / 1e3, color="C0", alpha=0.06)
    axs[0, 0].legend(fontsize=8)
    fig.suptitle("Quadratic fillets: T stays C1, the lapse rate ramps linearly "
                 "(shaded = fillet bands)")
    fig.tight_layout()
    fig.savefig(HERE / "atmosphere_boundary_zoom.png", dpi=120)

    # ------------------------------------------------------- 3. derivatives
    fig, axs = plt.subplots(1, 5, figsize=(15, 5.5), sharey=True)
    for ax, key in zip(axs, LABELS):
        for d, (_, J) in res.items():
            ax.plot(J[key, "h"], km, **STYLE[d])
        ax.set_xlabel(f"d{key}/dh")
        ax.grid(True, alpha=0.4)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 3))
    axs[0].set_ylabel("Geometric altitude (km)")
    axs[0].legend(fontsize=8)
    fig.suptitle("Altitude derivatives: steps in the exact model become ramps")
    fig.tight_layout()
    fig.savefig(HERE / "atmosphere_derivatives.png", dpi=120)

    # ------------------------------------------------------------ summary
    print(f"{'d (m)':>8} {'max|dT| (K)':>12} {'max p rel':>10} {'max rho rel':>12}")
    for d in WIDTHS:
        o = res[d][0]
        print(f"{d:8.0f} {np.max(np.abs(o['T'] - o0['T'])):12.3f} "
              f"{np.max(np.abs(o['p'] / o0['p'] - 1)):10.1e} "
              f"{np.max(np.abs(o['rho'] / o0['rho'] - 1)):12.1e}")


if __name__ == "__main__":
    main()
    plt.show()
