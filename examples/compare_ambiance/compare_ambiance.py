"""Compare standard-atmosphere (exact, smooth_width=0) with ambiance, -5 to 81 km.

Writes compare_ambiance.png (relative differences) and compare_ambiance_values.png.
ambiance is not a package dependency; install it separately or run:
  uv run --extra all --with ambiance python compare_ambiance.py

Known constant differences (ambiance vs. USSA-76 values used here):
  k   : beta 2.648151e-3 vs 2.64638e-3 W/(m K^1.5)  -> ~6.7e-4 relative
  mfp : N_A 6.02257e23 vs 6.022169e23 1/mol          -> ~6.7e-5 relative
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
try:
    from ambiance import Atmosphere as Amb
except ImportError:
    raise SystemExit("This example needs ambiance: pip install ambiance "
                     "(or uv run --with ambiance ...)") from None

from standard_atmosphere import Atmosphere

h = np.linspace(-5000.0, 81000.0, 4301)          # geometric m (ambiance range)
s = Atmosphere(outputs="all")(h)
a = Amb(h)

pairs = {                                         # name: (ours, ambiance)
    "T": (s["T"], a.temperature),
    "p": (s["p"], a.pressure),
    "rho": (s["rho"], a.density),
    "a": (s["a"], a.speed_of_sound),
    "mu": (s["mu"], a.dynamic_viscosity),
    "nu": (s["nu"], a.kinematic_viscosity),
    "k": (s["k"], a.thermal_conductivity),
    "mfp": (s["mfp"], a.mean_free_path),
    "H": (s["H"], a.H),                    # geopotential altitude (not scale height)
}

print(f"{'output':>6}  {'max |rel diff|':>14}  at h (m)")
fig, axs = plt.subplots(3, 3, figsize=(12, 10), sharey=True)
for ax, (name, (ours, amb)) in zip(axs.flat, pairs.items()):
    rel = (ours - amb) / np.where(amb == 0, 1.0, amb)   # H = 0 at h = 0
    i = np.argmax(np.abs(rel))
    print(f"{name:>6}  {abs(rel[i]):14.3e}  {h[i]:9.0f}")
    ax.plot(rel, h / 1000.0)
    ax.set_title(f"{name}: (ours − ambiance) / ambiance")
    ax.ticklabel_format(axis="x", style="sci", scilimits=(-3, 3))
    ax.grid(True, alpha=0.3)
for ax in axs[:, 0]:
    ax.set_ylabel("h (km, geometric)")
fig.tight_layout()
out = Path(__file__).with_name("compare_ambiance.png")
fig.savefig(out, dpi=120)
print(f"\nSaved {out}")

# Figure 2: actual values (log x-axis for quantities spanning decades)
LOG = {"p", "rho", "nu", "mfp"}
fig2, axs2 = plt.subplots(3, 3, figsize=(12, 10), sharey=True)
for ax, (name, (ours, amb)) in zip(axs2.flat, pairs.items()):
    ax.plot(ours, h / 1000.0, lw=2.5, label="standard-atmosphere")
    ax.plot(amb, h / 1000.0, "--", lw=1.2, color="k", label="ambiance")
    if name in LOG:
        ax.set_xscale("log")
    unit = Atmosphere.OUTPUT_INFO[name][0] if name in Atmosphere.OUTPUT_INFO else ""
    ax.set_title(f"{name} ({unit})" if unit else name)
    ax.grid(True, alpha=0.3)
for ax in axs2[:, 0]:
    ax.set_ylabel("h (km, geometric)")
axs2[0, 0].legend(loc="upper right", fontsize=9)
fig2.tight_layout()
out2 = Path(__file__).with_name("compare_ambiance_values.png")
fig2.savefig(out2, dpi=120)
print(f"Saved {out2}")
