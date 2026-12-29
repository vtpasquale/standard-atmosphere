"""U.S. Standard Atmosphere 1976 (pure NumPy; no OpenMDAO dependency)."""
import numpy as np

__all__ = ["AtmosphereComp"]


class AtmosphereComp:
    """
    US Standard Atmosphere 1976 evaluated at ``num_nodes`` altitudes.

    Pure NumPy, no OpenMDAO dependency. The interface mirrors an OpenMDAO
    ``ExplicitComponent`` so a subclass can also inherit from
    ``om.ExplicitComponent`` and reuse ``compute`` / ``compute_partials``
    unchanged:

    - ``self.options`` supports ``options["num_nodes"]`` and
      ``options["check_bounds"]`` (a dict here, an OptionsDictionary in OpenMDAO).
    - ``compute(inputs, outputs)`` and ``compute_partials(inputs, J)`` accept
      any mapping: plain dicts here, OpenMDAO vectors / Jacobians there.

    Inputs:  h (nn,) geometric altitude [m]
    Outputs: rho [kg/m**3], p [Pa], T [K], a [m/s], mu [Pa*s], each (nn,)
    Partials: diagonal; J[(out, "h")] is an (nn,) array of d(out)/dh.

    Options: num_nodes, check_bounds, smooth_width (m, default 0).

    With smooth_width = 0 (default) this is the exact piecewise USSA-1976
    model: values are C0, but dT/dh (and the partials of T, a, mu, rho) jumps
    at the layer boundaries (11, 20, 32, 47, 51, 71, 84.852 km geopotential).
    With smooth_width = d > 0, T(H) is rounded by a quadratic over
    [Hb - d, Hb + d] at each boundary and pressure is integrated
    hydrostatically through it, making all outputs C1. T is exact outside
    those bands; inside, |T - T_exact| <= |dL| d / 4 (0.33 K at the
    tropopause for d = 200 m). d must be < 2000 m (half the thinnest layer).

    The computation is complex-step safe.
    """

    # Physical constants (U.S. Standard Atmosphere 1976)
    G0 = 9.80665          # m/s^2
    R_AIR = 287.05287     # J/(kg K)
    R_EARTH = 6356766.0   # m, effective radius for geopotential conversion
    GAMMA = 1.4           # ratio of specific heats for air
    T0_SL = 288.15        # K
    P0_SL = 101325.0      # Pa
    BETA_SUTH = 1.458e-6  # kg/(s m K^0.5)
    S_SUTH = 110.4        # K

    # Strict USSA-1976 bounds (used when check_bounds=True)
    Z_MIN = -5000.0       # m geometric
    Z_MAX = 86000.0       # m geometric (84.852 km geopotential)

    # Layer definitions (geopotential base [m], lapse rate [K/m]). The final
    # isothermal layer gives smooth exponential decay above 86 km geometric.
    H_BASE = np.array([0.0, 11000.0, 20000.0, 32000.0, 47000.0, 51000.0, 71000.0, 84852.0])
    L_BASE = np.array([-0.0065, 0.0, 0.0010, 0.0028, 0.0, -0.0028, -0.0020, 0.0])

    OUTPUTS = ("rho", "p", "T", "a", "mu")
    UNITS = {"h": "m", "rho": "kg/m**3", "p": "Pa", "T": "K", "a": "m/s", "mu": "Pa*s"}

    # ------------------------------------------------------------------ setup
    def __init__(self, num_nodes=1, check_bounds=False, smooth_width=0.0):
        # Standalone (non-OpenMDAO) construction. The OpenMDAO subclass
        # bypasses this and uses ExplicitComponent.__init__ + initialize().
        self.options = {
            "num_nodes": int(num_nodes),
            "check_bounds": bool(check_bounds),
            "smooth_width": float(smooth_width),
        }

    # ---------------------------------------------------- segment tables
    # The profile is a sequence of segments in geopotential altitude H, each
    # with T(s) = T0 + L*s + 0.5*k*s**2, s = H - H0:
    #   - linear/isothermal segments (k = 0) inside each layer, and
    #   - for smooth_width d > 0, a quadratic "fillet" over [Hb - d, Hb + d]
    #     at each layer boundary Hb, where the lapse rate dT/dH ramps
    #     linearly from the lower to the upper layer value (k = dL / 2d).
    # Pressure follows the hydrostatic equation exactly on every segment,
    #   p = p0 * exp(-(g0/R) * I(s)),  I(s) = integral_0^s dH'/T(H'),
    # integrated in closed form, so dp/dH = -g0*p/(R*T) = -rho*g0 everywhere.
    # With d > 0, T is exact outside the fillets, T, a, mu, rho and p are all
    # C1, and the max T deviation at a boundary is |dL|*d/4.
    _seg_cache = {}

    def _segments(self):
        d = float(self.options["smooth_width"])
        if d in self._seg_cache:
            return self._seg_cache[d]
        dmax = 0.5 * np.min(np.diff(self.H_BASE))
        if not 0.0 <= d < dmax:
            raise ValueError(f"smooth_width must be in [0, {dmax:.0f}) m; got {d}.")

        H0s, T0s, p0s, Ls, ks = [], [], [], [], []

        def add(H0, T0, p0, L, k):
            H0s.append(H0); T0s.append(T0); p0s.append(p0); Ls.append(L); ks.append(k)

        def end_state(H_end):
            i = -1
            sl = H_end - H0s[i]
            T_e = T0s[i] + Ls[i] * sl + 0.5 * ks[i] * sl**2
            I_e = self._hydro_integral(np.array([sl]), T0s[i], Ls[i], ks[i])[0]
            return T_e, p0s[i] * np.exp(-self.G0 / self.R_AIR * I_e)

        add(self.H_BASE[0], self.T0_SL, self.P0_SL, self.L_BASE[0], 0.0)
        for i in range(1, len(self.H_BASE)):
            Hb = self.H_BASE[i]
            if d > 0.0:
                T_e, p_e = end_state(Hb - d)
                k = (self.L_BASE[i] - self.L_BASE[i - 1]) / (2.0 * d)
                add(Hb - d, T_e, p_e, self.L_BASE[i - 1], k)
                T_e, p_e = end_state(Hb + d)
                add(Hb + d, T_e, p_e, self.L_BASE[i], 0.0)
            else:
                T_e, p_e = end_state(Hb)
                add(Hb, T_e, p_e, self.L_BASE[i], 0.0)

        seg = tuple(np.array(v) for v in (H0s, T0s, p0s, Ls, ks))
        self._seg_cache[d] = seg
        return seg

    @staticmethod
    def _hydro_integral(s, T0, L, k):
        """
        I(s) = integral_0^s ds' / (T0 + L s' + 0.5 k s'^2), complex-step safe.

        Arguments may be per-node arrays. For k != 0 with
        D = L**2 - 2 k T0, q = sqrt(|D|), v = L/q, w = k s/q, u = v + w:
            D < 0:  I =  (2/q) * arctan (w / (1 + u v))
            D > 0:  I = -(2/q) * arctanh(w / (1 - u v))
        (difference-of-arctan/arctanh identities, which avoid cancellation).
        """
        s = np.asarray(s)
        T0, L, k = (np.broadcast_to(np.asarray(x, dtype=float), s.shape) for x in (T0, L, k))
        I = np.zeros(s.shape, dtype=np.result_type(s, float))

        iso = (k == 0.0) & (L == 0.0)
        lin = (k == 0.0) & (L != 0.0)
        quad = k != 0.0
        I[iso] = s[iso] / T0[iso]
        I[lin] = np.log1p(L[lin] * s[lin] / T0[lin]) / L[lin]
        if np.any(quad):
            sq, Tq, Lq, kq = s[quad], T0[quad], L[quad], k[quad]
            D = Lq**2 - 2.0 * kq * Tq
            q = np.sqrt(np.abs(D))
            v = Lq / q
            w = kq * sq / q
            u = v + w
            neg = D < 0.0
            Iq = np.empty(sq.shape, dtype=I.dtype)
            Iq[neg] = 2.0 / q[neg] * np.arctan(w[neg] / (1.0 + u[neg] * v[neg]))
            pos = ~neg
            Iq[pos] = -2.0 / q[pos] * np.arctanh(w[pos] / (1.0 - u[pos] * v[pos]))
            I[quad] = Iq
        return I

    # ------------------------------------------------------------ core model
    def _profile(self, z):
        """T, dT/dH, p, dH/dz at geometric altitude z."""
        H0s, T0s, p0s, Ls, ks = self._segments()
        H = self.R_EARTH * z / (self.R_EARTH + z)
        dH_dz = (self.R_EARTH / (self.R_EARTH + z)) ** 2
        idx = np.clip(np.searchsorted(H0s, np.real(H), side="right") - 1, 0, len(H0s) - 1)
        T0, p0, L, k = T0s[idx], p0s[idx], Ls[idx], ks[idx]
        s = H - H0s[idx]
        T = T0 + L * s + 0.5 * k * s**2
        dT_dH = L + k * s
        p = p0 * np.exp(-self.G0 / self.R_AIR * self._hydro_integral(s, T0, L, k))
        return T, dT_dH, p, dH_dz

    def _check(self, z):
        zr = np.real(z)
        if np.any(np.isnan(zr)) or np.any(zr <= -self.R_EARTH):
            raise ValueError("Altitude contains NaN or is at/below Earth's center.")
        if self.options["check_bounds"]:
            if np.any((zr < self.Z_MIN) | (zr > self.Z_MAX)):
                raise ValueError(
                    f"Altitude outside valid range [{self.Z_MIN/1e3:.0f}, "
                    f"{self.Z_MAX/1e3:.0f}] km: min={zr.min()/1e3:.3f} km, "
                    f"max={zr.max()/1e3:.3f} km"
                )

    def compute(self, inputs, outputs):
        z = np.atleast_1d(inputs["h"])
        self._check(z)
        T, _, p, _ = self._profile(z)
        outputs["T"] = T
        outputs["p"] = p
        outputs["rho"] = p / (self.R_AIR * T)
        outputs["a"] = np.sqrt(self.GAMMA * self.R_AIR * T)
        outputs["mu"] = self.BETA_SUTH * T**1.5 / (T + self.S_SUTH)

    def compute_partials(self, inputs, J):
        z = np.atleast_1d(inputs["h"])
        T, dT_dH, p, dH_dz = self._profile(z)
        rho = p / (self.R_AIR * T)
        a = np.sqrt(self.GAMMA * self.R_AIR * T)

        dT = dT_dH * dH_dz
        dp = -rho * self.G0 * dH_dz                    # hydrostatic, exact on all segments
        dmu_dT = (self.BETA_SUTH * np.sqrt(T) * (0.5 * T + 1.5 * self.S_SUTH)
                  / (T + self.S_SUTH) ** 2)

        J["T", "h"] = dT
        J["p", "h"] = dp
        J["rho", "h"] = dp / (self.R_AIR * T) - rho / T * dT
        J["a", "h"] = self.GAMMA * self.R_AIR / (2.0 * a) * dT
        J["mu", "h"] = dmu_dT * dT

    # ------------------------------------------------- standalone conveniences
    def evaluate(self, h):
        """Return a dict of outputs (rho, p, T, a, mu) at altitudes h [m]."""
        out = {}
        self.compute({"h": np.asarray(h)}, out)
        return out

    def partials(self, h):
        """Return a dict {(out, 'h'): d(out)/dh} at altitudes h [m]."""
        J = {}
        self.compute_partials({"h": np.asarray(h)}, J)
        return J


