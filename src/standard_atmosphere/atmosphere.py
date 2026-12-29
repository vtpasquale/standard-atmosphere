"""U.S. Standard Atmosphere 1976 (pure NumPy; no OpenMDAO dependency)."""
import numpy as np

__all__ = ["Atmosphere"]


class Atmosphere:
    """
    US Standard Atmosphere 1976.

    Pure NumPy; array sizes come from the inputs (scalars or any shape)::

        atm = Atmosphere(smooth_width=200.0)
        out = atm(h, dT=15.0)              # same as atm.evaluate(h, dT)
        J = atm.partials(h, dT=15.0)

    The interface mirrors an OpenMDAO ``ExplicitComponent``
    (``options``, ``compute(inputs, outputs)``, ``compute_partials(inputs, J)``
    on any mapping), so :class:`standard_atmosphere.AtmosphereComp` inherits
    the model logic unchanged.

    Inputs (broadcast against each other)
    -------------------------------------
    h  : geometric altitude [m]
    dT : temperature offset from standard [K], default 0 (ISA + dT day).
         Pressure-altitude convention: p(h) is the standard pressure, T is the
         standard temperature + dT, and rho = p / (R T).

    Outputs (same shape as the broadcast inputs; select with ``outputs``)
    ---------------------------------------------------------------------
    Default (everything AirData needs): rho, p, T, a, mu
    Optional: nu, T_ratio, p_ratio, rho_ratio, H, k, mfp   (see ``Atmosphere.OUTPUT_INFO``)
    ``outputs="all"`` selects everything.

    Partials are elementwise: J[out, "h"] and J[out, "dT"] have the output shape.

    Options
    -------
    check_bounds (raise outside [-5, 86] km), smooth_width (m, default 0), outputs.

    With smooth_width = 0 this is the exact piecewise USSA-1976 model: values
    are C0, but dT/dh jumps at the layer boundaries (11, 20, 32, 47, 51, 71,
    84.852 km geopotential). With smooth_width = d > 0, T(H) is rounded by a
    quadratic over [Hb - d, Hb + d] at each boundary and pressure is
    integrated hydrostatically through it, making all outputs C1. T is exact
    outside those bands; inside, |T - T_exact| <= |dL| d / 4 (0.33 K at the
    tropopause for d = 200 m). d must be < 2000 m.

    Everything is complex-step safe.
    """

    # Physical constants (U.S. Standard Atmosphere 1976)
    G0 = 9.80665            # m/s^2
    R_AIR = 287.05287       # J/(kg K)
    R_EARTH = 6356766.0     # m, effective radius for geopotential conversion
    GAMMA = 1.4             # ratio of specific heats for air
    T0_SL = 288.15          # K
    P0_SL = 101325.0        # Pa
    RHO0_SL = P0_SL / (R_AIR * T0_SL)   # 1.225 kg/m^3
    BETA_SUTH = 1.458e-6    # kg/(s m K^0.5), Sutherland viscosity
    S_SUTH = 110.4          # K
    K_COND = 2.64638e-3     # W/(m K^1.5), thermal conductivity (Eq. 53)
    R_STAR = 8.31432e3      # J/(kmol K), universal gas constant
    N_A = 6.022169e26       # 1/kmol, Avogadro
    SIGMA_MOL = 3.65e-10    # m, effective collision diameter (Eq. 70)

    # Strict USSA-1976 bounds (used when check_bounds=True)
    Z_MIN = -5000.0         # m geometric
    Z_MAX = 86000.0         # m geometric (84.852 km geopotential)

    # Layer definitions (geopotential base [m], lapse rate [K/m]). The final
    # isothermal layer gives smooth exponential decay above 86 km geometric.
    H_BASE = np.array([0.0, 11000.0, 20000.0, 32000.0, 47000.0, 51000.0, 71000.0, 84852.0])
    L_BASE = np.array([-0.0065, 0.0, 0.0010, 0.0028, 0.0, -0.0028, -0.0020, 0.0])

    DEFAULT_OUTPUTS = ("rho", "p", "T", "a", "mu")
    OUTPUT_INFO = {          # name: (units, description)
        "rho":   ("kg/m**3", "density"),
        "p":     ("Pa", "static pressure"),
        "T":     ("K", "static temperature"),
        "a":     ("m/s", "speed of sound"),
        "mu":    ("Pa*s", "dynamic viscosity (Sutherland)"),
        "nu":    ("m**2/s", "kinematic viscosity, mu/rho"),
        "T_ratio": (None, "temperature ratio T/T0 (theta)"),
        "p_ratio": (None, "pressure ratio p/p0 (delta)"),
        "rho_ratio": (None, "density ratio rho/rho0 (sigma)"),
        "H":     ("m", "geopotential altitude"),
        "k":     ("W/(m*K)", "thermal conductivity (USSA-76 Eq. 53)"),
        "mfp":   ("m", "mean free path (USSA-76 Eq. 70)"),
    }
    INPUT_INFO = {"h": ("m", "geometric altitude"),
                  "dT": ("K", "temperature offset from standard (ISA + dT)")}

    # ------------------------------------------------------------------ setup
    def __init__(self, check_bounds=False, smooth_width=0.0, outputs=DEFAULT_OUTPUTS):
        # Standalone construction. AtmosphereComp bypasses this and uses
        # ExplicitComponent.__init__ + initialize().
        self.options = {
            "check_bounds": bool(check_bounds),
            "smooth_width": float(smooth_width),
            "outputs": outputs,
        }
        self._requested_outputs()   # validate early

    def _requested_outputs(self):
        req = self.options["outputs"]
        if isinstance(req, str):
            if req != "all":
                raise ValueError('outputs must be a sequence of names or "all".')
            return tuple(self.OUTPUT_INFO)
        req = tuple(req)
        bad = [n for n in req if n not in self.OUTPUT_INFO]
        if bad:
            raise ValueError(f"Unknown output(s) {bad}; valid: {list(self.OUTPUT_INFO)}")
        return req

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

    def _state(self, inputs):
        """Base state T, p, H and their derivatives with respect to h."""
        z = np.atleast_1d(inputs["h"])
        self._check(z)
        dT_off = inputs["dT"] if "dT" in inputs else 0.0
        H0s, T0s, p0s, Ls, ks = self._segments()
        H = self.R_EARTH * z / (self.R_EARTH + z)
        dH_dz = (self.R_EARTH / (self.R_EARTH + z)) ** 2
        idx = np.clip(np.searchsorted(H0s, np.real(H), side="right") - 1, 0, len(H0s) - 1)
        T0, p0, L, k = T0s[idx], p0s[idx], Ls[idx], ks[idx]
        s = H - H0s[idx]
        T_std = T0 + L * s + 0.5 * k * s**2
        p = p0 * np.exp(-self.G0 / self.R_AIR * self._hydro_integral(s, T0, L, k))
        return dict(
            T=T_std + dT_off, p=p, H=H,
            T_h=(L + k * s) * dH_dz,
            p_h=-p / (self.R_AIR * T_std) * self.G0 * dH_dz,   # hydrostatic, standard day
            H_h=dH_dz,
        )

    def _properties(self, T, p, names):
        """
        Values and partials wrt T and p of each requested property.

        Returns {name: (value, d/dT, d/dp)}; d/dT or d/dp is None when the
        property does not depend on that variable.
        """
        R, out = self.R_AIR, {}
        rho = p / (R * T)
        need_mu = {"mu", "nu"} & set(names)
        if need_mu:
            mu = self.BETA_SUTH * T**1.5 / (T + self.S_SUTH)
            mu_T = (self.BETA_SUTH * np.sqrt(T) * (0.5 * T + 1.5 * self.S_SUTH)
                    / (T + self.S_SUTH) ** 2)
        for n in names:
            if n == "rho":
                out[n] = (rho, -rho / T, 1.0 / (R * T))
            elif n == "p":
                out[n] = (p, None, np.ones_like(p))
            elif n == "T":
                out[n] = (T, np.ones_like(T), None)
            elif n == "a":
                a = np.sqrt(self.GAMMA * R * T)
                out[n] = (a, a / (2.0 * T), None)
            elif n == "mu":
                out[n] = (mu, mu_T, None)
            elif n == "nu":
                nu = mu / rho
                out[n] = (nu, (mu_T * T + mu) * R / p, -nu / p)
            elif n == "T_ratio":
                out[n] = (T / self.T0_SL, np.full_like(T, 1.0 / self.T0_SL), None)
            elif n == "p_ratio":
                out[n] = (p / self.P0_SL, None, np.full_like(p, 1.0 / self.P0_SL))
            elif n == "rho_ratio":
                out[n] = (rho / self.RHO0_SL, -rho / T / self.RHO0_SL,
                          1.0 / (R * T * self.RHO0_SL))
            elif n == "k":
                e = 10.0 ** (-12.0 / T)
                D = T + 245.4 * e
                D_T = 1.0 + 245.4 * e * np.log(10.0) * 12.0 / T**2
                kc = self.K_COND * T**1.5 / D
                out[n] = (kc, self.K_COND * (1.5 * np.sqrt(T) * D - T**1.5 * D_T) / D**2, None)
            elif n == "mfp":
                c = self.R_STAR / (np.sqrt(2.0) * np.pi * self.N_A * self.SIGMA_MOL**2)
                lam = c * T / p
                out[n] = (lam, c / p, -lam / p)
        return out

    def compute(self, inputs, outputs):
        st = self._state(inputs)
        names = self._requested_outputs()
        props = self._properties(st["T"], st["p"], [n for n in names if n != "H"])
        for n in names:
            outputs[n] = st["H"] if n == "H" else props[n][0]

    def compute_partials(self, inputs, J):
        st = self._state(inputs)
        names = self._requested_outputs()
        props = self._properties(st["T"], st["p"], [n for n in names if n != "H"])
        for n in names:
            if n == "H":
                J[n, "h"] = st["H_h"]
                continue
            _, f_T, f_p = props[n]
            d_h = 0.0
            if f_T is not None:
                d_h = d_h + f_T * st["T_h"]
                J[n, "dT"] = f_T                    # dT/d(dT) = 1, dp/d(dT) = 0
            if f_p is not None:
                d_h = d_h + f_p * st["p_h"]
            J[n, "h"] = d_h

    def depends_on_dT(self, name):
        """True if output ``name`` depends on the temperature offset input."""
        return name not in ("p", "p_ratio", "H")

    # ------------------------------------------------- standalone conveniences
    def evaluate(self, h, dT=0.0):
        """Return {name: value} for the requested outputs; h and dT broadcast."""
        return _call(self.compute, {"h": h, "dT": dT})

    def partials(self, h, dT=0.0):
        """Return {(name, 'h' or 'dT'): derivative} for the requested outputs."""
        return _call(self.compute_partials, {"h": h, "dT": dT})

    __call__ = evaluate


def _call(method, inputs):
    """
    Run ``method(inputs, result)`` on flattened, broadcast inputs and reshape
    every result to the broadcast shape (0-d inputs give NumPy scalars).
    """
    arrays = np.broadcast_arrays(*(np.asarray(v) for v in inputs.values()))
    shape = arrays[0].shape
    flat = {k: np.ravel(v) for k, v in zip(inputs, arrays)}
    res = {}
    method(flat, res)
    return {k: np.broadcast_to(v, (int(np.prod(shape)),)).reshape(shape)[()]
            for k, v in res.items()}
