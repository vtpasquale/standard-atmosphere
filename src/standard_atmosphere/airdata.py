"""Air data from airspeed and atmosphere state (pure NumPy; no OpenMDAO dependency)."""
import numpy as np

from standard_atmosphere.atmosphere import Atmosphere, _call

__all__ = ["AirData"]

_GAM = Atmosphere.GAMMA
_EXP = _GAM / (_GAM - 1.0)                    # 3.5
_P0 = Atmosphere.P0_SL
_RHO0 = Atmosphere.RHO0_SL
_A0 = np.sqrt(_GAM * Atmosphere.R_AIR * Atmosphere.T0_SL)   # 340.294 m/s
_CP = _GAM * Atmosphere.R_AIR / (_GAM - 1.0)


def _pitot_ratio(M):
    """
    Pitot-to-static pressure ratio P(M) = p_pitot / p, dP/dM, and P - 1
    (computed without cancellation at low Mach).

    M <= 1: isentropic,      P = (1 + (g-1)/2 M^2)^(g/(g-1))
    M  > 1: Rayleigh pitot,  P = ((g+1)/2 M^2)^(g/(g-1)) * ((g+1)/(2g M^2 - (g-1)))^(1/(g-1))
    The branches match in value and slope at M = 1 (C1).
    """
    g = _GAM
    sup = np.real(M) > 1.0
    P = np.empty_like(M)
    dP = np.empty_like(M)
    Ms = M[~sup]
    base = 1.0 + 0.5 * (g - 1.0) * Ms**2
    P[~sup] = base**_EXP
    dP[~sup] = g * Ms * base ** (1.0 / (g - 1.0))
    Pm1 = np.empty_like(M)
    Pm1[~sup] = np.expm1(_EXP * np.log1p(0.5 * (g - 1.0) * Ms**2))
    Mp = M[sup]
    den = 2.0 * g * Mp**2 - (g - 1.0)
    Fp = (0.5 * (g + 1.0) * Mp**2) ** _EXP * ((g + 1.0) / den) ** (1.0 / (g - 1.0))
    P[sup] = Fp
    dP[sup] = Fp * (2.0 * _EXP / Mp - 4.0 * g * Mp / ((g - 1.0) * den))
    Pm1[sup] = Fp - 1.0
    return P, dP, Pm1


def _invert_pitot_ratio(x, iters=40):
    """
    Mach number M with P(M) = 1 + x (x = qc/p0 >= 0). Complex-step safe.

    Takes x rather than r = 1 + x so the subsonic branch can use
    log1p/expm1 and keep full precision at low speed.
    """
    g = _GAM
    x = np.asarray(x)
    r = 1.0 + x
    M = np.empty_like(x)
    r1 = (1.0 + 0.5 * (g - 1.0)) ** _EXP          # P(1) = 1.8929
    sub = np.real(r) <= r1
    M[sub] = np.sqrt(2.0 / (g - 1.0) * np.expm1(np.log1p(x[sub]) / _EXP))
    if np.any(~sub):
        rs = r[~sub]
        Ms = np.sqrt(rs / r1) + 0j * rs               # start: P ~ M^2 growth
        for _ in range(iters):                         # Newton on ln P(M) = ln r
            P, dP, _ = _pitot_ratio(Ms)
            Ms = Ms - (np.log(P) - np.log(rs)) / (dP / P)
        M[~sub] = Ms if np.iscomplexobj(r) else np.real(Ms)
    return M


class AirData:
    """
    Air data from airspeed and atmosphere state.

    Same interface pattern as :class:`Atmosphere`; array sizes come from the
    inputs, which broadcast against each other::

        air = AirData()(V=250.0, **Atmosphere()(10000.0))

    The OpenMDAO version is :class:`standard_atmosphere.AirDataComp`.

    Inputs are only those required by the requested outputs:

    =======  ==========  ============================================  ===============
    Output   Units       Definition                                    Inputs
    =======  ==========  ============================================  ===============
    mach     --          V / a                                         V, a
    q        Pa          0.5 rho V^2                                   rho, V
    re       1/m         unit Reynolds number rho V / mu               rho, V, mu
    eas      m/s         equivalent airspeed V sqrt(rho / rho0)        rho, V
    Tt       K           total temperature T + V^2 / (2 cp)            T, V
    pt       Pa          isentropic total pressure p (1+0.2 M^2)^3.5   p, V, a
    qc       Pa          impact pressure p_pitot - p (Rayleigh, M>1)   p, V, a
    cas      m/s         calibrated airspeed (sea-level pitot calib.)  p, V, a
    =======  ==========  ============================================  ===============

    ``outputs`` defaults to "all". Calibrated airspeed uses the subsonic
    isentropic relation for CAS <= a0 and the Rayleigh pitot formula above it
    (solved by Newton iteration), and is C1 across Mach 1. V should be >= 0;
    at V = 0, the cas partials use their analytic limits.
    """

    OUTPUT_INFO = {   # name: (units, description, inputs)
        "mach": (None, "Mach number", ("V", "a")),
        "q":    ("Pa", "dynamic pressure", ("rho", "V")),
        "re":   ("1/m", "unit Reynolds number", ("rho", "V", "mu")),
        "eas":  ("m/s", "equivalent airspeed", ("rho", "V")),
        "Tt":   ("K", "total temperature", ("T", "V")),
        "pt":   ("Pa", "isentropic total pressure", ("p", "V", "a")),
        "qc":   ("Pa", "impact pressure", ("p", "V", "a")),
        "cas":  ("m/s", "calibrated airspeed", ("p", "V", "a")),
    }
    INPUT_INFO = {
        "V": ("m/s", "true airspeed"),
        "rho": ("kg/m**3", "density"),
        "p": ("Pa", "static pressure"),
        "T": ("K", "static temperature"),
        "a": ("m/s", "speed of sound"),
        "mu": ("Pa*s", "dynamic viscosity"),
    }
    DEFAULT_OUTPUTS = "all"

    def __init__(self, outputs=DEFAULT_OUTPUTS):
        self.options = {"outputs": outputs}
        self._requested_outputs()

    _requested_outputs = Atmosphere._requested_outputs

    def _requested_inputs(self):
        need = {i for n in self._requested_outputs() for i in self.OUTPUT_INFO[n][2]}
        return tuple(i for i in self.INPUT_INFO if i in need)

    # ------------------------------------------------------------- model
    def _eval(self, inputs, with_partials):
        names = self._requested_outputs()
        x = {k: np.atleast_1d(inputs[k]) for k in self._requested_inputs()}
        out, J = {}, {}
        V = x["V"]
        if {"pt", "qc", "cas"} & set(names):
            p, a = x["p"], x["a"]
            M = V / a
            M_V, M_a = 1.0 / a, -M / a

        for n in names:
            if n == "mach":
                a = x["a"]
                out[n] = V / a
                J[n, "V"], J[n, "a"] = 1.0 / a, -V / a**2
            elif n == "q":
                rho = x["rho"]
                out[n] = 0.5 * rho * V**2
                J[n, "rho"], J[n, "V"] = 0.5 * V**2, rho * V
            elif n == "re":
                rho, mu = x["rho"], x["mu"]
                re = rho * V / mu
                out[n] = re
                J[n, "rho"], J[n, "V"], J[n, "mu"] = V / mu, rho / mu, -re / mu
            elif n == "eas":
                rho = x["rho"]
                s = np.sqrt(rho / _RHO0)
                out[n] = V * s
                J[n, "rho"], J[n, "V"] = 0.5 * V / (s * _RHO0), s
            elif n == "Tt":
                out[n] = x["T"] + V**2 / (2.0 * _CP)
                J[n, "T"], J[n, "V"] = np.ones_like(V), V / _CP
            elif n == "pt":
                base = 1.0 + 0.5 * (_GAM - 1.0) * M**2
                pt = p * base**_EXP
                dpt_dM = p * _GAM * M * base ** (1.0 / (_GAM - 1.0))
                out[n] = pt
                J[n, "p"], J[n, "V"], J[n, "a"] = base**_EXP, dpt_dM * M_V, dpt_dM * M_a
            elif n in ("qc", "cas"):
                _, dP, Pm1 = _pitot_ratio(M)
                qc = p * Pm1
                qc_p, qc_V, qc_a = Pm1, p * dP * M_V, p * dP * M_a
                if n == "qc":
                    out[n] = qc
                    J[n, "p"], J[n, "V"], J[n, "a"] = qc_p, qc_V, qc_a
                    continue
                Mc = _invert_pitot_ratio(qc / _P0)
                out[n] = _A0 * Mc
                if with_partials:
                    _, dPc, _ = _pitot_ratio(Mc)
                    zero = np.real(Mc) == 0.0
                    dPc_safe = np.where(zero, 1.0, dPc)
                    # d cas / d qc = a0 / (p0 P'(Mc)); write V and a terms via
                    # P'(M)/P'(Mc) so the V -> 0 limit (-> sqrt(p0/p)) is finite.
                    ratio = np.where(zero, np.sqrt(_P0 / p), dP / dPc_safe)
                    k = _A0 * p / _P0 * ratio
                    J[n, "V"] = k * M_V
                    J[n, "a"] = k * M_a
                    J[n, "p"] = np.where(zero, 0.0, _A0 / (_P0 * dPc_safe) * qc_p)
        return out, J

    def compute(self, inputs, outputs):
        out, _ = self._eval(inputs, False)
        for k, v in out.items():
            outputs[k] = v

    def compute_partials(self, inputs, J):
        _, Jd = self._eval(inputs, True)
        for k, v in Jd.items():
            J[k] = v

    # ------------------------------------------------- standalone conveniences
    def _pick(self, inputs):
        need = self._requested_inputs()
        missing = [k for k in need if k not in inputs]
        if missing:
            raise TypeError(f"Missing input(s) {missing} for outputs {self._requested_outputs()}")
        return {k: inputs[k] for k in need}      # extra keys (e.g. from Atmosphere) ignored

    def evaluate(self, **inputs):
        """Return {name: value}; pass inputs as keywords (V=..., rho=...)."""
        return _call(self.compute, self._pick(inputs))

    def partials(self, **inputs):
        """Return {(output, input): derivative} for the requested outputs."""
        return _call(self.compute_partials, self._pick(inputs))

    __call__ = evaluate
