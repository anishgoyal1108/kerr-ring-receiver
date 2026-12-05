"""Classical uniform pump: flat states, line detunings, and the pump history for a drive schedule.

Pump equation (time tau = kappa t / 2, field psi = sqrt(2 g / kappa) A):

    d psi0 / d tau = -(1 + i Delta) psi0 + i |psi0|^2 psi0 + F0(tau).
"""

import math

import numpy as np


def flat_state(F0, Delta):
    """Real nonnegative roots rho = |psi0|^2 of F0^2 = rho [(Delta - rho)^2 + 1], ascending.

    One root: monostable. Three roots: bistable (the middle one is unstable).
    F0 may be complex; only |F0| enters.
    """
    F2 = float(abs(F0)) ** 2
    Delta = float(Delta)
    if F2 == 0.0:
        return [0.0]
    roots = np.roots([1.0, -2.0 * Delta, 1.0 + Delta**2, -F2])
    out = []
    for r in roots:
        if abs(r.imag) <= 1e-7 * (1.0 + abs(r.real)) and r.real > 0:
            x = r.real
            for _ in range(50):  # Newton polish on the real cubic
                p = x**3 - 2 * Delta * x**2 + (1 + Delta**2) * x - F2
                dp = 3 * x**2 - 4 * Delta * x + 1 + Delta**2
                if dp == 0.0:
                    break
                step = p / dp
                x -= step
                if abs(step) <= 1e-16 * max(1.0, abs(x)):
                    break
            out.append(float(x))
    out.sort()
    merged = []  # drop near-duplicates (fold points)
    for x in out:
        if not merged or abs(x - merged[-1]) > 1e-9 * max(1.0, x):
            merged.append(x)
    return merged


def line_detuning(m, Delta, *, d2_code=None, d2_lle=None):
    """Detuning zeta_m of line m from its resonance, in units of kappa/2.

    zeta_m = Delta + d2_code m^2 = Delta + d2_lle m^2 / 2.
    Give exactly one of d2_code (Fourier convention: L_m = -(1 + i Delta) - i d2_code m^2)
    or d2_lle (equation convention: + i d2_lle/2 d^2/dtheta^2). Positive is anomalous in both.
    Physical: d2_code = D2 / kappa, with resonances omega_mu = omega_0 + D1 mu + D2 mu^2 / 2.
    """
    if (d2_code is None) == (d2_lle is None):
        raise ValueError(
            "give exactly one of d2_code= or d2_lle= (d2_lle = 2 * d2_code)"
        )
    d2c = float(d2_code) if d2_code is not None else 0.5 * float(d2_lle)
    return float(Delta) + d2c * float(m) ** 2


def _rk4_run(F0, Delta, dtau, psi_init, sub):
    """RK4 with `sub` substeps per half step. Returns psi at step midpoints and at the end."""
    h = dtau / (2 * sub)
    h2, h6 = h / 2.0, h / 6.0
    lin = -(1.0 + 1j * Delta)
    p = complex(psi_init)
    mids = np.empty(len(F0), dtype=complex)
    for k in range(len(F0)):
        F = complex(F0[k])
        for half in (0, 1):
            for _ in range(sub):
                k1 = lin * p + 1j * (p.real * p.real + p.imag * p.imag) * p + F
                q = p + h2 * k1
                k2 = lin * q + 1j * (q.real * q.real + q.imag * q.imag) * q + F
                q = p + h2 * k2
                k3 = lin * q + 1j * (q.real * q.real + q.imag * q.imag) * q + F
                q = p + h * k3
                k4 = lin * q + 1j * (q.real * q.real + q.imag * q.imag) * q + F
                p = p + h6 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            if half == 0:
                mids[k] = p
        if not (abs(p) < 1e150):
            raise FloatingPointError(f"pump diverged at step {k}")
    return mids, p


def pump_trajectory(F0, Delta, dtau, psi_init=0j, *, tol=1e-9, return_end=False):
    """Pump amplitude psi0 at the midpoints of n uniform steps of length dtau.

    F0: array of length n, the (complex) drive held constant on each step, in LLE units
        (F0 = sqrt(8 eta g P / (kappa^2 hbar omega)) for bus power P).
    psi_init: psi0 at the start of the first step (default 0, a cold cavity).
    The ODE is integrated by RK4; the substep count is doubled until two successive
    runs differ by less than 15 * tol, so the returned values have absolute error <= tol.
    return_end=True also returns psi0 at the end of the last step (to chain schedules).
    """
    F0 = np.asarray(F0, dtype=complex).ravel()
    if F0.size == 0:
        raise ValueError("F0 must be a nonempty array (one drive value per step)")
    dtau = float(dtau)
    if not dtau > 0:
        raise ValueError("dtau must be positive")
    rate = (
        1.0
        + abs(float(Delta))
        + float(np.abs(F0).max()) ** (2.0 / 3.0)
        + abs(psi_init) ** 2
    )
    sub = max(1, math.ceil(dtau * rate / 0.1))
    prev, prev_end = _rk4_run(F0, Delta, dtau, psi_init, sub)
    for _ in range(12):
        sub *= 2
        cur, cur_end = _rk4_run(F0, Delta, dtau, psi_init, sub)
        err = max(float(np.abs(cur - prev).max()), abs(cur_end - prev_end))
        if err <= 15.0 * tol:
            return (cur, cur_end) if return_end else cur
        prev, prev_end = cur, cur_end
    raise RuntimeError(
        f"pump_trajectory did not reach tol={tol} (last change {err:.2e})"
    )
