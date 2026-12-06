"""The same channel from complex second moments, integrated forward. Does not import ringbudget.

Complex form of the pair (+m, -m) plus the running filtered outputs, z = (a+, a-, B+, B-):

    dz = (P z + Q z*) dtau + K_A dA + K_B dB,
    P = [[-(1 + i delta), 0, 0, 0], [0, -(1 + i delta), 0, 0], [-sqrt(2 eta) f+*, 0, 0, 0], [0, -sqrt(2 eta) f-*, 0, 0]],
    Q[0, 1] = Q[1, 0] = i psi0^2,   delta = zeta - 2 |psi0|^2,
    K_A = [[s, 0], [0, s], [f+*, 0], [0, f-*]] (s = sqrt(2 eta), bus), K_B = sqrt(2 (1 - eta)) on the cavity rows (intrinsic),
    E[dA dA^H] = E[dB dB^H] = I dtau / 2,  E[dA dA^T] = 0.

Symmetric second moments S = E[z z^H], T = E[z z^T] (centered):
    dS/dtau = P S + S P^H + Q T* + T Q^H + (K_A K_A^H + K_B K_B^H) / 2,
    dT/dtau = P T + T P^T + Q S* + S Q^T,
from S = diag(1/2, 1/2, 0, 0), T = 0. Mean responses to the four real seed directions alpha+ = 1, i; alpha- = 1, i
are integrated alongside: dm/dtau = P m + Q m* + alpha u (s, s, f+*, f-*)-weighted. Everything is one complex ODE
solved by scipy's DOP853 (rtol 1e-10), restarted at every grid point because the filters are piecewise constant.

mode "continuous": the pump psi0(tau) is integrated in the same ODE (no midpoint sampling); the "mean" filter is
built independently here, as the step average of the noiseless output for the seed alpha+ = 1, from a separate
DOP853 run with the same continuous pump.
mode "piecewise": psi0, u and f are read as given step-midpoint values (to compare with the tool's discretization).
"""

import numpy as np
from scipy.integrate import solve_ivp

RTOL, ATOL = 1e-10, 1e-13


def _box(t, a, b):
    return ((t >= a) & (t < b)).astype(float)


def cont_pump_and_mean(
    *, F0_of, breaks, T, dtau, Delta, zeta, eta, u_plus_of, psi_init=0j
):
    """Continuous pump and noiseless mean for seed alpha+ = 1 (u+ given as a function); returns step averages of
    the output on both lines (the "mean" filter before normalization) and psi0 at the grid points."""
    s2e = np.sqrt(2 * eta)
    n = int(round(T / dtau))
    grid = np.arange(n + 1) * dtau

    def rhs(t, y, F0, up):
        psi, ap, am, Ip, Im = y
        rho = abs(psi) ** 2
        de = zeta - 2 * rho
        g = 1j * psi * psi
        dpsi = -(1 + 1j * Delta) * psi + 1j * rho * psi + F0
        dap = -(1 + 1j * de) * ap + g * np.conj(am) + s2e * up
        dam = -(1 + 1j * de) * am + g * np.conj(ap)
        return np.array([dpsi, dap, dam, up - s2e * ap, -s2e * am])

    y = np.array([psi_init, 0, 0, 0, 0], dtype=complex)
    out_vals = np.empty((n + 1, 5), dtype=complex)
    out_vals[0] = y
    pts = sorted(set([0.0, T] + [b for b in breaks if 0 < b < T]))
    for a, b in zip(pts[:-1], pts[1:]):
        tm = 0.5 * (a + b)
        F0, up = F0_of(tm), u_plus_of(tm)
        sel = np.nonzero((grid > a + 1e-12) & (grid <= b + 1e-12))[0]
        sol = solve_ivp(
            rhs,
            (a, b),
            y,
            method="DOP853",
            rtol=RTOL,
            atol=ATOL,
            t_eval=grid[sel],
            args=(F0, up),
        )
        out_vals[sel] = sol.y.T
        y = sol.y[:, -1]
    I = out_vals[:, 3:5]
    avg = (I[1:] - I[:-1]) / dtau  # step averages of the output, lines +, -
    return avg.T.copy(), out_vals[:, 0]


def moments(
    *, T, dtau, eta, zeta, u, f, Delta=None, F0_steps=None, psi_init=0j, psi_mid=None
):
    """Propagate S, T and the four mean responses over n steps; u, f: complex (2, n) unit-norm, piecewise constant.

    Either F0_steps (continuous pump in the ODE) or psi_mid (pump held at the given midpoint values) must be given.
    Returns X (4x4 real, columns: seed Re a+, Im a+, Re a-, Im a-) and V (4x4 real), quadrature order (q+, p+, q-, p-).
    """
    n = u.shape[1]
    s2e, s2i = np.sqrt(2 * eta), np.sqrt(2 * (1 - eta))
    cont = psi_mid is None
    seeds = np.array([[1, 0], [1j, 0], [0, 1], [0, 1j]], dtype=complex)

    def unpack(y):
        return (
            y[0],
            y[1:17].reshape(4, 4),
            y[17:33].reshape(4, 4),
            y[33:49].reshape(4, 4),
        )

    def rhs(t, y, F0, psic, up, um, fp, fm):
        psi, m, S, Tm = unpack(y)
        if cont:
            p0 = psi
            dpsi = -(1 + 1j * Delta) * psi + 1j * abs(psi) ** 2 * psi + F0
        else:
            p0, dpsi = psic, 0j
        de = zeta - 2 * abs(p0) ** 2
        g = 1j * p0 * p0
        P = np.zeros((4, 4), dtype=complex)
        P[0, 0] = P[1, 1] = -(1 + 1j * de)
        P[2, 0] = -s2e * np.conj(fp)
        P[3, 1] = -s2e * np.conj(fm)
        Q = np.zeros((4, 4), dtype=complex)
        Q[0, 1] = Q[1, 0] = g
        KA = np.array(
            [[s2e, 0], [0, s2e], [np.conj(fp), 0], [0, np.conj(fm)]], dtype=complex
        )
        Dn = (KA @ KA.conj().T) / 2
        Dn[0, 0] += s2i**2 / 2
        Dn[1, 1] += s2i**2 / 2
        drv = np.array([s2e * up, 0, np.conj(fp) * up, 0], dtype=complex)
        drm = np.array([0, s2e * um, 0, np.conj(fm) * um], dtype=complex)
        b = np.outer(seeds[:, 0], drv) + np.outer(seeds[:, 1], drm)  # (seed, component)
        dm = m @ P.T + np.conj(m) @ Q.T + b
        dS = P @ S + S @ P.conj().T + Q @ np.conj(Tm) + Tm @ Q.conj().T + Dn
        dT = P @ Tm + Tm @ P.T + Q @ np.conj(S) + S @ Q.T
        return np.concatenate([[dpsi], dm.ravel(), dS.ravel(), dT.ravel()])

    S0 = np.diag([0.5, 0.5, 0, 0]).astype(complex)
    y = np.concatenate([[psi_init], np.zeros(16), S0.ravel(), np.zeros(16)]).astype(
        complex
    )
    nfev = 0
    for k in range(n):
        F0 = F0_steps[k] if cont else 0.0
        pc = 0j if cont else psi_mid[k]
        sol = solve_ivp(
            rhs,
            (k * dtau, (k + 1) * dtau),
            y,
            method="DOP853",
            rtol=RTOL,
            atol=ATOL,
            args=(F0, pc, u[0, k], u[1, k], f[0, k], f[1, k]),
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        nfev += sol.nfev
        y = sol.y[:, -1]
    psi, m, S, Tm = unpack(y)
    X = np.empty((4, 4))
    for j in range(4):
        X[:, j] = [m[j, 2].real, m[j, 2].imag, m[j, 3].real, m[j, 3].imag]
    o = [2, 3]
    So, To = S[np.ix_(o, o)], Tm[np.ix_(o, o)]
    Cxx, Cyy = np.real(So + To) / 2, np.real(So - To) / 2
    Cxy, Cyx = np.imag(To - So) / 2, np.imag(So + To) / 2
    V = np.empty((4, 4))
    for i in range(2):
        for j in range(2):
            V[2 * i, 2 * j] = Cxx[i, j]
            V[2 * i + 1, 2 * j + 1] = Cyy[i, j]
            V[2 * i, 2 * j + 1] = Cxy[i, j]
            V[2 * i + 1, 2 * j] = Cyx[i, j]
    return X, (V + V.T) / 2, dict(nfev=nfev, psi_end=psi)


def gated_case(example, eta, Tp, dtau, T=30.0):
    """"gated" or "normal" point, seed box [2, 2 + Tp) on +m, "mean" filters built here; continuous pump."""
    if example == "gated":
        Delta, d2c, F0v, m = 0.0, 0.0625, np.sqrt(0.625), 4
        F0_of = lambda t: F0v if t < 12.0 else 0.0  # noqa: E731
        breaks = [2.0, 2.0 + Tp, 12.0]
    elif example == "normal":
        Delta, d2c, F0v, m = 1.0, -0.0125, np.sqrt(10.0), 4
        F0_of = lambda t: F0v  # noqa: E731
        breaks = [2.0, 2.0 + Tp]
    else:
        raise ValueError(example)
    zeta = Delta + d2c * m * m
    n = int(round(T / dtau))
    t = (np.arange(n) + 0.5) * dtau
    ub = _box(t, 2.0, 2.0 + Tp)
    ub = ub / np.sqrt(np.sum(ub**2) * dtau)
    amp = 1 / np.sqrt(Tp)
    avg, psi_grid = cont_pump_and_mean(
        F0_of=F0_of,
        breaks=breaks,
        T=T,
        dtau=dtau,
        Delta=Delta,
        zeta=zeta,
        eta=eta,
        u_plus_of=lambda tt: amp if 2.0 <= tt < 2.0 + Tp else 0.0,
    )
    f = avg / np.sqrt(np.sum(np.abs(avg) ** 2, axis=1) * dtau)[:, None]
    u = np.vstack([ub, np.zeros(n)]).astype(complex)
    F0_steps = np.array([F0_of(x) for x in t], dtype=complex)
    X, V, info = moments(
        T=T, dtau=dtau, eta=eta, zeta=zeta, u=u, f=f, Delta=Delta, F0_steps=F0_steps
    )
    info.update(f=f, u=u, psi_grid=psi_grid, zeta=zeta, Delta=Delta)
    return X, V, info
