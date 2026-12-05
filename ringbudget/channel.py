"""Finite-window Gaussian channel of the mirror pair (+m, -m) of a uniformly pumped Kerr ring.

State z = (x_c, x_o): four cavity quadratures (q+, p+, q-, p-) and four quadratures of the
running filtered outputs B_pm = int f_pm^* a_out,pm dtau. With G = R(f+^*) + R(f-^*),
U = R(u+) + R(u-):

    dz = M z dtau + L_b (dW_b + U d_in dtau) + L_i dW_i,
    M = [[A, 0], [-sqrt(2 eta) G, 0]],  L_b = [sqrt(2 eta) I; G],  L_i = [sqrt(2(1 - eta)) I; 0],
    dSigma/dtau = M Sigma + Sigma M^T + D,  D = (1/4) [[2 I, sqrt(2 eta) G^T], [sqrt(2 eta) G, G G^T]],
    dZ/dtau = M Z + L_b U.

At the end of the window X = Z_o (4x4) and V = Sigma_oo. Each step is propagated exactly
(matrix exponentials; the covariance by Van Loan's block form) with the controls frozen
at their step-midpoint values.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov

from ._core import I4, blockdiag2, cp_matrix_min, drift, rconj, rmul, seed_vector


@dataclass
class Channel:
    """Gaussian channel from the input modes (u+, u-) to the collected modes (f+, f-).

    d_out = X d_in,  V_out = X V_in X^T + Y,  Y = V - X X^T / 4.
    V is the output covariance for vacuum (or coherent states) on every input.
    Quadrature order (q+, p+, q-, p-); vacuum variance 1/4.
    """

    X: np.ndarray
    V: np.ndarray
    Y: np.ndarray
    cp_min: float  # smallest eigenvalue of the CP matrix (>= 0 up to round-off)
    n_seed: float  # peak mean sideband photons per input photon (nan for cw_channel)
    n_vac: float  # peak vacuum excess <a^dag a> in the cavity, per line
    eta: float
    kind: str  # "propagate" or "cw"
    dtau: float = np.nan
    n_steps: int = 0
    u: np.ndarray = None  # normalized input envelopes, shape (2, n)
    f: np.ndarray = None  # normalized filters, shape (2, n)
    u_norm: np.ndarray = None  # original norms sqrt(sum |u|^2 dtau) per line
    f_norm: np.ndarray = None
    seed: np.ndarray = (
        None  # unit complex pair used for "mean" filters and n_seed, or None
    )
    abar: np.ndarray = None  # mean cavity amplitudes (2, n) at step ends, per unit seed
    out_mean: np.ndarray = None  # noiseless output step averages (2, n), per unit seed
    info: dict = field(default_factory=dict)

    def summary(self):
        lines = [f"Channel ({self.kind}), eta = {self.eta:g}"]
        if self.kind == "propagate":
            lines.append(
                f"  steps {self.n_steps} x dtau {self.dtau:g} (window {self.n_steps * self.dtau:g})"
            )
        lines.append(
            f"  cp_min = {self.cp_min:+.2e}, n_seed = {self.n_seed:.4g}, n_vac = {self.n_vac:.4g}"
        )
        with np.printoptions(precision=5, suppress=True):
            lines.append(f"  X =\n{self.X}\n  V =\n{self.V}")
        return "\n".join(lines)


def _as_lines(x, n, name):
    x = np.asarray(x, dtype=complex)
    if x.ndim == 1:
        x = np.vstack([x, x])
    if x.shape != (2, n):
        raise ValueError(f"{name} must have shape (2, {n}) or ({n},), got {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} has non-finite entries")
    return x


def _unique_rows(cols):
    """Unique rows of a complex (n, k) array, compared exactly. Returns (unique rows, inverse index)."""
    key = np.ascontiguousarray(np.column_stack([cols.real, cols.imag]))
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    k = cols.shape[1]
    return uniq[:, :k] + 1j * uniq[:, k:], np.asarray(inv).ravel()


def _cavity_mean(psi0, zeta, eta, dtau, u, chat):
    """Mean cavity quadratures for a unit seed chat: values at step ends and step averages, each (n, 4)."""
    n = len(psi0)
    rows, inv = _unique_rows(np.column_stack([psi0, u[0], u[1]]))
    A = drift(rows[:, 0], zeta)
    Um = blockdiag2(rmul(rows[:, 1]), rmul(rows[:, 2]))
    s = np.sqrt(2.0 * eta) * (Um @ chat)  # (m, 4) forcing
    E = np.zeros((len(rows), 9, 9))
    E[:, :4, :4] = A
    E[:, :4, 4] = s
    E[:, 5:, :4] = I4
    E = expm(E * dtau)
    x = np.zeros(4)
    ends = np.empty((n, 4))
    avgs = np.empty((n, 4))
    v = np.zeros(9)
    for k in range(n):
        v[:4] = x
        v[4] = 1.0
        v[5:] = 0.0
        y = E[inv[k]] @ v
        x = y[:4]
        ends[k] = x
        avgs[k] = y[5:] / dtau
    return ends, avgs


def propagate(
    psi0, zeta, eta, dtau, u, f, *, seed=None, initial="vacuum", _drop_cross=False
):
    """Channel (X, V) of the pair (+m, -m) over n steps of length dtau.

    psi0 : complex array (n,), pump amplitude at step midpoints (pump_trajectory, or line 0 of an LLE run).
    zeta : detuning of line m, line_detuning(m, Delta, d2_code=... or d2_lle=...).
    eta  : bus share kappa_ex / kappa, 0 <= eta <= 1.
    u    : complex (2, n) or (n,) input envelopes (lines +m, -m) at step midpoints; renormalized so that
           sum |u|^2 dtau = 1 per line. A zero line is allowed (no seed there).
    f    : complex (2, n) or (n,) filters, renormalized likewise (a zero filter is an error), or "mean":
           f proportional to the step-averaged noiseless output on each line for the stated seed.
    seed : complex pair (alpha+, alpha-); only its direction matters. Needed for f="mean";
           sets n_seed and the stored mean waveforms.
    initial : "vacuum" (cavity sidebands in vacuum at the first step) or "stationary"
           (Lyapunov solution for the first step's drift; error unless that drift is stable).
    _drop_cross : validation only. Removes the bus reflection-cavity correlation from D
           (a deliberately wrong model, so the tests can check that it is rejected).
    """
    eta = float(eta)
    if not 0.0 <= eta <= 1.0:
        raise ValueError("eta must lie in [0, 1]")
    dtau = float(dtau)
    if not dtau > 0:
        raise ValueError("dtau must be positive")
    u_arr = np.asarray(u, dtype=complex)
    n = u_arr.shape[-1]
    psi0 = np.asarray(psi0, dtype=complex)
    if psi0.ndim == 0:
        psi0 = np.full(n, complex(psi0))
    psi0 = psi0.ravel()
    if len(psi0) != n:
        raise ValueError(f"psi0 has {len(psi0)} steps but u has {n}")
    if not np.all(np.isfinite(psi0)):
        raise ValueError("psi0 has non-finite entries")

    u = _as_lines(u_arr, n, "u")
    u_norm = np.sqrt(np.sum(np.abs(u) ** 2, axis=1) * dtau)
    if np.all(u_norm == 0):
        raise ValueError("u is zero on both lines")
    u = np.where(
        u_norm[:, None] > 0, u / np.where(u_norm > 0, u_norm, 1.0)[:, None], 0.0
    )

    chat = cseed = None
    if seed is not None:
        chat, cseed = seed_vector(seed)
        for line in (0, 1):
            if cseed[line] != 0 and u_norm[line] == 0:
                raise ValueError(
                    f"seed has amplitude on line {'+-'[line]}m but u is zero there"
                )

    abar = out_mean = None
    if chat is not None:
        ends, avgs = _cavity_mean(psi0, zeta, eta, dtau, u, chat)
        abar = np.vstack([ends[:, 0] + 1j * ends[:, 1], ends[:, 2] + 1j * ends[:, 3]])
        uin = np.vstack([cseed[0] * u[0], cseed[1] * u[1]])
        out_mean = uin - np.sqrt(2.0 * eta) * np.vstack(
            [avgs[:, 0] + 1j * avgs[:, 1], avgs[:, 2] + 1j * avgs[:, 3]]
        )

    if isinstance(f, str):
        if f != "mean":
            raise ValueError(f"unknown filter recipe {f!r}; use 'mean' or an array")
        if out_mean is None:
            raise ValueError('f="mean" needs a seed')
        scale = np.abs(out_mean).max()
        for line in (0, 1):
            if not np.abs(out_mean[line]).max() > 1e-12 * scale:
                raise ValueError(
                    f"f='mean': the noiseless output on line {'+-'[line]}m is zero "
                    "(e.g. pump off); give an explicit filter"
                )
        f = out_mean.copy()
    f = _as_lines(f, n, "f")
    f_norm = np.sqrt(np.sum(np.abs(f) ** 2, axis=1) * dtau)
    if np.any(f_norm == 0):
        raise ValueError(
            "a filter is zero on one line; every collected mode needs a nonzero filter"
        )
    f = f / f_norm[:, None]

    # ---- per-step matrices, built once for each distinct set of controls
    rows, inv = _unique_rows(np.column_stack([psi0, u[0], u[1], f[0], f[1]]))
    m = len(rows)
    A = drift(rows[:, 0], zeta)
    Um = blockdiag2(rmul(rows[:, 1]), rmul(rows[:, 2]))
    G = blockdiag2(rmul(np.conj(rows[:, 3])), rmul(np.conj(rows[:, 4])))
    s2e = np.sqrt(2.0 * eta)
    M = np.zeros((m, 8, 8))
    M[:, :4, :4] = A
    M[:, 4:, :4] = -s2e * G
    Lb = np.zeros((m, 8, 4))
    Lb[:, :4, :] = s2e * I4
    Lb[:, 4:, :] = G
    D = np.zeros((m, 8, 8))
    D[:, :4, :4] = 0.5 * I4
    D[:, 4:, 4:] = G @ np.swapaxes(G, 1, 2) / 4.0
    if not _drop_cross:
        D[:, :4, 4:] = s2e * np.swapaxes(G, 1, 2) / 4.0
        D[:, 4:, :4] = s2e * G / 4.0

    E = np.zeros((m, 12, 12))  # mean: exp([[M, Lb U], [0, 0]] dtau)
    E[:, :8, :8] = M
    E[:, :8, 8:] = Lb @ Um
    E = expm(E * dtau)
    P, Gam = E[:, :8, :8].copy(), E[:, :8, 8:].copy()
    H = np.zeros((m, 16, 16))  # covariance: Van Loan
    H[:, :8, :8] = -M
    H[:, :8, 8:] = D
    H[:, 8:, 8:] = np.swapaxes(M, 1, 2)
    H = expm(H * dtau)
    Phi = np.swapaxes(H[:, 8:, 8:], 1, 2).copy()
    Q = Phi @ H[:, :8, 8:]
    Q = (Q + np.swapaxes(Q, 1, 2)) / 2.0
    PhiT = np.swapaxes(Phi, 1, 2).copy()

    # ---- initial state
    S = np.zeros((8, 8))
    if initial == "vacuum":
        S[:4, :4] = I4 / 4.0
    elif initial == "stationary":
        A0 = drift(psi0[0], zeta)
        if np.linalg.eigvals(A0).real.max() >= 0:
            raise ValueError(
                "initial='stationary' needs a stable pair at the first step"
            )
        S[:4, :4] = solve_continuous_lyapunov(A0, -0.5 * I4)
        S[:4, :4] = (S[:4, :4] + S[:4, :4].T) / 2.0
    else:
        raise ValueError("initial must be 'vacuum' or 'stationary'")
    nvac0 = max(S[0, 0] + S[1, 1], S[2, 2] + S[3, 3]) - 0.5

    Z = np.zeros((8, 4))
    Zc = np.empty((n, 4, 4))
    Sd = np.empty((n, 4))
    for k in range(n):
        j = inv[k]
        Z = P[j] @ Z + Gam[j]
        S = Phi[j] @ S @ PhiT[j] + Q[j]
        Zc[k] = Z[:4]
        Sd[k] = S[[0, 1, 2, 3], [0, 1, 2, 3]]
    S = (S + S.T) / 2.0
    X = Z[4:].copy()
    V = S[4:, 4:].copy()

    n_vac = float(
        max(nvac0, (Sd[:, 0] + Sd[:, 1]).max() - 0.5, (Sd[:, 2] + Sd[:, 3]).max() - 0.5)
    )
    if chat is not None:
        a = Zc @ chat
        n_seed = float(
            max(
                (a[:, 0] ** 2 + a[:, 1] ** 2).max(), (a[:, 2] ** 2 + a[:, 3] ** 2).max()
            )
        )
    else:  # worst case over seed directions
        n_seed = 0.0
        for sl in (slice(0, 2), slice(2, 4)):
            B = Zc[:, sl, :]
            n_seed = max(
                n_seed, float(np.linalg.eigvalsh(B @ np.swapaxes(B, 1, 2)).max())
            )

    return Channel(
        X=X,
        V=V,
        Y=V - X @ X.T / 4.0,
        cp_min=cp_matrix_min(X, V),
        n_seed=n_seed,
        n_vac=n_vac,
        eta=eta,
        kind="propagate",
        dtau=dtau,
        n_steps=n,
        u=u,
        f=f,
        u_norm=u_norm,
        f_norm=f_norm,
        seed=cseed,
        abar=abar,
        out_mean=out_mean,
        info={
            "zeta": float(zeta),
            "initial": initial,
            "unique_steps": m,
            "drop_cross": bool(_drop_cross),
        },
    )


def cw_channel(rho, delta, eta, phi_p=0.0):
    """Zero-frequency CW channel of the pair (closed 4x4 form).

    rho = |psi0|^2, delta = zeta_m - 2 rho, eta = bus share, phi_p = pump phase (psi0^2 = rho e^{2 i phi_p}).
    mu = 1 - 2 eta (1 - i delta)/D, nu = -2 i eta psi0^2 / D,
    lam1 = -2 sqrt(eta(1-eta)) (1 - i delta)/D, lam2 = -2 i sqrt(eta(1-eta)) psi0^2 / D,  D = 1 + delta^2 - rho^2.
    X = [[R(mu), C(nu)], [C(nu), R(mu)]],  V = (X X^T + Z Z^T)/4 with Z from (lam1, lam2).
    Requires D > 0 (stable pair). eta = 0 gives the bypass X = I, V = I/4.
    """
    rho, delta, eta = float(rho), float(delta), float(eta)
    if rho < 0:
        raise ValueError("rho = |psi0|^2 must be >= 0")
    if not 0.0 <= eta <= 1.0:
        raise ValueError("eta must lie in [0, 1]")
    Dn = 1.0 + delta**2 - rho**2
    if not Dn > 0:
        raise ValueError(
            f"unstable pair: 1 + delta^2 - rho^2 = {Dn:.3g} <= 0 (at or above threshold)"
        )
    psi2 = rho * np.exp(2j * float(phi_p))
    ls = np.sqrt(eta * (1.0 - eta))
    mu = 1.0 - 2.0 * eta * (1.0 - 1j * delta) / Dn
    nu = -2j * eta * psi2 / Dn
    l1 = -2.0 * ls * (1.0 - 1j * delta) / Dn
    l2 = -2j * ls * psi2 / Dn
    X = np.block([[rmul(mu), rconj(nu)], [rconj(nu), rmul(mu)]])
    Zm = np.block([[rmul(l1), rconj(l2)], [rconj(l2), rmul(l1)]])
    V = (X @ X.T + Zm @ Zm.T) / 4.0
    A = drift(np.sqrt(rho) * np.exp(1j * float(phi_p)), delta + 2.0 * rho)
    Sc = solve_continuous_lyapunov(A, -0.5 * I4)
    n_vac = float(max(Sc[0, 0] + Sc[1, 1], Sc[2, 2] + Sc[3, 3]) - 0.5)
    return Channel(
        X=X,
        V=V,
        Y=V - X @ X.T / 4.0,
        cp_min=cp_matrix_min(X, V),
        n_seed=np.nan,
        n_vac=n_vac,
        eta=eta,
        kind="cw",
        info={
            "mu": mu,
            "nu": nu,
            "lam1": l1,
            "lam2": l2,
            "rho": rho,
            "delta": delta,
            "phi_p": float(phi_p),
        },
    )
