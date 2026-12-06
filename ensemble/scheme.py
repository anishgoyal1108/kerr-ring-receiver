"""Exact output covariance of the *discrete* Wigner scheme, linearized about its own noiseless pump.

The first version of the scheme, per step h:  half-linear H, Kerr step, noise, half-linear H; output by trapezoid.
Linearized about the uniform pump p (value after the first half step), the Kerr step maps the pair as
    da+ <- e^{i phi} [(1 + i h rho) da+ + i h p^2 da-^*],  phi = (rho - W) h,  rho = |p|^2,
(the exact derivative of psi -> psi exp(i (|psi|^2 - W) h)). The step is then z <- A z + B n with n = (dW_b, dW_i),
cov(n) = (h/4) I, and the covariance follows exactly: Sigma <- A Sigma A^T + (h/4) B B^T.

placement="after"  : first version, all noise after the Kerr step (the step's own noise skips its Kerr/FWM part).
placement="split"  : half of each increment before the Kerr step and half after (symmetric; second order).
placement="midkerr": the version the reported ensembles use: Kerr(h/2), kick, Kerr(h/2) (midpoint of the tangent evolution).
The linearization is about the noise-averaged pump: the vacuum adds N_l eps to the mean Kerr rate and the Weyl
correction removes it, so the effective shift is W_eff = 0 (weyl=True) or -N_l eps (weyl=False).
This file does not import ringbudget. It takes a run's inputs (drive, u, f) and returns X, V of the scheme.
"""

import numpy as np


def rmul(c):
    return np.array([[c.real, -c.imag], [c.imag, c.real]])


def rconj(c):
    return np.array([[c.real, c.imag], [c.imag, -c.real]])


def blk(a, b):
    out = np.zeros((4, 4))
    out[:2, :2] = a
    out[2:, 2:] = b
    return out


def scheme_channel(inp, placement="after", n_lines=128):
    F0 = inp["F0"]
    h = float(inp["dtau"])
    Delta, d2c, m, eta, eps = (
        float(inp[k]) for k in ("Delta", "d2_code", "m", "eta", "eps")
    )
    W = 0.0 if bool(inp["weyl"]) else -n_lines * eps
    u, f = inp["u"], inp["f"]
    n = len(F0)
    L0 = -(1 + 1j * Delta)
    Lm = -(1 + 1j * Delta) - 1j * d2c * m * m
    E0, Em = np.exp(L0 * h / 2), np.exp(Lm * h / 2)
    C0, Cm = (E0 - 1) / L0, (Em - 1) / Lm
    H = blk(rmul(Em), rmul(Em))
    s2e, s2i = np.sqrt(2 * eta), np.sqrt(2 * (1 - eta))
    I4 = np.eye(4)
    Sig = np.zeros((8, 8))
    Sig[:4, :4] = I4 / 4
    Z = np.zeros((8, 4))  # mean response per unit real seed vector
    p = 0j  # cold pump
    for k in range(n):
        p1 = E0 * p + C0 * F0[k]
        rho = abs(p1) ** 2

        def kmat(pp, hh):
            q = np.exp(1j * (abs(pp) ** 2 - W) * hh)
            Km = np.zeros((4, 4))
            Km[:2, :2] = Km[2:, 2:] = rmul(q * (1 + 1j * hh * abs(pp) ** 2))
            Km[:2, 2:] = Km[2:, :2] = rconj(q * 1j * hh * pp * pp)
            return Km, pp * q

        K, p_end = kmat(p1, h)
        Ka, p_mid = kmat(p1, h / 2)
        Kb, _ = kmat(p_mid, h / 2)
        p = E0 * p_end + C0 * F0[k]
        G = blk(rmul(np.conj(f[0, k])), rmul(np.conj(f[1, k])))
        U = blk(rmul(u[0, k]), rmul(u[1, k]))
        Acc = H @ K @ H
        A = np.eye(8)
        A[:4, :4] = Acc
        A[4:, :4] = -(s2e * h / 2) * G @ (I4 + Acc)
        # noise: cavity increment c = s2e dWb + s2i dWi enters after K ("after") or half before / half after ("split")
        if placement in ("after", "midkerr"):
            Mc = (
                H if placement == "after" else H @ Kb
            )  # map of the cavity increment to x_c at the step end
        elif placement == "split":
            Mc = None
        else:
            raise ValueError(placement)
        # build B for n = (dWb1, dWi1, dWb2, dWi2) with each of cov (h/8) I in "split", or (dWb, dWi) with (h/4) I
        if placement in ("after", "midkerr"):
            Bc = np.hstack([s2e * Mc, s2i * Mc])
            Bo = np.hstack(
                [G - (s2e * h / 2) * G @ Mc * s2e, -(s2e * h / 2) * G @ Mc * s2i]
            )
            Bm = np.vstack([Bc, Bo])
            Q = (h / 4) * Bm @ Bm.T
        else:
            M1, M2 = H @ K, H  # first half of the noise passes K, the second does not
            Bc = np.hstack([s2e * M1, s2i * M1, s2e * M2, s2i * M2])
            Bo = np.hstack(
                [
                    G - (s2e * h / 2) * G @ M1 * s2e,
                    -(s2e * h / 2) * G @ M1 * s2i,
                    G - (s2e * h / 2) * G @ M2 * s2e,
                    -(s2e * h / 2) * G @ M2 * s2i,
                ]
            )
            Bm = np.vstack([Bc, Bo])
            Q = (h / 8) * Bm @ Bm.T
        Sig = A @ Sig @ A.T + Q
        # mean response: drive s2e u enters in both half-linear steps as Cm * s2e * u (photon units); output alpha h
        dr = np.vstack(
            [s2e * Cm * u[0, k], s2e * Cm * u[1, k]]
        )  # complex per line, per unit complex seed
        # real seed basis: columns (Re a+, Im a+, Re a-, Im a-)
        Dh = np.zeros((4, 4))
        Dh[:2, :2] = rmul(dr[0, 0])
        Dh[2:, 2:] = rmul(dr[1, 0])
        xc_old = Z[:4].copy()
        xc = H @ (K @ (H @ xc_old + Dh)) + Dh
        Z[4:] = Z[4:] + G @ (U * h - (s2e * h / 2) * (xc_old + xc))
        Z[:4] = xc
    V = Sig[4:, 4:]
    return Z[4:].copy(), (V + V.T) / 2
