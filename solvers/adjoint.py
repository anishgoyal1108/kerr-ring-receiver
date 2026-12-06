"""The same channel from a backward adjoint. Does not import ringbudget.

The collected modes are written as B = int K_b a_in + int K_i b_in + K_0 a(0). The kernels follow from integrating the
output filters backward in time through the cavity by RK4, and V = (1/4) sum K K^T for vacuum inputs. Units are free, so
the same function also runs in SI units.

Conventions: a = q + i p, vacuum quadrature variance 1/4, r = (q+, p+, q-, p-), tau = kappa t / 2.
"""

import math

import numpy as np


def Rm(c):
    """b -> c b on (Re b, Im b); c is an array (...)."""
    c = np.asarray(c, complex)
    o = np.empty(c.shape + (2, 2))
    o[..., 0, 0], o[..., 0, 1], o[..., 1, 0], o[..., 1, 1] = (
        c.real,
        -c.imag,
        c.imag,
        c.real,
    )
    return o


def Cm(c):
    """b -> c b^*."""
    c = np.asarray(c, complex)
    o = np.empty(c.shape + (2, 2))
    o[..., 0, 0], o[..., 0, 1], o[..., 1, 0], o[..., 1, 1] = (
        c.real,
        c.imag,
        c.imag,
        -c.real,
    )
    return o


def real4(K):
    """Complex 2x2 Bogoliubov rows (B+, B-^dag) = K (a+, a-^dag)  ->  real 4x4 on (q+, p+, q-, p-)."""
    K = np.asarray(K, complex)
    T = np.zeros(K.shape[:-2] + (4, 4))
    T[..., :2, :2] = Rm(K[..., 0, 0])
    T[..., :2, 2:] = Cm(K[..., 0, 1])
    T[..., 2:, :2] = Cm(np.conj(K[..., 1, 0]))
    T[..., 2:, 2:] = Rm(np.conj(K[..., 1, 1]))
    return T


OM = np.kron(np.eye(2), np.array([[0.0, 1.0], [-1.0, 0.0]]))


def figures(X, V, c=(1.0, 0.0, 0.0, 0.0), eta_d=1.0):
    """Own receiver algebra. Returns F_one, F_two, gain dB, capture c+, unit weights."""
    c = np.asarray(c, float)
    c = c / np.linalg.norm(c)
    d0 = X @ c
    s = math.sqrt(eta_d)
    d = s * d0
    Vd = eta_d * V + (1 - eta_d) / 4 * np.eye(4)
    w2 = np.linalg.solve(Vd, d)
    F2 = 4 / (d @ w2)
    w1p = np.linalg.solve(Vd[:2, :2], d[:2])
    F1 = 4 / (d[:2] @ w1p)
    # brute-force cross-check of F_one: scan the LO angle on line +m
    th = np.linspace(0, np.pi, 200001)
    n = np.stack([np.cos(th), np.sin(th)])
    num = 4 * np.einsum("ik,ij,jk->k", n, Vd[:2, :2], n)
    den = (d[:2] @ n) ** 2
    F1_scan = float(np.min(num / np.maximum(den, 1e-300)))
    w1 = np.concatenate([w1p, [0, 0]])
    return dict(
        F_one=float(F1),
        F_two=float(F2),
        gain=float(10 * np.log10(F1 / F2)),
        c_plus=float(d0[:2] @ d0[:2]),
        F_one_scan=F1_scan,
        w_one=w1 / np.linalg.norm(w1),
        w_two=w2 / np.linalg.norm(w2),
        d=d,
        Vd=Vd,
    )


def adjoint_channel(*, gam, gK, Dp, zrate, eta, drive, dt, n, sub, u, filt, a0_init=0j):
    """Channel (X, V) of the pair for coarse steps dt (n of them), RK4 step H = dt / sub.

    Units are free: gam = kappa/2 [1/time], gK = Kerr shift per unit |a0|^2 [1/time], Dp = pump detuning [1/time],
    zrate = line detuning from the grid [1/time], drive (n,) = pump drive per coarse step [amplitude/time],
    u (n,) = seed envelope on +m per coarse step (any scale; normalized here to int |u|^2 dt = 1),
    filt = "mean", or complex (2, n) held per coarse step (normalized here).
    LLE units: gam = 1, gK = 1 (a0 = psi0), Dp = Delta, zrate = zeta_m.
    """
    H = dt / sub
    h = H / 2
    nH = n * sub
    drv = np.repeat(np.asarray(drive, complex), sub)
    # pump on the fine nodes j h, j = 0 .. 2 nH
    a0 = np.empty(2 * nH + 1, complex)
    p = complex(a0_init)
    a0[0] = p
    lin = -(gam + 1j * Dp)

    def fp(x, F):
        return lin * x + 1j * gK * (x.real * x.real + x.imag * x.imag) * x + F

    for j in range(2 * nH):
        F = drv[j // 2]
        k1 = fp(p, F)
        k2 = fp(p + 0.5 * h * k1, F)
        k3 = fp(p + 0.5 * h * k2, F)
        k4 = fp(p + h * k3, F)
        p = p + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        a0[j + 1] = p
    dr = zrate - 2 * gK * np.abs(a0) ** 2
    M = np.empty((2 * nH + 1, 2, 2), complex)
    M[:, 0, 0] = -gam - 1j * dr
    M[:, 0, 1] = 1j * gK * a0**2
    M[:, 1, 0] = -1j * gK * np.conj(a0) ** 2
    M[:, 1, 1] = -gam + 1j * dr
    cb = math.sqrt(2 * gam * eta)
    ci = math.sqrt(2 * gam * (1 - eta))
    uc = np.asarray(u, complex)
    uc = uc / math.sqrt(np.sum(np.abs(uc) ** 2) * dt)
    uH = np.repeat(uc, sub)
    # forward mean for a unit seed on +m
    v = np.zeros(2, complex)
    vb = np.empty((nH + 1, 2), complex)
    vb[0] = v
    for k in range(nH):
        s = np.array([cb * uH[k], 0.0])
        M0, M1, M2 = M[2 * k], M[2 * k + 1], M[2 * k + 2]
        k1 = M0 @ v + s
        k2 = M1 @ (v + 0.5 * H * k1) + s
        k3 = M1 @ (v + 0.5 * H * k2) + s
        k4 = M2 @ (v + H * k3) + s
        v = v + H / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        vb[k + 1] = v
    vmid = 0.5 * (vb[:-1] + vb[1:])
    out_p = uH - cb * vmid[:, 0]
    out_m = -cb * np.conj(vmid[:, 1])
    n_seed = float(max(np.abs(vb[:, 0]).max(), np.abs(vb[:, 1]).max()) ** 2)
    if isinstance(filt, str):
        assert filt == "mean"
        f = np.stack([out_p.reshape(n, sub).mean(1), out_m.reshape(n, sub).mean(1)])
    else:
        f = np.asarray(filt, complex)
    f = f / np.sqrt(np.sum(np.abs(f) ** 2, axis=1) * dt)[:, None]
    fH = np.repeat(f, sub, axis=1)
    # backward adjoint: Lam' = -Lam M + cb G, Lam(T) = 0, G = diag(f+^*, f-)
    Lam = np.zeros((nH + 1, 2, 2), complex)
    L = np.zeros((2, 2), complex)
    for k in range(nH - 1, -1, -1):
        G = np.array([[np.conj(fH[0, k]), 0], [0, fH[1, k]]])
        M2, M1, M0 = M[2 * k + 2], M[2 * k + 1], M[2 * k]
        k1 = L @ M2 - cb * G
        k2 = (L + 0.5 * H * k1) @ M1 - cb * G
        k3 = (L + 0.5 * H * k2) @ M1 - cb * G
        k4 = (L + H * k3) @ M0 - cb * G
        L = L + H / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        Lam[k] = L
    Gs = np.zeros((nH, 2, 2), complex)
    Gs[:, 0, 0] = np.conj(fH[0])
    Gs[:, 1, 1] = fH[1]
    TbL, TbR = real4(Gs + cb * Lam[:-1]), real4(Gs + cb * Lam[1:])
    TiL, TiR = real4(ci * Lam[:-1]), real4(ci * Lam[1:])
    T0 = real4(Lam[0])

    def quad(A, B, mid=None):
        if mid is None:
            return (
                0.5
                * H
                * (np.einsum("kij,klj->il", A, A) + np.einsum("kij,klj->il", B, B))
            )
        return (
            0.5
            * H
            * (
                np.einsum("kij,jm,klm->il", A, mid, A)
                + np.einsum("kij,jm,klm->il", B, mid, B)
            )
        )

    V = 0.25 * (quad(TbL, TbR) + quad(TiL, TiR) + T0 @ T0.T)
    Sy = quad(TbL, TbR, OM) + quad(TiL, TiR, OM) + T0 @ OM @ T0.T
    # a deliberately wrong model: reflection and cavity-emission parts of the bus kernel treated as uncorrelated
    TG, TLL, TLR = real4(Gs), real4(cb * Lam[:-1]), real4(cb * Lam[1:])
    Vwrong = 0.25 * (
        H * np.einsum("kij,klj->il", TG, TG)
        + quad(TLL, TLR)
        + quad(TiL, TiR)
        + T0 @ T0.T
    )
    Uh = np.zeros((nH, 4, 4))
    Uh[:, :2, :2] = Rm(uH)
    X = (
        0.5
        * H
        * (np.einsum("kij,kjl->il", TbL, Uh) + np.einsum("kij,kjl->il", TbR, Uh))
    )
    # reciprocity check: filtered forward mean must equal X c
    Bp = np.sum(np.conj(fH[0]) * out_p) * H
    Bm = np.sum(np.conj(fH[1]) * out_m) * H
    fwd = np.array([Bp.real, Bp.imag, Bm.real, Bm.imag])
    n_vac = None
    return dict(
        X=X,
        V=V,
        Vwrong=Vwrong,
        sympl_resid=float(np.abs(Sy - OM).max()),
        fwd_mean=fwd,
        recip_resid=float(np.abs(fwd - X[:, 0]).max()),
        f=f,
        u=uc,
        a0=a0,
        n_seed=n_seed,
        n_vac=n_vac,
        cp_min=float(
            np.linalg.eigvalsh((V - X @ X.T / 4) + 0.25j * (OM - X @ OM @ X.T)).min()
        ),
    )
