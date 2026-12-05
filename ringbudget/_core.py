"""Small real-form building blocks shared by the modules.

Quadrature convention: a = q + i p, vacuum variance 1/4 per quadrature.
A complex amplitude b is the real 2-vector (Re b, Im b).
"""

import numpy as np

OMEGA2 = np.array([[0.0, 1.0], [-1.0, 0.0]])
OMEGA4 = np.kron(np.eye(2), OMEGA2)  # symplectic form for (q+, p+, q-, p-)
I4 = np.eye(4)


def rmul(c):
    """Real 2x2 matrix of b -> c b, for an array of complex c: shape (..., 2, 2)."""
    c = np.asarray(c, dtype=complex)
    out = np.empty(c.shape + (2, 2))
    out[..., 0, 0] = c.real
    out[..., 0, 1] = -c.imag
    out[..., 1, 0] = c.imag
    out[..., 1, 1] = c.real
    return out


def rconj(c):
    """Real 2x2 matrix of b -> c b^*, for an array of complex c: shape (..., 2, 2)."""
    c = np.asarray(c, dtype=complex)
    out = np.empty(c.shape + (2, 2))
    out[..., 0, 0] = c.real
    out[..., 0, 1] = c.imag
    out[..., 1, 0] = c.imag
    out[..., 1, 1] = -c.real
    return out


def blockdiag2(a, b):
    """(..., 2, 2) and (..., 2, 2) -> (..., 4, 4) block diagonal."""
    shape = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
    out = np.zeros(shape + (4, 4))
    out[..., :2, :2] = a
    out[..., 2:, 2:] = b
    return out


def drift(psi0, zeta):
    """Cavity drift A of the pair (a+, a-) in real form, for arrays psi0 (pump amplitude) and scalar zeta.

    da+/dtau = -(1 + i delta) a+ + i psi0^2 a-^*,   delta = zeta - 2 |psi0|^2   (and + <-> -).
    """
    psi0 = np.asarray(psi0, dtype=complex)
    delta = zeta - 2.0 * np.abs(psi0) ** 2
    L = rmul(-(1.0 + 1j * delta))
    K = rconj(1j * psi0**2)
    out = np.empty(psi0.shape + (4, 4))
    out[..., :2, :2] = L
    out[..., 2:, 2:] = L
    out[..., :2, 2:] = K
    out[..., 2:, :2] = K
    return out


def cp_matrix_min(X, V):
    """Smallest eigenvalue of Y + (i/4)(Omega - X Omega X^T), Y = V - X X^T / 4 (HW11 P5 form)."""
    Y = V - X @ X.T / 4.0
    H = Y + 0.25j * (OMEGA4 - X @ OMEGA4 @ X.T)
    H = (H + H.conj().T) / 2.0
    return float(np.linalg.eigvalsh(H).min())


def seed_vector(seed):
    """Complex pair (alpha+, alpha-) -> unit real 4-vector (Re a+, Im a+, Re a-, Im a-) and the unit complex pair."""
    if seed is None:
        raise ValueError("a seed (alpha_plus, alpha_minus) is required here")
    s = np.asarray(seed, dtype=complex).ravel()
    if s.shape != (2,):
        raise ValueError(
            f"seed must be a complex pair (alpha_plus, alpha_minus), got shape {s.shape}"
        )
    nrm = np.sqrt(np.sum(np.abs(s) ** 2))
    if not np.isfinite(nrm) or nrm == 0.0:
        raise ValueError("seed must be a nonzero finite complex pair")
    s = s / nrm
    return np.array([s[0].real, s[0].imag, s[1].real, s[1].imag]), s
