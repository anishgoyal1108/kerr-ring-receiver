"""Homodyne receivers on the collected modes: noise figures, photon budgets, verdict, LO phase tolerance.

Statistic y = w . r, r = (q+, p+, q-, p-) of the collected modes B_pm, i.e.
y = g+ Re(e^{-i theta+} B+) + g- Re(e^{-i theta-} B-).  For BPSK +-sqrt(N) c (c a unit seed),
P_e = Q(sqrt(4 N / F)),  F(w) = 4 w^T V w / (w^T d1)^2,  d1 = X c.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtri

from ._core import seed_vector

GAIN_DB_THRESHOLD = 0.1  # mirror gain below this is reported as "none"
REJECTION_CAPTURE = 0.25  # c+ below this is a rejected signal line
LINEAR_LIMIT = (
    1e-3  # eps (N n_seed + n_vac) above this flags linear_ok = False
)
_BYPASS_RTOL = (
    1e-9  # F_two must be below 1/eta_d by this relative margin to "beat" the bypass
)


@dataclass
class Budget:
    """Receiver figures for a stated channel, seed and detector. Photon numbers count the signal pulse only."""

    F_one: float  # best homodyne on line +m alone (input-referred noise figure)
    F_two: float  # best weighted homodyne on lines +m and -m
    w_one: np.ndarray  # unit weight 4-vectors on (q+, p+, q-, p-)
    w_two: np.ndarray
    lo_one: tuple  # ((g+, theta+), (g-, theta-)): LO amplitude share and phase per line
    lo_two: tuple
    N0: float  # [Q^{-1}(pe)]^2 / 4: ideal homodyne, no ring
    N_one: float
    N_two: float
    N_bypass: float  # N0 / eta_d+: no ring, same detector
    N_helstrom: (
        float  # -ln[4 pe (1 - pe)] / 4: coherent-state Helstrom bound (HW5 P6(d))
    )
    capture_plus: float  # c+ = |(X c)_+|^2: photons in the + filter per input photon (before the detector)
    mirror_gain_dB: float  # 10 log10(F_one / F_two)
    mirror_helps: bool  # mirror_gain_dB >= 0.1 dB
    beats_bypass: bool  # F_two < 1/eta_d+
    rejection: bool  # capture_plus < 0.25
    linear_ok: object  # True / False, or None if eps and N were not given
    pe: float
    eta_d: tuple  # (eta_d+, eta_d-)
    snr_het_per_photon: float  # course heterodyne power SNR on line +m per input photon: |d+|^2/(Vqq+Vpp+1/2)
    d1: np.ndarray  # mean of r per sqrt(photon), after the detector
    V_det: np.ndarray  # covariance after the detector

    def summary(self):
        ed = self.eta_d[0]
        lin = {None: "not checked", True: "ok", False: "FAILED (nonlinear regime)"}[
            self.linear_ok
        ]
        verdict = []
        verdict.append(
            "ring + both lines BEATS the bypass"
            if self.beats_bypass
            else "ring does not beat the bypass (no ring, same detector)"
        )
        verdict.append(
            f"mirror gain {self.mirror_gain_dB:.3f} dB"
            + ("" if self.mirror_helps else " (none: < 0.1 dB)")
        )
        if self.rejection:
            verdict.append(
                "REJECTION: the + filter captures < 25 % of the pulse; a large mirror gain is "
                "recovery of a bad one-line reading, not an improvement"
            )
        (_, t1), _ = self.lo_one
        (gp, tp), (gm, tm) = self.lo_two
        return "\n".join(
            [
                f"F_one = {self.F_one:.6g}   F_two = {self.F_two:.6g}   1/eta_d = {1 / ed:.6g}   c+ = {self.capture_plus:.4g}",
                f"photons for P_e = {self.pe:g}: one line {self.N_one:.4g}, two lines {self.N_two:.4g}, "
                f"bypass {self.N_bypass:.4g}, ideal bypass {self.N0:.4g}, Helstrom {self.N_helstrom:.4g}",
                f"LO one line: theta+ = {t1:+.4f} rad;  two lines: g+ = {gp:.4f}, theta+ = {tp:+.4f} rad, "
                f"g- = {gm:.4f}, theta- = {tm:+.4f} rad",
                "verdict: " + "; ".join(verdict),
                f"linearity: {lin}",
            ]
        )


def _detector(eta_d):
    e = np.asarray(eta_d, dtype=float).ravel()
    if e.size == 1:
        e = np.array([e[0], e[0]])
    if e.size != 2:
        raise ValueError("eta_d must be a scalar or a pair (eta_d+, eta_d-)")
    if np.any(e <= 0) or np.any(e > 1):
        raise ValueError("eta_d must lie in (0, 1]")
    return e


def _prepare(ch, seed, eta_d):
    if seed is None:
        seed = ch.seed
    chat, _ = seed_vector(seed)
    e = _detector(eta_d)
    Ed = np.sqrt(np.array([e[0], e[0], e[1], e[1]]))
    d_ring = ch.X @ chat
    d = Ed * d_ring
    V = (Ed[:, None] * ch.V * Ed[None, :]) + np.diag(1.0 - Ed**2) / 4.0
    V = (V + V.T) / 2.0
    return chat, e, d_ring, d, V


def _lo(w):
    return (
        (float(np.hypot(w[0], w[1])), float(np.arctan2(w[1], w[0]))),
        (float(np.hypot(w[2], w[3])), float(np.arctan2(w[3], w[2]))),
    )


def _unit(w, d):
    nrm = np.linalg.norm(w)
    if nrm == 0:
        return w
    w = w / nrm
    return -w if w @ d < 0 else w


def receiver(ch, seed=None, *, eta_d=1.0, pe=0.01, eps=None, N=None):
    """Noise figures, photon budgets and verdict for channel ch and BPSK seed direction (alpha+, alpha-).

    eta_d: detector efficiency, scalar or (eta_d+, eta_d-): d1 -> E d1, V -> E V E + (I - E^2)/4.
    pe: target error probability. eps = 2 g / kappa and N (seed photons) enable the linearity flag.
    seed=None uses the seed stored in the channel.
    """
    _, e, d_ring, d, V = _prepare(ch, seed, eta_d)
    pe = float(pe)
    if not 0.0 < pe < 0.5:
        raise ValueError("pe must lie in (0, 0.5)")
    if d @ d == 0:
        raise ValueError("the seed produces no mean in the collected modes (X c = 0)")
    w2 = np.linalg.solve(V, d)
    F_two = 4.0 / float(d @ w2)
    dp = d[:2]
    if dp @ dp > 0:
        w1p = np.linalg.solve(V[:2, :2], dp)
        F_one = 4.0 / float(dp @ w1p)
        w1 = np.concatenate([w1p, [0.0, 0.0]])
    else:
        F_one, w1 = np.inf, np.zeros(4)
    w1, w2 = _unit(w1, d), _unit(w2, d)

    N0 = float(ndtri(pe)) ** 2 / 4.0
    N_h = -0.25 * np.log(4.0 * pe * (1.0 - pe))
    c_plus = float(d_ring[0] ** 2 + d_ring[1] ** 2)
    gain = 10.0 * np.log10(F_one / F_two) if np.isfinite(F_one) else np.inf
    snr_het = float(dp @ dp) / (V[0, 0] + V[1, 1] + 0.5)

    linear_ok = None
    if eps is not None and N is not None:
        if not np.isfinite(ch.n_seed):
            raise ValueError(
                "linearity check needs a finite-window channel (propagate), not cw_channel"
            )
        linear_ok = bool(float(eps) * (float(N) * ch.n_seed + ch.n_vac) <= LINEAR_LIMIT)

    return Budget(
        F_one=F_one,
        F_two=F_two,
        w_one=w1,
        w_two=w2,
        lo_one=_lo(w1),
        lo_two=_lo(w2),
        N0=N0,
        N_one=F_one * N0,
        N_two=F_two * N0,
        N_bypass=N0 / e[0],
        N_helstrom=float(N_h),
        capture_plus=c_plus,
        mirror_gain_dB=float(gain),
        mirror_helps=bool(gain >= GAIN_DB_THRESHOLD),
        beats_bypass=bool(F_two < (1.0 / e[0]) * (1.0 - _BYPASS_RTOL)),
        rejection=bool(c_plus < REJECTION_CAPTURE),
        linear_ok=linear_ok,
        pe=pe,
        eta_d=(float(e[0]), float(e[1])),
        snr_het_per_photon=float(snr_het),
        d1=d,
        V_det=V,
    )


def _F_of_eps(w, d, V, eps):
    eps = np.atleast_1d(np.asarray(eps, dtype=float))
    c, s = np.cos(eps), np.sin(eps)
    W = np.empty((len(eps), 4))
    W[:, 0], W[:, 1] = w[0], w[1]
    W[:, 2] = c * w[2] - s * w[3]
    W[:, 3] = s * w[2] + c * w[3]
    num = 4.0 * np.einsum("ki,ij,kj->k", W, V, W)
    den = (W @ d) ** 2
    with np.errstate(divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.inf)


def phase_sensitivity(ch, seed, angles, *, eta_d=1.0):
    """F at fixed optimal two-line weights when the mirror LO phase is off by eps (radians).

    Returns (F_of_angle, eps_break): F for each angle, and the smallest |eps| at which F exceeds F_one
    (0 if the pair has no gain; inf if it never does).
    """
    b = receiver(ch, seed, eta_d=eta_d)
    w, d, V = b.w_two, b.d1, b.V_det
    F_angles = _F_of_eps(w, d, V, angles)
    F1 = b.F_one
    if not np.isfinite(F1):
        return F_angles, np.inf
    if b.F_two >= F1 * (1.0 - 1e-12):
        return F_angles, 0.0
    best = np.inf
    grid = np.linspace(0.0, np.pi, 20001)
    for sign in (1.0, -1.0):
        Fg = _F_of_eps(w, d, V, sign * grid) - F1
        idx = np.nonzero(Fg > 0)[0]
        if len(idx) == 0:
            continue
        i = idx[0]
        root = brentq(
            lambda x, sign=sign: _F_of_eps(w, d, V, sign * x)[0] - F1,
            grid[i - 1],
            grid[i],
            xtol=1e-14,
        )
        best = min(best, root)
    return F_angles, float(best)
