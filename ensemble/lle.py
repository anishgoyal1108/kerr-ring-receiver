"""Truncated-Wigner ensemble of the full multimode LLE. Does not import ringbudget.

Fourier convention: N_l lines, a = fft(psi) / N_l, line m at index m % N_l,
    d psi/d tau = -(1 + i Delta) psi + i d2_code d^2 psi/d theta^2 + i |psi|^2 psi + F,   L_m = -(1 + i Delta) - i d2_code m^2.
psi = sqrt(eps) A, eps = 2 g / kappa; vacuum <|a_m|^2> = eps / 2 per line (quadrature variance eps / 4).

One step of length h (Strang), drives held at their step-midpoint values:
    1. a <- e^{L h/2} a + (e^{L h/2} - 1)/L F            linear + drive, exact, mode by mode
    2. psi <- psi exp(i (|psi|^2 - W) h)                 Kerr, exact, point by point in theta
    3. a_m += sqrt(eps) [sqrt(2 eta) dW_b,m + sqrt(2(1 - eta)) dW_i,m]   on every line; Re, Im of each dW ~ N(0, h/4)
    4. step 1 again.
kick="mid_kerr" splits step 2 into two Kerr half steps with the noise kick 3 between them:
    1. half linear, 2a. Kerr(h/2), 3. noise kick, 2b. Kerr(h/2), 4. half linear.
The deterministic map is unchanged (the Kerr flow composes exactly); the kick now sits at the step midpoint of the
tangent (linearized) evolution, so the injected covariance is e^{A h/2} D h e^{A^T h/2} (midpoint rule, local error h^3)
instead of e^{L h/2} D h e^{L^T h/2}, whose missing four-wave-mixing term gives a global O(h) bias: kick="after_kerr" is the first version, kept to show that bias.
The observed bus increment dW_b and the trapezoid output record are identical in both variants.
W = N_l eps is the Weyl-ordering correction of the normally ordered local Kerr Hamiltonian on the N_l-point grid
(weyl=True, the truncated-Wigner drift). weyl=False is the stochastic classical LLE with Wigner noise.
Off the readout lines only the sum in 3 enters, so it is drawn as one complex normal with quadrature variance h/2
(same distribution). On lines +-m the bus increment dW_b is kept separately because the output record uses it:

    B_pm += f*_{pm,k} [ dW_b,pm + alpha_in,pm,k h - sqrt(2 eta) h (a_pm^(k) + a_pm^(k+1)) / (2 sqrt(eps)) ],

with a^(k) the line amplitudes at the step boundaries (photon units after dividing by sqrt(eps)).
Seeds enter as drives F_pm = sqrt(2 eta eps) alpha_in,pm, alpha_in,pm = s sqrt(N) c_pm u_pm(tau), s = +1 or -1.
The two hypotheses s = +-1 share every random number (antithetic pair).

Output per trajectory and hypothesis: r = (Re B+, Im B+, Re B-, Im B-).
"""

import numpy as np


def simulate(
    *,
    n_traj,
    rng,
    F0,
    dtau,
    Delta,
    d2_code,
    m,
    eta,
    eps,
    N_photons,
    chat,
    u,
    f,
    psi_init=0j,
    n_lines=128,
    weyl=True,
    kick="after_kerr",
):
    """Run n_traj antithetic trajectory pairs. Returns r of shape (2, n_traj, 4) and diagnostics.

    F0   : complex (n,) pump drive per step (line 0), LLE units.
    u, f : complex (2, n) unit-norm input envelopes and filters (lines +m, -m) at step midpoints.
    chat : complex pair (c+, c-), unit norm: seed direction.
    """
    F0 = np.asarray(F0, dtype=complex)
    u = np.asarray(u, dtype=complex)
    f = np.asarray(f, dtype=complex)
    n = len(F0)
    assert u.shape == (2, n) and f.shape == (2, n)
    if kick not in ("after_kerr", "mid_kerr"):
        raise ValueError(kick)
    hk = dtau if kick == "after_kerr" else dtau / 2.0
    Nl = int(n_lines)
    ip, im = m % Nl, (-m) % Nl
    assert ip != im
    modes = np.fft.fftfreq(Nl, d=1.0 / Nl)
    L = -(1.0 + 1j * Delta) - 1j * d2_code * modes**2
    Eh = np.exp(L * dtau / 2.0)
    C = (Eh - 1.0) / L
    se = np.sqrt(eps)
    s2e = np.sqrt(2.0 * eta)
    s2i = np.sqrt(2.0 * (1.0 - eta))
    W = Nl * eps if weyl else 0.0
    hyp = np.array([1.0, -1.0])[:, None]  # (2, 1)
    chat = np.asarray(chat, dtype=complex)
    alpha = (
        np.sqrt(N_photons) * chat[:, None] * u
    )  # (2, n): alpha_in on lines +-m for s = +1, photons^(1/2)
    seed_drive = np.sqrt(2.0 * eta * eps) * alpha  # LLE units
    nb = int(n_traj)
    q4 = np.sqrt(dtau / 4.0)
    q2 = np.sqrt(dtau / 2.0)

    a = np.zeros((2, nb, Nl), dtype=complex)
    a[:, :, 0] = psi_init
    z = rng.standard_normal((2, nb, Nl))
    a += (se * 0.5) * (z[0] + 1j * z[1])[None]
    B = np.zeros((2, nb, 2), dtype=complex)
    a_old = a[:, :, [ip, im]].copy()
    fc = np.conj(f)

    def half(a, k):
        a *= Eh
        a[:, :, 0] += C[0] * F0[k]
        a[:, :, ip] += C[ip] * seed_drive[0, k] * hyp
        a[:, :, im] += C[im] * seed_drive[1, k] * hyp

    def kerr(a):
        psi = np.fft.ifft(a, axis=-1)
        psi *= Nl
        ph = psi.real * psi.real
        ph += psi.imag * psi.imag
        if W:
            ph -= W
        ph *= hk
        psi *= np.cos(ph) + 1j * np.sin(ph)
        a = np.fft.fft(psi, axis=-1)
        a /= Nl
        return a

    for k in range(n):
        half(a, k)
        a = kerr(a)
        z = rng.standard_normal((nb, 2 * Nl + 8))
        noise = q2 * (z[:, :Nl] + 1j * z[:, Nl : 2 * Nl])
        dWb = q4 * (
            z[:, 2 * Nl : 2 * Nl + 2] + 1j * z[:, 2 * Nl + 2 : 2 * Nl + 4]
        )  # (nb, 2): lines +m, -m
        dWi = q4 * (z[:, 2 * Nl + 4 : 2 * Nl + 6] + 1j * z[:, 2 * Nl + 6 : 2 * Nl + 8])
        pm = s2e * dWb + s2i * dWi
        noise[:, ip] = pm[:, 0]
        noise[:, im] = pm[:, 1]
        a += (se * noise)[None]
        if kick == "mid_kerr":
            a = kerr(a)
        half(a, k)
        a_new = a[:, :, [ip, im]]
        incr = (
            dWb[None]
            + (hyp[:, :, None] * alpha[:, k][None, None, :]) * dtau
            - (s2e * dtau / (2.0 * se)) * (a_old + a_new)
        )
        B += fc[:, k][None, None, :] * incr
        a_old = a_new.copy()
        if not np.isfinite(a).all():
            raise FloatingPointError(f"ensemble diverged at step {k}")

    r = np.stack(
        [B[..., 0].real, B[..., 0].imag, B[..., 1].real, B[..., 1].imag], axis=-1
    )
    diag = {
        "pump_end": a[:, :, 0].copy(),
        "sideband_power_end": (np.abs(a[:, :, ip]) ** 2 + np.abs(a[:, :, im]) ** 2)
        / eps,
        "total_power_end": np.sum(np.abs(a) ** 2, axis=-1),
    }
    return r, diag
