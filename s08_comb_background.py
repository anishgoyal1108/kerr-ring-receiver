"""Where the one-pair model stops: a weak seed on a stationary roll pattern.

The 128-line LLE is run to a stationary state, linearized about every classical line at once, and the response to a seed
on line +4 is compared with the two-line model that keeps only the pump. At the normal point the state has no comb, so
the two should agree; on the rolls they should not. Writes results/comb_background.json.

Linearization about the classical lines A_mu (Guidry et al., Optica 10, 694 (2023), Eq. 2, in units of kappa / 2):
    da_mu = -(1 + i (Delta + d2 mu^2)) a_mu + i sum_nu P[mu, nu] a_nu^* + 2 i sum_nu B[mu, nu] a_nu + s_mu,
    P[mu, nu] = sum_{j+k = mu+nu} A_j A_k,   B[mu, nu] = sum_{k-j = mu-nu} A_j^* A_k.
"""

import json

import numpy as np

from settings import RESULTS

N = 128
M = 4  # seeded line
LINES = np.fft.fftfreq(N, 1 / N).astype(int)


def settle(a, Delta, d2, F0, T, seed=0.0, dt=0.01):
    """RK4 of the LLE in line amplitudes for a time T, with a steady seed on line +M."""
    linear = -(1 + 1j * (Delta + d2 * LINES**2))
    source = np.zeros(N, complex)
    source[0], source[M] = F0, seed

    def rhs(a):
        psi = np.fft.ifft(a) * N
        return linear * a + 1j * np.fft.fft(np.abs(psi) ** 2 * psi) / N + source

    for _ in range(int(round(T / dt))):
        k1 = rhs(a)
        k2 = rhs(a + 0.5 * dt * k1)
        k3 = rhs(a + 0.5 * dt * k2)
        k4 = rhs(a + dt * k3)
        a = a + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return a


def pair_response(psi0, Delta, d2):
    """Cavity fields on +M and -M per unit seed, from the two-line model."""
    d = Delta + d2 * M**2 - 2 * abs(psi0) ** 2
    x = np.linalg.solve([[1 + 1j * d, -1j * psi0**2], [1j * np.conj(psi0) ** 2, 1 - 1j * d]], [1, 0])
    return x[0], np.conj(x[1])


def full_response(A, Delta, d2):
    """The same from the linearization about all classical lines."""
    at = {int(m): i for i, m in enumerate(LINES)}
    P, B = np.zeros((N, N), complex), np.zeros((N, N), complex)
    strong = [int(m) for m in LINES if abs(A[at[int(m)]]) > 1e-9]
    for j in strong:
        for k in strong:
            for i, m in enumerate(LINES):
                if j + k - m in at:
                    P[i, at[j + k - m]] += A[at[j]] * A[at[k]]
                if m + j - k in at:
                    B[i, at[m + j - k]] += np.conj(A[at[j]]) * A[at[k]]
    L = np.diag(-(1 + 1j * (Delta + d2 * LINES**2))) + 2j * B
    op = np.block([[L, 1j * P], [np.conj(1j * P), np.conj(L)]])
    x = np.linalg.solve(-op, np.r_[np.eye(N)[M], np.zeros(N)])
    return x[M], np.conj(x[N + N - M])


def main():
    rng = np.random.default_rng(789)
    noise = lambda: rng.normal(size=N) + 1j * rng.normal(size=N)
    rho = 1.2
    out = {}
    for name, Delta, d2, F0, start, T in (
        ("normal point", 1.0, -0.0125, np.sqrt(10.0), 1e-6 * noise(), 80),
        ("rolls", 0.0, 0.0125, np.sqrt(rho * (1 + rho**2)), 1e-4 * noise(), 600),
    ):
        a = settle(start, Delta, d2, F0, T)
        A = np.where(np.abs(a) > 1e-9, a, 0)
        pair, full = pair_response(A[0], Delta, d2), full_response(A, Delta, d2)
        eps = 1e-6
        seeded = (settle(a, Delta, d2, F0, 120, eps) - settle(a, Delta, d2, F0, 120)) / eps
        error = [float(abs(p - f) / abs(f)) for p, f in zip(pair, full)]
        check = float(abs(seeded[M] - full[0]) / abs(full[0]))
        lines = sorted(((int(m), float(abs(x) ** 2)) for m, x in zip(LINES, A) if abs(x) > 1e-3), key=lambda t: -t[1])
        out[name] = dict(lines=lines[:5], pair_error_signal=error[0], pair_error_mirror=error[1], lle_against_full=check)
        print(
            f"{name}: strongest lines {', '.join(f'{m:+d} ({p:.3f})' for m, p in lines[:5])}\n"
            f"  two-line model off by {100 * error[0]:.2g} % on +4 and {100 * error[1]:.2g} % on -4; "
            f"full linearization against a seeded LLE: {check:.1e}",
            flush=True,
        )
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "comb_background.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
