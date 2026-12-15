"""The main result: photons for 1 % error with the sign on both lines, against one line and against no ring.

Writes results/budgets.json (the table, with the phase optimized at each efficiency), results/helstrom.json (the
helstrom bound of the same output states) and results/crossover.json (the crossover against the escape fraction).
"""

import json

import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq, minimize_scalar

import ringbudget as rb
from settings import RESULTS, pulse_channel
from two_line import best, channel, crossover, scan

OMEGA = np.kron(np.eye(2), [[0, 1], [-1, 0]])


def optimum(eta, eta_d):
    """The input phase with the smallest homodyne budget, in degrees, and its channel."""
    f = lambda p: rb.receiver(channel(eta, p)[0], eta_d=eta_d).N_two
    p = minimize_scalar(f, bounds=(0, 180), method="bounded", options={"xatol": 0.002}).x
    return float(p), channel(eta, p)[0]


def helstrom_error(V, d, cutoff):
    """Returns error(N) for the states with covariance V and means +-sqrt(N) d, built in a two-mode fock space."""
    a = np.diag(np.sqrt(np.arange(1, cutoff)), 1)
    q, p, eye = (a + a.T) / 2, (a - a.T) / 2j, np.eye(cutoff)
    R = [np.kron(q, eye), np.kron(p, eye), np.kron(eye, q), np.kron(eye, p)]
    w, U = np.linalg.eig(4 * V @ (1j * OMEGA))
    K = (1j * OMEGA) @ U @ np.diag(np.log((w + 1) / (w - 1))) @ np.linalg.inv(U)
    K = ((K + K.T) / 2).real
    H = sum(K[i, j] * R[i] @ R[j] for i in range(4) for j in range(4))
    e, W = eigh((H + H.conj().T) / 2)
    prob = np.exp(-(e - e[0]))
    rho = (W * (prob / prob.sum())) @ W.conj().T
    e, W = eigh(sum(2 * (d[2 * j + 1] * R[2 * j] - d[2 * j] * R[2 * j + 1]) for j in range(2)))

    def error(N):
        T = (W * np.exp(1j * np.sqrt(N) * e)) @ W.conj().T
        diff = T @ rho @ T.conj().T - T.conj().T @ rho @ T
        return float(0.5 * (1 - 0.5 * np.abs(np.linalg.eigvalsh(diff)).sum()))

    return error


def helstrom_budget(V, d, cutoff):
    error = helstrom_error(V, d, cutoff)
    return brentq(lambda N: error(N) - 0.01, 0.4, 3.5, xtol=1e-7)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    one, _ = pulse_channel("normal", 0.62)

    budgets = []
    print("eta 0.62, photons for 1 % error:")
    for ed in (1.0, 0.8, 0.7, 0.5):
        phase, ch = optimum(0.62, ed)
        b, s = rb.receiver(ch, eta_d=ed), rb.receiver(one, eta_d=ed)
        budgets.append(dict(eta_d=ed, phase_deg=phase, one_line=s.N_two, both_lines=b.N_two, no_ring=b.N_bypass))
        print(
            f"  after the ring {ed:.1f}: sign on one line {s.N_two:.3f}, on both {b.N_two:.3f} (phase {phase:.1f} deg), "
            f"no ring {b.N_bypass:.3f}, saved {100 * (1 - b.N_two / b.N_bypass):+.1f} %",
            flush=True,
        )
    (RESULTS / "budgets.json").write_text(json.dumps(budgets, indent=1) + "\n")

    print("ideal gain-two squeezer, channel against the lecture 15 formula:")
    cw, A = rb.cw_channel(np.sqrt(2) - 1, 0.0, 1.0), (np.sqrt(2) + 1) ** 2
    for ed in (0.8, 0.5, 0.3):
        N = min(rb.receiver(cw, (1, np.exp(1j * p)), eta_d=ed).N_two for p in np.linspace(0, 2 * np.pi, 721))
        N0 = rb.receiver(cw, (1, 0)).N0
        print(f"  after the ring {ed:.1f}: {N:.3f} and {N0 * (1 + (1 - ed) / (ed * A)):.3f}")

    rows = []
    print("helstrom bound of the output states:", flush=True)
    for ed in (1.0, 0.8, 0.5):
        phase, ch = optimum(0.62, ed)
        b = rb.receiver(ch, eta_d=ed)
        cut = {c: helstrom_budget(b.V_det, b.d1, c) for c in (16, 20, 24)}
        r = dict(eta_d=ed, phase_deg=phase, homodyne=b.N_two, helstrom_by_cutoff=cut)
        r.update(bypass_homodyne=b.N_bypass, bypass_helstrom=b.N_helstrom / ed)
        if ed > 0.5:
            s = rb.receiver(one, eta_d=ed)
            r["one_line_helstrom"] = helstrom_budget(s.V_det, s.d1, 24)
        rows.append(r)
        print(
            f"  after the ring {ed:.1f}: both lines {cut[24]:.3f} (homodyne {b.N_two:.3f}; cutoffs agree to "
            f"{max(cut.values()) - min(cut.values()):.0e}), no ring {b.N_helstrom / ed:.3f}"
            + (f", sign on one line {r['one_line_helstrom']:.3f}" if ed > 0.5 else ""),
            flush=True,
        )
    (RESULTS / "helstrom.json").write_text(json.dumps(rows, indent=1) + "\n")

    sweep, grid = [], np.linspace(0.3, 1, 141)
    print("crossover against the escape fraction:")
    for eta in (0.4, 0.48, 0.5, 0.62, 0.7, 0.8, 0.9, 0.94, 0.95):
        c = scan(eta)
        sweep.append(dict(eta=eta, crossover=crossover(c), eta_d=grid.tolist(), photons=[best(c, e) for e in grid]))
        print(f"  eta {eta:.2f}: {sweep[-1]['crossover']:.3f}", flush=True)
    (RESULTS / "crossover.json").write_text(json.dumps(sweep, indent=1) + "\n")


if __name__ == "__main__":
    main()
