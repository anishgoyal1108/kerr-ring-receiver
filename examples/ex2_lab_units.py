"""Worked example 2: lab units in, an observable out.

From a ring's linewidth, coupling, Kerr shift per photon, dispersion and pump power, and a signal pulse
(start, length, energy), compute the homodyne error probability of a BPSK pulse read on line +m alone and on
+m and -m, and the pulse energy needed for a target error. Defaults are design values chosen to land near the
gated point (Delta = 0, zeta_4 = 1, rho ~ 0.5); they are not a measured ring.

Unit map (tau = kappa t / 2, kappa = total energy decay rate = 2 pi x loaded FWHM):
    Delta   = 2 (omega_0 - omega_p) / kappa             (> 0: pump red of the cold resonance)
    d2_code = D2 / kappa,  omega_mu = omega_0 + D1 mu + D2 mu^2 / 2   (> 0 anomalous)
    eps     = 2 g / kappa,  F0^2 = 8 eta g P / (kappa^2 hbar omega)    (P: pump power in the bus)
    photons N = E_pulse / (hbar omega);  seed drive in LLE units F_m = sqrt(2 eta eps) alpha_in

Usage: python examples/ex2_lab_units.py [--kappa-hz 100e6 --eta 0.62 --pump-mw 1.0 --pulse-aj 1.0 ...]
"""

import argparse
import pathlib
import sys
import time

import numpy as np
from scipy.special import ndtr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import ringbudget as rb  # noqa: E402

HBAR, C0 = 1.054571817e-34, 299792458.0


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="lab units -> homodyne error probability and photon budget"
    )
    ap.add_argument(
        "--kappa-hz",
        type=float,
        default=100e6,
        help="loaded linewidth kappa/2pi (FWHM), Hz",
    )
    ap.add_argument("--eta", type=float, default=0.62, help="bus share kappa_ex/kappa")
    ap.add_argument(
        "--g-hz",
        type=float,
        default=1.0,
        help="Kerr frequency shift per photon g/2pi, Hz",
    )
    ap.add_argument("--wavelength-nm", type=float, default=1550.0)
    ap.add_argument(
        "--pump-mw",
        type=float,
        default=1.0,
        help="pump power in the bus, mW (on from t = 0)",
    )
    ap.add_argument(
        "--detuning-hz", type=float, default=0.0, help="(omega_0 - omega_p)/2pi, Hz"
    )
    ap.add_argument(
        "--D2-hz", type=float, default=6.25e6, help="D2/2pi, Hz (> 0 anomalous)"
    )
    ap.add_argument("--line", type=int, default=4, help="signal line m (mirror is -m)")
    ap.add_argument("--pulse-start-ns", type=float, default=60.0)
    ap.add_argument(
        "--pulse-ns", type=float, default=5.0, help="square pulse length, ns"
    )
    ap.add_argument(
        "--window-ns", type=float, default=100.0, help="observation window [0, T], ns"
    )
    ap.add_argument(
        "--pulse-aj",
        type=float,
        default=1.0,
        help="incident signal pulse energy, attojoules",
    )
    ap.add_argument("--eta-d", type=float, default=0.8, help="detector efficiency")
    ap.add_argument("--pe", type=float, default=0.01, help="target error probability")
    ap.add_argument(
        "--filter",
        choices=["mean", "copy"],
        default="mean",
        help="'mean': matched to the noiseless output; 'copy': the pulse's own box on both lines",
    )
    ap.add_argument("--dtau", type=float, default=0.01)
    a = ap.parse_args(argv)
    t_start = time.time()

    kappa = 2 * np.pi * a.kappa_hz
    g = 2 * np.pi * a.g_hz
    omega = 2 * np.pi * C0 / (a.wavelength_nm * 1e-9)
    hw = HBAR * omega
    t_unit = 2.0 / kappa  # seconds per unit tau
    Delta = 2 * (2 * np.pi * a.detuning_hz) / kappa
    d2_code = (2 * np.pi * a.D2_hz) / kappa
    eps = 2 * g / kappa
    F0 = np.sqrt(8 * a.eta * g * a.pump_mw * 1e-3 / (kappa**2 * hw))
    rho = rb.flat_state(F0, Delta)
    zeta = rb.line_detuning(a.line, Delta, d2_code=d2_code)

    to_tau = lambda ns: ns * 1e-9 / t_unit  # noqa: E731
    n = int(round(to_tau(a.window_ns) / a.dtau))
    tau = (np.arange(n) + 0.5) * a.dtau
    psi0 = rb.pump_trajectory(np.full(n, F0), Delta, a.dtau)
    t0p, Tp = to_tau(a.pulse_start_ns), to_tau(a.pulse_ns)
    u = ((tau >= t0p) & (tau < t0p + Tp)).astype(complex)
    f = "mean" if a.filter == "mean" else u
    ch = rb.propagate(psi0, zeta, a.eta, a.dtau, u, f, seed=(1.0, 0.0))
    N = a.pulse_aj * 1e-18 / hw
    b = rb.receiver(ch, eta_d=a.eta_d, pe=a.pe, eps=eps, N=N)

    print("inputs (scenario):")
    print(
        f"  kappa/2pi = {a.kappa_hz:.4g} Hz, eta = {a.eta}, g/2pi = {a.g_hz} Hz, lambda = {a.wavelength_nm} nm, "
        f"pump {a.pump_mw} mW, D2/2pi = {a.D2_hz:.4g} Hz, line m = {a.line}, eta_d = {a.eta_d}"
    )
    print("LLE units:")
    print(
        f"  time unit 2/kappa = {t_unit * 1e9:.4f} ns; Delta = {Delta:.4g}; d2_code = {d2_code:.4g}; "
        f"zeta_m = {zeta:.4g}; eps = 2g/kappa = {eps:.3e}"
    )
    print(
        f"  F0 = {F0:.5f}; flat state rho = {', '.join(f'{r:.5f}' for r in rho)}; "
        f"rho at window end = {abs(psi0[-1]) ** 2:.5f}; delta_m = {zeta - 2 * abs(psi0[-1]) ** 2:+.4f}"
    )
    print(
        f"  pulse tau in [{t0p:.3f}, {t0p + Tp:.3f}), window [0, {n * a.dtau:.3f}), {n} steps"
    )
    print("receiver (stated filters: %s):" % a.filter)
    print("  " + b.summary().replace("\n", "\n  "))
    print("observable for the stated pulse:")
    print(
        f"  pulse {a.pulse_aj} aJ = {N:.3f} photons; peak power {a.pulse_aj * 1e-18 / (a.pulse_ns * 1e-9) * 1e9:.4g} nW"
    )
    for name, F in (
        ("one line (+m)", b.F_one),
        ("two lines (+m, -m)", b.F_two),
        ("bypass (no ring)", 1 / a.eta_d),
    ):
        print(
            f"  P_e {name:20s} = Q(sqrt(4N/F)) = {ndtr(-np.sqrt(4 * N / F)):.3e}   (F = {F:.4f})"
        )
    aj = lambda photons: photons * hw * 1e18  # noqa: E731
    print(
        f"  energy for P_e = {a.pe}: one line {aj(b.N_one):.3f} aJ, two lines {aj(b.N_two):.3f} aJ, "
        f"bypass {aj(b.N_bypass):.3f} aJ, Helstrom {aj(b.N_helstrom):.3f} aJ"
    )
    print(
        f"  linearity: eps (N n_seed + n_vac) = {eps * (N * ch.n_seed + ch.n_vac):.2e} (limit 1e-3) -> "
        f"{'ok' if b.linear_ok else 'NOT ok'}"
    )
    print(f"run time {time.time() - t_start:.2f} s")
    return b


if __name__ == "__main__":
    main()
