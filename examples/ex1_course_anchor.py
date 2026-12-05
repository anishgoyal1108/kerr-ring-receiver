"""Worked example 1: course anchor (ENEE 789P conventions, a = q + i p, vacuum variance 1/4).

(a) bypass: no ring, matched LO. F = 1 and N0 = [Q^{-1}(Pe)]^2/4; Helstrom from HW5 P6(d).
(b) HW12 P5-P6(d): coherent state |alpha|^2 = 10 through a fiber of transmissivity 0.5 (N = 5 photons),
    then a phase-insensitive amplifier of gain G = 2. A lossless ring (eta = 1) on resonance (delta = 0)
    with rho = sqrt(2) - 1 has |mu|^2 = 2: it IS that amplifier for a seed on line +m. Homework answers:
    F = (2G - 1)/G = 3/2, homodyne SNR 4 N / F = 40/3, heterodyne SNR 5. Reading the idler too gives F = 1.
(c) The two closed forms on resonance at one point (eta = 0.62, rho = 0.5, delta = 0):
    F_PIA (seed on +m, read +m) and F_PSA (seed in the amplified supermode quadrature, read both).

Usage: python examples/ex1_course_anchor.py
"""

import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import ringbudget as rb  # noqa: E402

t0 = time.time()

# (a) bypass: eta = 0 means the bus does not couple to the ring, so X = I and V = I/4
b0 = rb.receiver(rb.cw_channel(rho=0.0, delta=0.0, eta=0.0), (1.0, 0.0), pe=0.01)
print("(a) bypass")
print(
    f"    F = {b0.F_one:.6f}   N0(1 %) = {b0.N0:.6f}   N_Helstrom(1 %) = {b0.N_helstrom:.6f}"
)

# (b) HW12 P5-P6(d)
N = 0.5 * 10.0  # fiber eta = 0.5 on |alpha|^2 = 10
ch = rb.cw_channel(rho=np.sqrt(2) - 1, delta=0.0, eta=1.0)
b = rb.receiver(ch, (1.0, 0.0))
print("(b) HW12 P5-P6(d), ring at eta = 1, delta = 0, rho = sqrt(2) - 1")
print(f"    |mu|^2 = {abs(ch.info['mu']) ** 2:.12f}   (amplifier gain G = 2)")
print(f"    F_one = {b.F_one:.12f}   (homework: 3/2)")
print(
    f"    homodyne SNR 4N/F_one = {4 * N / b.F_one:.10f}   (homework: 40/3 = {40 / 3:.10f})"
)
print(
    f"    heterodyne SNR |d|^2/(Vqq+Vpp+1/2) = {N * b.snr_het_per_photon:.10f}   (homework: 5)"
)
print(
    f"    F_two (signal + idler, best weights) = {b.F_two:.12f}   (lossless: idler restores F = 1)"
)
print(
    f"    CP test (HW11 P5): smallest eigenvalue {ch.cp_min:+.1e}   (0: a pure amplifier saturates it)"
)

# (c) closed forms on resonance
eta, rho = 0.62, 0.5
ch = rb.cw_channel(rho, 0.0, eta)
F_pia = ((1 - rho**2) ** 2 + 8 * eta * rho**2) / (1 - rho**2 - 2 * eta) ** 2
F_psa = 1 + 4 * eta * (1 - eta) / (2 * eta - 1 + rho) ** 2
a = np.exp(1j * np.pi / 4)  # amplified supermode quadrature for pump phase 0
print(f"(c) eta = {eta}, rho = {rho}, delta = 0")
print(
    f"    F_one (seed +m) = {rb.receiver(ch, (1, 0)).F_one:.10f}   F_PIA = {F_pia:.10f}"
)
print(
    f"    F_two (seed (a, a), a = e^(i pi/4)) = {rb.receiver(ch, (a, a)).F_two:.10f}   F_PSA = {F_psa:.10f}"
)
print(f"run time {time.time() - t0:.2f} s")
