"""Make the line-0 pump history used by ex3_supplied_trajectory.py.

A noiseless split-step LLE in the Fourier convention in NumPy:

    d psi / d tau = -(1 + i Delta) psi + i d2_code d^2 psi / d theta^2 + i |psi|^2 psi + F0,
    L_m = -(1 + i Delta) - i d2_code m^2,   a = fft(psi) / N,   Strang: L(h/2) Kerr(h) L(h/2).

Setting: the normal-dispersion reference point (N = 128, Delta = 1, d2_code = -0.0125, F0 = sqrt(10)), cold cavity,
pump switched on at tau = 0, dtau = 0.005, 6000 steps (tau in [0, 30]). Line 0 (a_0) is written at every
step boundary. With a uniform start and no noise the field stays uniform; the script prints the largest
|a_m|, m != 0, to show it. This file is a data fixture in the format an LLE user would export, not a
validation of the tool (the stochastic multimode check is a separate script).

Usage: python examples/make_history.py [--out examples/data/normal_line0_history.csv]
"""

import argparse
import pathlib
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent


def run(N=128, Delta=1.0, d2_code=-0.0125, F0=np.sqrt(10.0), dtau=0.005, n_steps=6000):
    m = np.fft.fftfreq(N, d=1.0 / N)
    L = -(1.0 + 1j * Delta) - 1j * d2_code * m**2
    Fm = np.zeros(N, complex)
    Fm[0] = F0
    Eh = np.exp(L * dtau / 2)
    Rh = (Eh - 1.0) / L * Fm  # exact linear + drive over dtau/2
    a = np.zeros(N, complex)  # cold cavity
    line0 = np.empty(n_steps + 1, complex)
    line0[0] = a[0]
    other = 0.0
    for k in range(n_steps):
        a = Eh * a + Rh
        psi = np.fft.ifft(a) * N  # psi(theta_j) = sum_m a_m e^{i m theta_j}
        psi = psi * np.exp(1j * np.abs(psi) ** 2 * dtau)
        a = np.fft.fft(psi) / N
        a = Eh * a + Rh
        line0[k + 1] = a[0]
        other = max(other, np.abs(a[1:]).max())
    return np.arange(n_steps + 1) * dtau, line0, other


def write(out):
    t0 = time.time()
    tau, a0, other = run()
    out = pathlib.Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "line-0 pump history psi0(tau) at step boundaries; noiseless split-step LLE, Fourier convention\n"
        "N=128 Delta=1 d2_code=-0.0125 F0=sqrt(10) cold cavity, pump on at tau=0, dtau=0.005\n"
        f"max |a_m| over m != 0 and all steps: {other:.1e}\n"
        "tau,psi_re,psi_im"
    )
    np.savetxt(
        out,
        np.column_stack([tau, a0.real, a0.imag]),
        delimiter=",",
        fmt="%.12g",
        header=header,
    )
    print(
        f"wrote {out} ({len(tau)} rows), max |a_m!=0| = {other:.1e}, final |psi0|^2 = {abs(a0[-1]) ** 2:.7f}, "
        f"{time.time() - t0:.2f} s"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(HERE / "data" / "normal_line0_history.csv"))
    write(ap.parse_args().out)
