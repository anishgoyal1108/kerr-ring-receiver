"""Worked example 3: model from a supplied pump trajectory or pump schedule.

Two input formats (CSV, '#' comment lines allowed):
  --history FILE    columns tau, psi_re, psi_im: line 0 of an LLE run (a_0 = fft(psi)/N [0]) at uniform step
                    boundaries. The tool needs psi0 at step midpoints; it uses the average of adjacent samples
                    (error O(dtau^2)). Your LLE's own time-step error enters here.
  --schedule FILE   columns tau_start, tau_end, F0_re, F0_im: piecewise-constant pump in LLE units; the tool
                    integrates the pump equation itself (pump_trajectory).
Both given: the schedule is integrated on the history's grid and the two pump histories are compared.

Default: the history of the normal-dispersion reference point (examples/data/normal_line0_history.csv, written by
make_history.py, which runs first if the file is missing) with a seed box tau in [2, 4) on line +4, matched ('mean') filters, eta = 0.62, eta_d = 0.8.

Usage: python examples/ex3_supplied_trajectory.py [--history F] [--schedule F] [--Delta 1 --d2-code -0.0125]
       [--line 4 --eta 0.62 --pulse-start 2 --pulse-len 2 --eta-d 0.8 --dtau 0.005]
"""

import argparse
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import make_history  # noqa: E402
import ringbudget as rb  # noqa: E402


def load_csv(path, ncol):
    """Numeric rows of a CSV file; '#' comments and non-numeric header lines are skipped."""
    rows = []
    for line in pathlib.Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        try:
            vals = [float(x) for x in line.split(",")]
        except ValueError:
            continue  # header line such as tau,psi_re,psi_im
        if len(vals) != ncol:
            raise ValueError(
                f"{path}: expected {ncol} columns, got {len(vals)} in {line!r}"
            )
        rows.append(vals)
    if not rows:
        raise ValueError(f"{path}: no numeric rows")
    return np.array(rows)


def read_history(path):
    d = load_csv(path, 3)
    tau, psi = d[:, 0], d[:, 1] + 1j * d[:, 2]
    dt = np.diff(tau)
    if not np.allclose(dt, dt[0], rtol=1e-6, atol=1e-12):
        raise ValueError("history must be sampled on a uniform grid")
    return float(tau[0]), float(dt[0]), 0.5 * (psi[:-1] + psi[1:])  # midpoints


def read_schedule(path, tau0, dtau, n):
    d = load_csv(path, 4)
    mid = tau0 + (np.arange(n) + 0.5) * dtau
    F = np.zeros(n, complex)
    for t_a, t_b, fr, fi in d:
        F[(mid >= t_a) & (mid < t_b)] = fr + 1j * fi
    return F


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="budget from a supplied pump trajectory or schedule"
    )
    ap.add_argument(
        "--history",
        default=None,
        help="CSV tau,psi_re,psi_im (line 0 at step boundaries)",
    )
    ap.add_argument(
        "--schedule", default=None, help="CSV tau_start,tau_end,F0_re,F0_im"
    )
    ap.add_argument(
        "--window",
        type=float,
        default=30.0,
        help="window length when only a schedule is given",
    )
    ap.add_argument(
        "--dtau", type=float, default=0.005, help="step when only a schedule is given"
    )
    ap.add_argument("--Delta", type=float, default=1.0)
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument(
        "--d2-code", type=float, default=None, help="Fourier dispersion convention"
    )
    grp.add_argument(
        "--d2-lle",
        type=float,
        default=None,
        help="equation convention (= 2 d2_code)",
    )
    ap.add_argument("--line", type=int, default=4)
    ap.add_argument("--eta", type=float, default=0.62)
    ap.add_argument("--pulse-start", type=float, default=2.0)
    ap.add_argument("--pulse-len", type=float, default=2.0)
    ap.add_argument("--eta-d", type=float, default=0.8)
    ap.add_argument("--filter", choices=["mean", "copy"], default="mean")
    a = ap.parse_args(argv)
    t_start = time.time()
    if a.history is None and a.schedule is None:
        a.history = str(HERE / "data" / "normal_line0_history.csv")
        if not pathlib.Path(a.history).exists():
            make_history.write(a.history)
    if a.d2_code is None and a.d2_lle is None:
        a.d2_code = -0.0125

    if a.history:
        tau0, dtau, psi0 = read_history(a.history)
        n = len(psi0)
        src = f"history {pathlib.Path(a.history).name}"
        if a.schedule:
            psi_s = rb.pump_trajectory(
                read_schedule(a.schedule, tau0, dtau, n), a.Delta, dtau
            )
            print(
                f"history vs integrated schedule: max |psi0 difference| = {np.abs(psi_s - psi0).max():.2e}"
            )
    else:
        tau0, dtau = 0.0, a.dtau
        n = int(round(a.window / dtau))
        psi0 = rb.pump_trajectory(
            read_schedule(a.schedule, tau0, dtau, n), a.Delta, dtau
        )
        src = f"schedule {pathlib.Path(a.schedule).name}"

    zeta = (
        rb.line_detuning(a.line, a.Delta, d2_code=a.d2_code)
        if a.d2_code is not None
        else rb.line_detuning(a.line, a.Delta, d2_lle=a.d2_lle)
    )
    mid = tau0 + (np.arange(n) + 0.5) * dtau
    u = ((mid >= a.pulse_start) & (mid < a.pulse_start + a.pulse_len)).astype(complex)
    ch = rb.propagate(
        psi0, zeta, a.eta, dtau, u, "mean" if a.filter == "mean" else u, seed=(1.0, 0.0)
    )
    print(
        f"pump from {src}: {n} steps of {dtau:g}, tau in [{tau0:g}, {tau0 + n * dtau:g}); "
        f"rho range [{np.abs(psi0).min() ** 2:.4f}, {np.abs(psi0).max() ** 2:.4f}]"
    )
    print(
        f"line m = {a.line}: zeta = {zeta:.4f}; eta = {a.eta}; seed box [{a.pulse_start}, "
        f"{a.pulse_start + a.pulse_len}); filter '{a.filter}'"
    )
    print(
        f"channel: cp_min = {ch.cp_min:+.1e}, n_seed = {ch.n_seed:.4f} photons/photon, n_vac = {ch.n_vac:.4f}"
    )
    for ed in (1.0, a.eta_d):
        b = rb.receiver(ch, eta_d=ed)
        print(f"-- eta_d = {ed}")
        print("   " + b.summary().replace("\n", "\n   "))
        F, eb = rb.phase_sensitivity(ch, None, [0.01, 0.05, 0.1], eta_d=ed)
        print(
            f"   mirror-LO phase error 10/50/100 mrad -> F = {F[0]:.4f} / {F[1]:.4f} / {F[2]:.4f}; "
            f"two lines lose to one beyond |eps| = {eb:.3f} rad"
        )
    print(f"run time {time.time() - t_start:.2f} s")


if __name__ == "__main__":
    main()
